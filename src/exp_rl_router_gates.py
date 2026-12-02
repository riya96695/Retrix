"""Do the two Step 1 gates help the RL router? (7B + hybrid, data/run7b.csv)
Gate 1 (5 draft-answer confidence features -> P(NO), the draft answer A is already correct, strict match) and
Gate 2 (query embedding -> P(COMPLEX), trained on the queries whose A is wrong; COMPLEX = HotpotQA, SIMPLE = SQuAD)
are scratch MLPs. Their out-of-fold probabilities are added as 2 extra inputs to the RL router (22 -> 24 features).
Compared per lambda: always B | RL router with 22 features | RL router with 24 features (+ P_NO, P_COMPLEX).
Same actions, reward, REINFORCE training and out-of-fold 5-fold x 5 seeds as exp_rl_router.py.
Needs data/emb_query.npy and data/labels_relaxed.csv (same files as exp_cascade.py).
Run: python src/exp_rl_router_gates.py
"""
import json
import os

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
CONF = ["mean_lp", "min_lp", "first_lp", "first_ent", "n_tok"]
LAMBDAS, WRONG, SEEDS = (0.05, 0.1), -1.0, 5

rows = load_rows(os.path.join(DATA, "run7b.csv"))
lab = load_rows(os.path.join(DATA, "labels_relaxed.csv"))
emb = np.load(os.path.join(DATA, "emb_query.npy"))
assert len(emb) == len(lab), "emb_query.npy and labels_relaxed.csv have different lengths"
qidx = {r["query"]: i for i, r in enumerate(lab)}
rows = [r for r in rows if r["query"] in qidx]
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
okB = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)]).astype(int)
okC = np.array([relaxed_correct(r["ans_C"], g) for r, g in zip(rows, gold)]).astype(int)
nC = np.array([int(r["n_rounds"]) for r in rows])
sA = np.array([int(r["correct_A"]) for r in rows])
cx = np.array(["hotpot" in r["source_dataset"].lower() for r in rows]).astype(int)
C5 = np.nan_to_num(np.array([[float(r[k]) for k in CONF] for r in rows]))
Q = np.array([emb[qidx[r["query"]]] for r in rows])
X22 = np.hstack([np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows])), C5])
SEARCH = np.stack([np.ones(n), 1 + nC, np.ones(n)], axis=1)
BASE = np.stack([np.where(okB == 1, 1.0, WRONG), np.where(okC == 1, 1.0, WRONG), np.zeros(n)], axis=1)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def adam_step(params, grads, m, v, t, lr):
    for i, (par, g) in enumerate(zip(params, grads)):
        m[i] = 0.9 * m[i] + 0.1 * g
        v[i] = 0.999 * v[i] + 0.001 * g * g
        par -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)


def train_clf(Xtr, ytr, seed, k=2, hidden=32, epochs=300, lr=0.01, wd=1e-4):
    """Gate MLP (same as exp_cascade.py): class-weighted cross-entropy."""
    rng = np.random.default_rng(seed)
    d = Xtr.shape[1]
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, k)); b2 = np.zeros(k)
    cw = len(ytr) / (k * np.maximum(np.bincount(ytr, minlength=k).astype(float), 1))
    Y = np.eye(k)[ytr]
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    for t in range(1, epochs + 1):
        h = np.maximum(0, Xtr @ W1 + b1)
        p = softmax(h @ W2 + b2)
        dz2 = (p - Y) * cw[ytr][:, None] / len(ytr)
        dh = dz2 @ W2.T; dh[h <= 0] = 0
        adam_step(params, [Xtr.T @ dh + wd * W1, dh.sum(0), h.T @ dz2 + wd * W2, dz2.sum(0)], m, v, t, lr)
    return params


def prob(params, X):
    W1, b1, W2, b2 = params
    return softmax(np.maximum(0, X @ W1 + b1) @ W2 + b2)


def train_rl(Xtr, Rtr, seed, hidden=32, steps=1500, lr=0.01, beta=0.01, wd=1e-4):
    """REINFORCE with bandit feedback (same as exp_rl_router.py)."""
    rng = np.random.default_rng(seed)
    d, k = Xtr.shape[1], Rtr.shape[1]
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.01, (hidden, k)); b2 = np.zeros(k)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    idx = np.arange(len(Xtr))
    for t in range(1, steps + 1):
        h = np.maximum(0, Xtr @ W1 + b1)
        p = softmax(h @ W2 + b2)
        a = (p.cumsum(1) > rng.random((len(Xtr), 1))).argmax(1)
        adv = Rtr[idx, a] - Rtr[idx, a].mean()
        ent = -(p * np.log(p + 1e-12)).sum(1, keepdims=True)
        dz2 = (adv[:, None] * (p - np.eye(k)[a]) + beta * p * (np.log(p + 1e-12) + ent)) / len(Xtr)
        dh = dz2 @ W2.T; dh[h <= 0] = 0
        adam_step(params, [Xtr.T @ dh + wd * W1, dh.sum(0), h.T @ dz2 + wd * W2, dz2.sum(0)], m, v, t, lr)
    return params


def predict(params, X):
    W1, b1, W2, b2 = params
    return np.maximum(0, X @ W1 + b1) @ W2 + b2


def folds(y, k, seed):
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(k)]
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            idx[j % k].append(i)
    return [np.array(f) for f in idx]


def std(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


# out-of-fold gate probabilities (one pass, seed 0): P_NO from Gate 1, P_COMPLEX from Gate 2
yg = (sA != 1).astype(int)                                  # 0 = NO (A correct), 1 = retrieve
p_no, p_cx = np.zeros(n), np.zeros(n)
fs = folds(yg * 2 + cx, 5, 0)
for i, te in enumerate(fs):
    tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
    a, b = std(C5[tr], C5[te])
    p_no[te] = prob(train_clf(a, yg[tr], 0), b)[:, 0]
    non = tr[yg[tr] == 1]
    a, b = std(Q[non], Q[te])
    p_cx[te] = prob(train_clf(a, cx[non], 0), b)[:, 1]
print(f"{n} queries | Gate 1 out-of-fold: mean P_NO {p_no.mean():.2f} (A correct on {sA.mean():.1%}) | "
      f"Gate 2 out-of-fold accuracy on all queries {np.mean((p_cx > 0.5) == (cx == 1)):.3f}")
X24 = np.hstack([X22, p_no[:, None], p_cx[:, None]])

res = {}
for seed in range(SEEDS):
    fs = folds(okB * 2 + okC, 5, seed)
    for lam in LAMBDAS:
        R = BASE - lam * SEARCH
        act = {"RL router, 22 features": np.zeros(n, int), "RL router, 24 features (+ gates)": np.zeros(n, int)}
        for name, X in (("RL router, 22 features", X22), ("RL router, 24 features (+ gates)", X24)):
            for i, te in enumerate(fs):
                tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
                a, b = std(X[tr], X[te])
                act[name][te] = predict(train_rl(a, R[tr], seed), b).argmax(1)
        ii = np.arange(n)
        res.setdefault((lam, "always B"), []).append((R[:, 0].mean(), 0.0, 0.0, 1.0))
        for name, ac in act.items():
            res.setdefault((lam, name), []).append((R[ii, ac].mean(), np.mean(ac == 2), np.mean(ac == 1), SEARCH[ii, ac].mean()))

print("\nmean reward per query (+- std over seeds) | refuse share | retry share | searches")
for lam in LAMBDAS:
    print(f"\nlambda = {lam}")
    for (l, name), v in res.items():
        if l == lam:
            a = np.array(v)
            print(f"  {name:36s} {a[:, 0].mean():7.3f} +- {a[:, 0].std():.3f} | {a[:, 1].mean():5.1%} | {a[:, 2].mean():5.1%} | {a[:, 3].mean():.2f}")