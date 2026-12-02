"""Offline evaluation of strategy D (decomposition) against B and C, and of Gate 2 routing.
Needs data/run7b.csv (A, B, C), data/run7b_decomp.csv (D), data/emb_query.npy and data/labels_relaxed.csv.
Only queries present in run7b_decomp.csv are used (a partial run is fine); every policy is compared on that same subset.
Cost = searches: A 0, B 1, C = its rounds, D = its sub-questions; retry after B costs 1 + the retry strategy.
Gate 2 and the Step 2 score are out-of-fold (5-fold). Accuracy uses the relaxed matcher. Paired bootstrap (1000 resamples) gives
95% intervals for the key differences.
Run: python src/eval_decomp.py
"""
import json
import os

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
DFEATS = ["d_mean_lp", "d_min_lp", "d_first_lp", "d_mean_ent", "d_max_ent", "d_n_tok"]

rows = load_rows(os.path.join(DATA, "run7b.csv"))
drows = {r["query"]: r for r in load_rows(os.path.join(DATA, "run7b_decomp.csv"))}
assert drows, "data/run7b_decomp.csv is missing or empty"
lab = load_rows(os.path.join(DATA, "labels_relaxed.csv"))
emb = np.load(os.path.join(DATA, "emb_query.npy"))
assert len(emb) == len(lab), "emb_query.npy and labels_relaxed.csv have different lengths"
qidx = {r["query"]: i for i, r in enumerate(lab)}
rows = [r for r in rows if r["query"] in qidx]
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
sA = np.array([int(r["correct_A"]) for r in rows])
cx = np.array(["hotpot" in r["source_dataset"].lower() for r in rows]).astype(int)
okB = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)]).astype(int)
okC = np.array([relaxed_correct(r["ans_C"], g) for r, g in zip(rows, gold)]).astype(int)
nC = np.array([int(r["n_rounds"]) for r in rows])
has = np.array([r["query"] in drows for r in rows])
okD = np.array([relaxed_correct(drows[r["query"]]["ans_D"], g) if h else 0 for r, g, h in zip(rows, gold, has)]).astype(int)
nD = np.array([int(drows[r["query"]]["n_sub"]) if h else 1 for r, h in zip(rows, has)])
C5 = np.nan_to_num(np.array([[float(r[k]) for k in ["mean_lp", "min_lp", "first_lp", "first_ent", "n_tok"]] for r in rows]))
Q = np.array([emb[qidx[r["query"]]] for r in rows])
Xs = np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows]))
XD = np.nan_to_num(np.array([[float(drows[r["query"]][k]) if h else 0.0 for k in DFEATS] for r, h in zip(rows, has)]))


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_clf(Xtr, ytr, seed, k=2, hidden=32, epochs=300, lr=0.01, wd=1e-4):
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
        for i, (par, g) in enumerate(zip(params, [Xtr.T @ dh + wd * W1, dh.sum(0), h.T @ dz2 + wd * W2, dz2.sum(0)])):
            m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
            par -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def fit_logreg(X, y, l2=1e-2, lr=0.1, epochs=300):
    w, b0 = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b0)))
        g = (p - y) / len(y)
        w -= lr * (X.T @ g + l2 * w); b0 -= lr * g.sum()
    return w, b0


def folds(y, k, seed):
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(k)]
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            idx[j % k].append(i)
    return [np.array(f) for f in idx]


def auroc(y, s):
    ranks = np.empty(len(s)); ranks[np.argsort(s)] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def zs(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


# out-of-fold: Gate 2 (COMPLEX probability from the query embedding, trained on queries with a wrong draft answer),
# Step 2 score s for B (5 seeds averaged)
p_cx = np.zeros(n)
fs = folds((sA != 1) * 2 + cx, 5, 0)
for i, te in enumerate(fs):
    tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
    non = tr[sA[tr] != 1]
    a, b = zs(Q[non], Q[te])
    pr = softmax(np.maximum(0, b @ (p := train_clf(a, cx[non], 0))[0] + p[1]) @ p[2] + p[3])
    p_cx[te] = pr[:, 1]
s = np.zeros(n)
for seed in range(5):
    fs = folds(okB, 5, seed)
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        a, b = zs(Xs[tr], Xs[te])
        w, b0 = fit_logreg(a, okB[tr])
        s[te] += (b @ w + b0) / 5
complex_ = p_cx > 0.5

sub = np.where(has)[0]
m = len(sub)
print(f"{m} queries with a D answer (HotpotQA {int(cx[sub].sum())}, SQuAD {int((1 - cx[sub]).sum())}) | avg sub-questions {nD[sub].mean():.2f}")
print(f"Gate 2 out-of-fold accuracy on these queries {np.mean(complex_[sub] == (cx[sub] == 1)):.3f}\n")

ones = np.ones(n)
pol = {}                                                       # name -> (correct per query, cost per query)
pol["always B"] = (okB, ones)
pol["always C"] = (okC, nC)
pol["always D"] = (okD, nD.astype(float))
pol["Gate 2: SIMPLE -> B, COMPLEX -> C"] = (np.where(complex_, okC, okB), np.where(complex_, nC, ones))
pol["Gate 2: SIMPLE -> B, COMPLEX -> D"] = (np.where(complex_, okD, okB), np.where(complex_, nD, ones))
for f in (0.2, 0.3):
    low = np.zeros(n, bool)
    low[sub[np.argsort(s[sub])[:int(round(f * m))]]] = True    # lowest f of the Step 2 score within the subset
    pol[f"B, retry lowest {int(f * 100)}% -> C"] = (np.where(low, okC, okB), np.where(low, 1 + nC, ones))
    pol[f"B, retry lowest {int(f * 100)}% -> D"] = (np.where(low, okD, okB), np.where(low, 1 + nD, ones))
best = np.maximum(np.maximum(okB, okC), okD)
cheap = np.where(okB == 1, 1, np.where(okC == 1, nC, np.where(okD == 1, nD, 1)))
pol["oracle best of B / C / D"] = (best, cheap.astype(float))

print(f"{'policy':38s} {'accuracy':>9} {'searches':>9}")
for name, (ok, cost) in pol.items():
    print(f"{name:38s} {ok[sub].mean():9.3f} {cost[sub].mean():9.2f}")

print("\nper dataset: accuracy (avg searches)")
for ds, mask in (("HotpotQA", cx[sub] == 1), ("SQuAD", cx[sub] == 0)):
    ii = sub[mask]
    if len(ii):
        print(f"  {ds:9s} n={len(ii):4d} | B {okB[ii].mean():.3f} (1.00) | C {okC[ii].mean():.3f} ({nC[ii].mean():.2f}) | "
              f"D {okD[ii].mean():.3f} ({nD[ii].mean():.2f})")

rng = np.random.default_rng(0)
boots = rng.integers(0, m, (1000, m))


def diff(a, b):
    d = pol[a][0][sub] - pol[b][0][sub]
    r = d[boots].mean(1)
    return d.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5)


print("\naccuracy difference (paired bootstrap, 95% interval)")
for a, b in (("Gate 2: SIMPLE -> B, COMPLEX -> D", "always B"), ("Gate 2: SIMPLE -> B, COMPLEX -> C", "always B"),
             ("Gate 2: SIMPLE -> B, COMPLEX -> D", "Gate 2: SIMPLE -> B, COMPLEX -> C"), ("always D", "always C"),
             ("B, retry lowest 30% -> D", "B, retry lowest 30% -> C")):
    d, lo, hi = diff(a, b)
    print(f"  {a} minus {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# how well does D's own generation confidence separate correct from wrong D answers (5-fold, 5 seeds)?
au = []
for seed in range(5):
    sc = np.zeros(m)
    fs = folds(okD[sub], 5, seed)
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        a, b = zs(XD[sub][tr], XD[sub][te])
        w, b0 = fit_logreg(a, okD[sub][tr])
        sc[te] = b @ w + b0
    au.append(auroc(okD[sub], sc))
print(f"\nAUROC of D's generation confidence for 'D is correct': {np.mean(au):.3f} (Step 2 score of B on the same queries: {auroc(okB[sub], s[sub]):.3f} for 'B is correct')")