"""RL router (contextual bandit, REINFORCE) vs the supervised reward policy and cutoff-style baselines.
Same data, actions, reward and features as exp_reward_policy.py. Difference: the RL router only sees the reward of the
action it chose (bandit feedback) and learns a softmax policy with the policy-gradient (REINFORCE) rule, with a mean-reward
baseline and an entropy bonus for exploration. The supervised policy sees all three rewards of every training query.

NEW (28 Nov 2026): (1) two "B + refuse lowest x%" baselines (x = 10, 15) built from the Step 2 score, and
(2) a paired bootstrap over queries: RL router minus every other policy, mean reward difference with a 95% interval.
Per-query reward of a learned policy = average over the 5 seeds, so the interval reflects which queries were sampled
(not the training randomness, which the seed averaging already smooths).
Run: python src/exp_rl_router.py
---- (original description of the supervised policy) ----
Learned routing policy (offline, from logged outcomes). data/run7b.csv = 7B + hybrid run.
Actions per query: ANSWER_B (use B's answer) | RETRY_C (use C's answer) | REFUSE.
Reward: correct +1, wrong -1, refuse 0, minus LAMBDA per search (B = 1 search, C = 1 + C rounds, refuse = 1 search).
All three rewards are known for every logged query, so the policy is trained by regression on them (scratch NumPy MLP,
3 outputs) and picks the action with the highest predicted reward. Out-of-fold, 5-fold x 5 seeds, relaxed matcher.
Inputs: the 17 Step 2 signals + the 5 Part 1 confidence features (no information from C is used).
Reference policies: always B, always C, oracle (best action per query), and B + retry the lowest 20/30% by the Step 2 score.
"""
import json
import os

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
CONF = ["mean_lp", "min_lp", "first_lp", "first_ent", "n_tok"]
LAMBDAS, WRONG, SEEDS = (0.05, 0.1, 0.2), -1.0, 5
NAMES = ["ANSWER_B", "RETRY_C", "REFUSE"]
N_BOOT = 2000

rows = load_rows(os.path.join(DATA, "run7b.csv"))
assert rows, "data/run7b.csv is missing or empty"
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
okB = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)]).astype(int)
okC = np.array([relaxed_correct(r["ans_C"], g) for r, g in zip(rows, gold)]).astype(int)
nC = np.array([int(r["n_rounds"]) for r in rows])
Xs = np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows]))
X = np.hstack([Xs, np.nan_to_num(np.array([[float(r[k]) for k in CONF] for r in rows]))])
SEARCH = np.stack([np.ones(n), 1 + nC, np.ones(n)], axis=1)                      # searches per action
CORRECT = np.stack([okB, okC, np.zeros(n)], axis=1)                              # counts as correct (refuse = no)
BASE = np.stack([np.where(okB == 1, 1.0, WRONG), np.where(okC == 1, 1.0, WRONG), np.zeros(n)], axis=1)


def folds(y, k, seed):
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(k)]
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            idx[j % k].append(i)
    return [np.array(f) for f in idx]


def fit_logreg(Xtr, y, l2=1e-2, lr=0.1, epochs=300):
    w, b0 = np.zeros(Xtr.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(Xtr @ w + b0)))
        g = (p - y) / len(y)
        w -= lr * (Xtr.T @ g + l2 * w); b0 -= lr * g.sum()
    return w, b0


def train_reg(Xtr, Ytr, seed, hidden=32, epochs=300, lr=0.01, wd=1e-4):
    rng = np.random.default_rng(seed)
    d, k = Xtr.shape[1], Ytr.shape[1]
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, k)); b2 = np.zeros(k)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, epochs + 1):
        h = np.maximum(0, Xtr @ W1 + b1)
        out = h @ W2 + b2
        dz2 = 2 * (out - Ytr) / len(Ytr)
        dh = dz2 @ W2.T
        dh[h <= 0] = 0
        grads = [Xtr.T @ dh + wd * W1, dh.sum(0), h.T @ dz2 + wd * W2, dz2.sum(0)]
        for i, (par, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            par -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def predict_reg(params, Xte):
    W1, b1, W2, b2 = params
    return np.maximum(0, Xte @ W1 + b1) @ W2 + b2


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_rl(Xtr, Rtr, seed, hidden=32, steps=1500, lr=0.01, beta=0.01, wd=1e-4):
    """REINFORCE: sample an action per training query, observe only its reward, push up the log-prob of actions that
    beat the mean reward. The entropy bonus beta keeps the policy exploring early on."""
    rng = np.random.default_rng(seed)
    d, k = Xtr.shape[1], Rtr.shape[1]
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.01, (hidden, k)); b2 = np.zeros(k)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    idx = np.arange(len(Xtr))
    for t in range(1, steps + 1):
        h = np.maximum(0, Xtr @ W1 + b1)
        p = softmax(h @ W2 + b2)
        a = (p.cumsum(1) > rng.random((len(Xtr), 1))).argmax(1)          # sample one action per query
        r = Rtr[idx, a]                                                   # bandit feedback: only the chosen action
        adv = r - r.mean()
        onehot = np.eye(k)[a]
        ent = -(p * np.log(p + 1e-12)).sum(1, keepdims=True)
        dz2 = (adv[:, None] * (p - onehot) + beta * p * (np.log(p + 1e-12) + ent)) / len(Xtr)
        dh = dz2 @ W2.T
        dh[h <= 0] = 0
        grads = [Xtr.T @ dh + wd * W1, dh.sum(0), h.T @ dz2 + wd * W2, dz2.sum(0)]
        for i, (par, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            par -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def metrics(act, R):
    i = np.arange(n)
    corr = CORRECT[i, act]
    answered = act != 2
    return (corr.mean(), corr[answered].mean() if answered.any() else np.nan, answered.mean(),
            SEARCH[i, act].mean(), R[i, act].mean(), np.bincount(act, minlength=3) / n)


res = {}
rv = {}                       # (lambda, policy) -> per-query reward, averaged over seeds (for the bootstrap)


def record(lam, name, act, R, weight=1.0):
    res.setdefault((lam, name), []).append(metrics(act, R))
    rv[(lam, name)] = rv.get((lam, name), 0) + weight * R[np.arange(n), act]


RL = "RL router (REINFORCE, bandit feedback)"
SUP = "supervised policy (sees all rewards)"

for lam in LAMBDAS:
    R = BASE - lam * SEARCH
    record(lam, "always B", np.zeros(n, int), R)
    record(lam, "always C", np.ones(n, int), R)
    record(lam, "oracle (best action per query)", R.argmax(1), R)

for seed in range(SEEDS):
    fs = folds(okB * 2 + okC, 5, seed)
    s = np.zeros(n)                                       # Step 2 score, out-of-fold (for the cutoff baselines)
    pred = {lam: np.zeros((n, 3)) for lam in LAMBDAS}
    predrl = {lam: np.zeros((n, 3)) for lam in LAMBDAS}
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-8
        w, b0 = fit_logreg((Xs[tr] - mu) / sd, okB[tr])
        s[te] = ((Xs[te] - mu) / sd) @ w + b0
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        for lam in LAMBDAS:
            R = BASE - lam * SEARCH
            pred[lam][te] = predict_reg(train_reg((X[tr] - mu) / sd, R[tr], seed), (X[te] - mu) / sd)
            predrl[lam][te] = predict_reg(train_rl((X[tr] - mu) / sd, R[tr], seed), (X[te] - mu) / sd)
    for lam in LAMBDAS:
        R = BASE - lam * SEARCH
        record(lam, SUP, pred[lam].argmax(1), R, 1 / SEEDS)
        record(lam, RL, predrl[lam].argmax(1), R, 1 / SEEDS)
        for f in (0.2, 0.3):
            act = np.zeros(n, int)
            act[np.argsort(s)[:int(round(f * n))]] = 1
            record(lam, f"B + retry lowest {int(f * 100)}% (cutoff-style)", act, R, 1 / SEEDS)
        for f in (0.1, 0.15):                              # new: refuse the lowest x% by the Step 2 score
            act = np.zeros(n, int)
            act[np.argsort(s)[:int(round(f * n))]] = 2
            record(lam, f"B + refuse lowest {int(f * 100)}% (cutoff-style)", act, R, 1 / SEEDS)

print(f"{n} queries | B {okB.mean():.3f}, C {okC.mean():.3f}, avg C rounds {nC.mean():.2f} | wrong = {WRONG}, refuse = 0")
print("accuracy (all) counts refused queries as wrong; reward = mean reward per query\n")
for lam in LAMBDAS:
    print(f"lambda = {lam}")
    print(f"  {'policy':46s} {'acc(all)':>9} {'acc(ans)':>9} {'answered':>9} {'searches':>9} {'reward':>8}  B/C/refuse")
    for (l, name), v in res.items():
        if l != lam:
            continue
        a = np.array([x[:5] for x in v], dtype=float)
        mix = np.mean([x[5] for x in v], axis=0)
        m = np.nanmean(a, axis=0)
        print(f"  {name:46s} {m[0]:9.3f} {m[1]:9.3f} {m[2]:9.1%} {m[3]:9.2f} {m[4]:8.3f}  "
              f"{mix[0]:.0%}/{mix[1]:.0%}/{mix[2]:.0%}")
    print()

# ---- paired bootstrap over queries: RL router minus every other policy ----
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, n, size=(N_BOOT, n))
print(f"Paired bootstrap ({N_BOOT} resamples of the {n} queries): RL router reward minus other policy, 95% interval")
print("'RL better' = share of resamples where the RL router has the higher mean reward\n")
for lam in LAMBDAS:
    print(f"lambda = {lam}   (RL router mean reward {rv[(lam, RL)].mean():.3f})")
    print(f"  {'RL router minus':46s} {'diff':>8} {'95% interval':>20} {'RL better':>10}")
    for (l, name) in rv:
        if l != lam or name == RL:
            continue
        d = rv[(lam, RL)] - rv[(lam, name)]
        boots = d[boot_idx].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  {name:46s} {d.mean():+8.3f} {f'[{lo:+.3f}, {hi:+.3f}]':>20} {(boots > 0).mean():>10.1%}")
    print()