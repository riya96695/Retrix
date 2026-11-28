"""Part 3: calibrate the Step 2 confidence score (7B + hybrid, data/run7b.csv).
Goal: pick a threshold t on the score s so that the error rate among ACCEPTED answers (s >= t) stays <= alpha.
Method: split calibration/test (50/50, 200 random splits). On the calibration half, for a grid of coverage levels,
bound the error of the accepted set with an exact binomial (Clopper-Pearson) upper bound (Bonferroni over the grid,
delta = 0.1) and take the largest accepted set whose bound is <= alpha. Then measure the real error on the test half.
s = out-of-fold logistic-regression score from the 17 signals (same as eval7b.py), averaged over 5 seeds.
Run: python src/exp_part3.py
"""
import json
import os
from functools import lru_cache

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
ALPHAS, DELTA, REPEATS, GRID = (0.4, 0.3, 0.2, 0.15, 0.1), 0.1, 200, np.arange(0.05, 1.001, 0.05)

rows = load_rows(os.path.join(DATA, "run7b.csv"))
assert rows, "data/run7b.csv is missing or empty"
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
okB = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)]).astype(int)
Xs = np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows]))


def fit(X, y, l2=1e-2, lr=0.1, epochs=300):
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


s = np.zeros(n)
for seed in range(5):
    fs = folds(okB, 5, seed)
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-8
        w, b0 = fit((Xs[tr] - mu) / sd, okB[tr])
        s[te] += (((Xs[te] - mu) / sd) @ w + b0) / 5


LF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 5001)))])      # log factorials


@lru_cache(maxsize=None)
def cp_upper(k, e, d):
    """Clopper-Pearson one-sided upper bound on the error rate, given e errors in k accepted answers."""
    if e >= k:
        return 1.0
    i = np.arange(e + 1)
    logc = LF[k] - LF[i] - LF[k - i]

    def cdf(p):                                         # P(Bin(k, p) <= e)
        return np.exp(logc + i * np.log(p) + (k - i) * np.log1p(-p)).sum()

    lo, hi = e / k, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > d else (lo, mid)
    return hi


def pick_threshold(s_cal, ok_cal, alpha):
    order = np.argsort(-s_cal)
    err = 1 - ok_cal[order]
    best_t = np.inf                                    # inf = refuse everything
    d = DELTA / len(GRID)
    for c in GRID:
        k = max(int(round(c * len(s_cal))), 1)
        upper = cp_upper(k, int(err[:k].sum()), round(d, 6))
        if upper <= alpha:
            best_t = s_cal[order][k - 1]
    return best_t


res = {a: {"cov": [], "risk": [], "viol": []} for a in ALPHAS}
rng = np.random.default_rng(0)
for _ in range(REPEATS):
    perm = rng.permutation(n)
    cal, te = perm[: n // 2], perm[n // 2:]
    for a in ALPHAS:
        t = pick_threshold(s[cal], okB[cal], a)
        acc = s[te] >= t
        res[a]["cov"].append(acc.mean())
        if acc.any():
            risk = 1 - okB[te][acc].mean()
            res[a]["risk"].append(risk); res[a]["viol"].append(risk > a)
        else:
            res[a]["viol"].append(False)

print(f"{n} queries | B accuracy without filtering {okB.mean():.3f} (error {1 - okB.mean():.3f})")
print(f"{REPEATS} random 50/50 splits, Clopper-Pearson bound with delta = {DELTA}\n")
print(f"{'target error':>13} {'coverage':>10} {'real error':>11} {'accuracy':>9} {'splits over target':>20}")
for a in ALPHAS:
    r = res[a]
    risk = np.mean(r["risk"]) if r["risk"] else float("nan")
    print(f"{a:>13.2f} {np.mean(r['cov']):>10.3f} {risk:>11.3f} {1 - risk:>9.3f} {np.mean(r['viol']):>19.1%}")
# --- final threshold: calibrated on all 1200 queries ---
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

print("\nFinal t (all 1200 queries). rag.py ke liye t(prob) use karna:")
for a in ALPHAS:
    t = pick_threshold(s, okB, a)
    if np.isinf(t):
        print(f"target {a:.2f}: not reachable")
        continue
    acc = s >= t
    print(f"target {a:.2f}: t(logit)={t:.4f}  t(prob)={sigmoid(t):.4f}  "
          f"coverage {acc.mean():.3f}  in-sample error {1 - okB[acc].mean():.3f}")