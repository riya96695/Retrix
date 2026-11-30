"""Part 4: score-based decision (answer / retry with multi-step C / refuse), using the Part 3 threshold.
Uses data/run7b.csv. s = out-of-fold Step 2 score (same as exp_part3.py). Per random 50/50 split (200 splits):
  - calibrate t on the calibration half (Clopper-Pearson bound, target error ALPHA, as in exp_part3.py)
  - test half: s >= t -> answer with B (1 search); s < t -> retry with C (1 + C rounds searches)
  - optional refusal: among the queries below t, the lowest REFUSE fraction of the calibration scores are refused
    (they cost 1 search, B only, and give no answer)
Reports accuracy over ALL queries (refused count as wrong), accuracy over ANSWERED queries, share answered, avg searches.
Run: python src/exp_part4.py
"""
import json
import os
from functools import lru_cache

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
ALPHAS, REFUSE, DELTA, REPEATS, GRID = (0.3, 0.2), (0.0, 0.1, 0.2), 0.1, 200, np.arange(0.05, 1.001, 0.05)

rows = load_rows(os.path.join(DATA, "run7b.csv"))
assert rows, "data/run7b.csv is missing or empty"
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
okB = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)]).astype(int)
okC = np.array([relaxed_correct(r["ans_C"], g) for r, g in zip(rows, gold)]).astype(int)
nC = np.array([int(r["n_rounds"]) for r in rows])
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

LF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 5001)))])


@lru_cache(maxsize=None)
def cp_upper(k, e, d):
    if e >= k:
        return 1.0
    i = np.arange(e + 1)
    logc = LF[k] - LF[i] - LF[k - i]

    def cdf(p):
        return np.exp(logc + i * np.log(p) + (k - i) * np.log1p(-p)).sum()

    lo, hi = e / k, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > d else (lo, mid)
    return hi


def pick_threshold(s_cal, ok_cal, alpha):
    order = np.argsort(-s_cal)
    err = 1 - ok_cal[order]
    best_t, d = np.inf, DELTA / len(GRID)
    for c in GRID:
        k = max(int(round(c * len(s_cal))), 1)
        if cp_upper(k, int(err[:k].sum()), round(d, 6)) <= alpha:
            best_t = s_cal[order][k - 1]
    return best_t


res = {}
rng = np.random.default_rng(0)
for _ in range(REPEATS):
    perm = rng.permutation(n)
    cal, te = perm[: n // 2], perm[n // 2:]
    for a in ALPHAS:
        t = pick_threshold(s[cal], okB[cal], a)
        below_cal = s[cal][s[cal] < t]
        for rf in REFUSE:
            t_ref = np.quantile(below_cal, rf) if (rf > 0 and len(below_cal)) else -np.inf
            ans = s[te] >= t
            refuse = (~ans) & (s[te] < t_ref)
            retry = (~ans) & (~refuse)
            correct = np.where(ans, okB[te], np.where(retry, okC[te], 0))
            answered = ~refuse
            cost = np.where(ans, 1, np.where(retry, 1 + nC[te], 1))
            res.setdefault((a, rf), []).append((correct.mean(), correct[answered].mean() if answered.any() else np.nan,
                                                answered.mean(), cost.mean()))

print(f"{n} queries | B {okB.mean():.3f}, C {okC.mean():.3f}, avg C rounds {nC.mean():.2f} | {REPEATS} splits")
print("reference from eval7b.py: B + retry lowest 30% -> C = 0.695 accuracy at 1.67 searches\n")
print(f"{'target error':>12} {'refuse':>7} {'acc (all)':>10} {'acc (answered)':>15} {'answered':>9} {'searches':>9}")
for (a, rf), v in res.items():
    m = np.nanmean(np.array(v), axis=0)
    print(f"{a:>12.2f} {rf:>7.0%} {m[0]:>10.3f} {m[1]:>15.3f} {m[2]:>9.1%} {m[3]:>9.2f}")
