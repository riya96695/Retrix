"""Part 3 with conformal risk control (Angelopoulos, Bates, Fisch, Lei, Schuster 2022), 7B + hybrid, data/run7b.csv.
Score s = out-of-fold logistic-regression score from the 17 Step 2 signals (same as exp_part3.py).
Threshold t: answer when s >= t. Per-query loss L_i(t) = 1[answered and wrong], bounded by B = 1 and non-increasing in t.
CRC picks the smallest t with  (n * mean_cal L(t) + B) / (n + 1) <= alpha,  which guarantees
E[ L(t) ] = P(a query is answered AND wrong) <= alpha  for a new query (expectation over the calibration draw,
exchangeable data). This is a finite-sample, distribution-free guarantee, no binomial grid needed.
Note: alpha here bounds the share of ALL queries that are answered wrongly. The error among answered queries
(selective risk, what exp_part3.py bounds) is reported too, but it is not what CRC controls.
200 random 50/50 calibration/test splits. Then a final t on all 1200 queries for rag.py.
Run: python src/exp_crc.py
"""
import json
import os

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
ALPHAS, REPEATS = (0.10, 0.15, 0.20, 0.25, 0.30), 200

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


s = np.zeros(n)                                           # out-of-fold score, averaged over 5 seeds
for seed in range(5):
    fs = folds(okB, 5, seed)
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-8
        w, b0 = fit((Xs[tr] - mu) / sd, okB[tr])
        s[te] += (((Xs[te] - mu) / sd) @ w + b0) / 5


def crc_threshold(s_cal, ok_cal, alpha):
    """Smallest t (largest accepted set) whose CRC-adjusted empirical risk is <= alpha. inf = answer nothing."""
    m = len(s_cal)
    order = np.argsort(-s_cal)
    wrong_cum = np.cumsum(1 - ok_cal[order])              # wrong answers among the top-k scored queries
    ok_k = (wrong_cum + 1) / (m + 1) <= alpha             # (m * (wrong/m) + B) / (m + 1)
    if not ok_k.any():
        return np.inf
    k = np.where(ok_k)[0].max() + 1                       # risk is non-decreasing in k, so take the largest k
    return s_cal[order][k - 1]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


res = {a: {"cov": [], "risk_all": [], "cond_err": [], "viol": []} for a in ALPHAS}
rng = np.random.default_rng(0)
for _ in range(REPEATS):
    perm = rng.permutation(n)
    cal, te = perm[: n // 2], perm[n // 2:]
    for a in ALPHAS:
        t = crc_threshold(s[cal], okB[cal], a)
        acc = s[te] >= t
        wrong_ans = acc & (okB[te] == 0)
        res[a]["cov"].append(acc.mean())
        res[a]["risk_all"].append(wrong_ans.mean())
        res[a]["cond_err"].append(1 - okB[te][acc].mean() if acc.any() else np.nan)

print(f"{n} queries | B accuracy without filtering {okB.mean():.3f} (answered-and-wrong share {1 - okB.mean():.3f})")
print(f"{REPEATS} random 50/50 splits, conformal risk control (loss = answered and wrong)\n")
print(f"{'alpha':>6} {'coverage':>9} {'risk (all)':>11} {'<= alpha?':>10} {'error|answered':>15} {'accuracy|answered':>18}")
for a in ALPHAS:
    r = res[a]
    risk = np.mean(r["risk_all"])
    ce = np.nanmean(r["cond_err"])
    print(f"{a:>6.2f} {np.mean(r['cov']):>9.3f} {risk:>11.3f} {('yes' if risk <= a else 'NO'):>10} {ce:>15.3f} {1 - ce:>18.3f}")

print("\nFinal t (all 1200 queries). rag.py: use t(prob) on answer_confidence")
for a in ALPHAS:
    t = crc_threshold(s, okB, a)
    if np.isinf(t):
        print(f"alpha {a:.2f}: not reachable")
        continue
    acc = s >= t
    print(f"alpha {a:.2f}: t(logit)={t:.4f}  t(prob)={sigmoid(t):.4f}  coverage {acc.mean():.3f}  "
          f"in-sample error|answered {1 - okB[acc].mean():.3f}")