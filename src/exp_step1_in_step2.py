"""Does Step 1's no-search answer help the final confidence score?
Features added to the 17 Step 2 signals: conf5 = confidence of the no-search answer, agree = does the no-search answer
match the answer written from the context (token F1 and containment).
Out-of-fold logistic regression (5-fold x 5 seeds), target = B correct (relaxed matcher).
Reports AUROC and the accuracy of 'B + retry the lowest 30% with C'. Run: python src/exp_step1_in_step2.py
"""
import json
import os
import re
import string
from collections import Counter

import numpy as np

from common import DATA, load_rows, relaxed_correct

CONF = ["mean_lp", "min_lp", "first_lp", "first_ent", "n_tok"]
FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
FRAC = 0.30
PUNCT = set(string.punctuation)

rows = load_rows(os.path.join(DATA, "run7b.csv"))
assert rows, "data/run7b.csv is missing or empty"
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
okB = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)])
okC = np.array([relaxed_correct(r["ans_C"], g) for r, g in zip(rows, gold)])
nC = np.array([int(r["n_rounds"]) for r in rows])
y = okB.astype(int)


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def agreement(a, b):
    na, nb = norm(a), norm(b)
    ta, tb = na.split(), nb.split()
    common = sum((Counter(ta) & Counter(tb)).values())
    f1 = 0.0 if not common else 2 * common / (len(ta) + len(tb))
    contain = float(bool(na) and bool(nb) and (na in nb or nb in na))
    return [f1, contain]


X17 = np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows]))
C5 = np.nan_to_num(np.array([[float(r[k]) for k in CONF] for r in rows]))
AG = np.array([agreement(r["ans_A"], r["ans_B"]) for r in rows])
VARIANTS = {"17 signals (current)": X17, "+ confidence of no-search answer": np.hstack([X17, C5]),
            "+ agreement of no-search and context answer": np.hstack([X17, AG]),
            "+ both": np.hstack([X17, C5, AG])}


def fit(X, yy, l2=1e-2, lr=0.1, epochs=300):
    w, b0 = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b0)))
        g = (p - yy) / len(yy)
        w -= lr * (X.T @ g + l2 * w); b0 -= lr * g.sum()
    return w, b0


def folds(yy, k, seed):
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(k)]
    for c in (0, 1):
        ids = np.where(yy == c)[0]; rng.shuffle(ids)
        for j, i in enumerate(ids):
            idx[j % k].append(i)
    return [np.array(f) for f in idx]


def auroc(yy, s):
    ranks = np.empty(len(s)); ranks[np.argsort(s)] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); n0 = len(yy) - n1
    return (ranks[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def policy(score):
    retry = np.zeros(n, bool); retry[np.argsort(score)[:int(round(FRAC * n))]] = True
    return np.where(retry, okC, okB).mean(), np.where(retry, 1 + nC, 1).mean()


print(f"{n} queries | always B {okB.mean():.3f} @1.00 | always C {okC.mean():.3f} @{nC.mean():.2f}")
print(f"\n{'score uses':46s}{'AUROC':>8s}{'retry 30%: accuracy':>22s}{'searches':>10s}")
for name, X in VARIANTS.items():
    au, pol = [], []
    for seed in range(5):
        oof = np.zeros(n); fs = folds(y, 5, seed)
        for i, te in enumerate(fs):
            tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            w, b0 = fit((X[tr] - mu) / sd, y[tr])
            oof[te] = ((X[te] - mu) / sd) @ w + b0
        au.append(auroc(y, oof)); pol.append(policy(oof))
    pa = np.mean([a for a, _ in pol]); pc = np.mean([c for _, c in pol])
    print(f"{name:46s}{np.mean(au):8.3f}{pa:22.3f}{pc:10.2f}")
rng = np.random.default_rng(0)
rr = [policy(rng.random(n)) for _ in range(300)]
print(f"{'random retry (reference)':46s}{0.5:8.3f}{np.mean([a for a, _ in rr]):22.3f}{np.mean([c for _, c in rr]):10.2f}")