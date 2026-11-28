"""Fairer evaluation: relaxed match vs token-F1 vs F1>=0.5, for A, B, C and the final system (B + retry lowest 30% with C).
Run: python src/exp_f1_eval.py   (reads data/run7b.csv)
"""
import json
import os
import re
import string
from collections import Counter

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
FRAC = 0.30
P = set(string.punctuation)

rows = load_rows(os.path.join(DATA, "run7b.csv"))
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
ds = np.array([r["source_dataset"] for r in rows])
nC = np.array([int(r["n_rounds"]) for r in rows])


def toks(s):
    s = "".join(c for c in s.lower() if c not in P)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def f1(a, g):
    ta, tb = toks(a), toks(g)
    c = sum((Counter(ta) & Counter(tb)).values())
    if not c:
        return 0.0
    p, r = c / len(ta), c / len(tb)
    return 2 * p * r / (p + r)


def scores(col):
    rel = np.array([relaxed_correct(r[col], g) for r, g in zip(rows, gold)], float)
    ff = np.array([max(f1(r[col], g) for g in gs) for r, gs in zip(rows, gold)])
    return {"relaxed": rel, "F1": ff, "F1>=0.5": (ff >= 0.5).astype(float)}


S = {"A": scores("ans_A"), "B": scores("ans_B"), "C": scores("ans_C")}

# Step 2 score, out-of-fold (target = B correct, relaxed), same as eval7b
X = np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows]))
y = S["B"]["relaxed"].astype(int)


def fit(Xt, yy, l2=1e-2, lr=0.1, epochs=300):
    w, b = np.zeros(Xt.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(Xt @ w + b)))
        g = (p - yy) / len(yy)
        w -= lr * (Xt.T @ g + l2 * w); b -= lr * g.sum()
    return w, b


def folds(yy, k, seed):
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(k)]
    for c in (0, 1):
        ids = np.where(yy == c)[0]; rng.shuffle(ids)
        for j, i in enumerate(ids):
            idx[j % k].append(i)
    return [np.array(f) for f in idx]


final = {m: [] for m in S["B"]}
cost = []
for seed in range(5):
    oof = np.zeros(n); fs = folds(y, 5, seed)
    for i, te in enumerate(fs):
        tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        w, b = fit((X[tr] - mu) / sd, y[tr])
        oof[te] = ((X[te] - mu) / sd) @ w + b
    retry = np.zeros(n, bool); retry[np.argsort(oof)[:int(round(FRAC * n))]] = True
    for m in final:
        final[m].append(np.where(retry, S["C"][m], S["B"][m]))
    cost.append(np.where(retry, 1 + nC, 1).mean())
S["final (B+retry30%)"] = {m: np.mean(v, axis=0) for m, v in final.items()}

print(f"{n} queries | final system avg searches {np.mean(cost):.2f}\n")
print(f"{'system':22s}{'relaxed':>9s}{'mean F1':>9s}{'F1>=0.5':>9s}   squad(rel/F1)   hotpot(rel/F1)")
for name, d in S.items():
    sq, hp = ds == "squad", ds == "hotpotqa"
    print(f"{name:22s}{d['relaxed'].mean():9.3f}{d['F1'].mean():9.3f}{d['F1>=0.5'].mean():9.3f}"
          f"   {d['relaxed'][sq].mean():.3f}/{d['F1'][sq].mean():.3f}   {d['relaxed'][hp].mean():.3f}/{d['F1'][hp].mean():.3f}")