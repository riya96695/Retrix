"""Learning curve: does more training data help? Fixed 20% test split, train on a growing fraction of the rest.
Task 1: Gate 1 (A correct or not) from the 5 confidence features -> AUROC
Task 2: simple vs complex (SQuAD vs HotpotQA) from query unigrams+bigrams -> accuracy
Run: python src/exp_learning_curve.py   (reads data/run7b.csv)
"""
import json
import os
from collections import Counter

import numpy as np

from common import DATA, load_rows, relaxed_correct

CONF = ["mean_lp", "min_lp", "first_lp", "first_ent", "n_tok"]
rows = load_rows(os.path.join(DATA, "run7b.csv"))
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
yA = np.array([relaxed_correct(r["ans_A"], g) for r, g in zip(rows, gold)]).astype(int)
yC = np.array(["hotpot" in r["source_dataset"].lower() for r in rows]).astype(int)
XC = np.nan_to_num(np.array([[float(r[k]) for k in CONF] for r in rows]))

# bag of words (vocab from all queries, no labels used)
def toks(q):
    w = "".join(c if c.isalnum() or c == " " else " " for c in q.lower()).split()
    return w + [a + "_" + b for a, b in zip(w, w[1:])]
cnt = Counter(t for r in rows for t in set(toks(r["query"])))
vocab = {t: i for i, (t, c) in enumerate(cnt.most_common(4000)) if c >= 2}
XW = np.zeros((n, len(vocab)))
for i, r in enumerate(rows):
    for t in toks(r["query"]):
        if t in vocab:
            XW[i, vocab[t]] = 1.0


def fit(X, y, l2=1e-2, lr=0.1, epochs=300):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = (p - y) / len(y)
        w -= lr * (X.T @ g + l2 * w); b -= lr * g.sum()
    return w, b


def auroc(y, s):
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def curve(X, y, metric, fracs=(0.2, 0.4, 0.6, 0.8, 1.0), seeds=10):
    out = {f: [] for f in fracs}
    for s in range(seeds):
        rng = np.random.default_rng(s)
        idx = rng.permutation(n); te, pool = idx[: n // 5], idx[n // 5:]
        for f in fracs:
            tr = pool[: int(len(pool) * f)]
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            w, b = fit((X[tr] - mu) / sd, y[tr])
            sc = ((X[te] - mu) / sd) @ w + b
            out[f].append(metric(y[te], sc))
    return out


for name, X, y, m in [("Gate 1: A correct from confidence (AUROC)", XC, yA, auroc),
                      ("Simple vs complex from query words (accuracy)", XW, yC,
                       lambda yy, sc: ((sc > 0).astype(int) == yy).mean())]:
    res = curve(X, y, m)
    print(f"\n{name}")
    for f, v in res.items():
        print(f"  {int(f * 100):3d}% train ({int(len(res) and (n - n // 5) * f):4d} queries): {np.mean(v):.3f} +- {np.std(v):.3f}")