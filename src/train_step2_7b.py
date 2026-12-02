"""Fit the Step 2 confidence score for the 7B + hybrid setup on all 1200 queries and save models/step2_7b.npz.
Same model as eval7b.py: standardized 17 signals -> L2 logistic regression (lr 0.1, L2 0.01, 300 epochs),
target = B's answer is correct (relaxed match). Used live to show answer_confidence (0..1).
Run: python src/train_step2_7b.py
"""
import json
import os

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "step2_7b.npz")

rows = load_rows(os.path.join(DATA, "run7b.csv"))
assert rows, "data/run7b.csv is missing or empty"
y = np.array([relaxed_correct(r["ans_B"], json.loads(r["gold_answers"])) for r in rows]).astype(int)
X = np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows]))
mu, sd = X.mean(0), X.std(0) + 1e-8
Z = (X - mu) / sd
w, b0 = np.zeros(Z.shape[1]), 0.0
for _ in range(300):
    p = 1 / (1 + np.exp(-(Z @ w + b0)))
    g = (p - y) / len(y)
    w -= 0.1 * (Z.T @ g + 1e-2 * w); b0 -= 0.1 * g.sum()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT, w=w, b=np.array(b0), mu=mu, sd=sd, names=np.array(FEATS))
s = Z @ w + b0
ranks = np.empty(len(s)); ranks[np.argsort(s)] = np.arange(1, len(s) + 1)
n1 = y.sum()
print("saved", os.path.abspath(OUT))
print(f"in-sample AUROC {(ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)):.3f} (sanity check only; "
      f"the reported AUROC is out-of-fold)")