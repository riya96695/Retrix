"""DistilBERT confidence classifier (7B + hybrid, data/run7b.csv). Run on a GPU (Kaggle/Colab).
Input text: "question: <query> answer: <ans_B>"  ->  label: B's answer is correct (relaxed matcher).
5-fold out-of-fold predictions (1 seed), 3 epochs per fold, so every query is scored by a model that never saw it.
Compares out-of-fold AUROC with the Step 2 logistic score (17 signals, same folds) and with their rank average.
Saves data/distilbert_oof.csv (row index, distilbert score, step2 score, label) for later threshold calibration.
Run: python src/exp_distilbert_conf.py
Needs: pip install transformers torch  (distilbert-base-uncased is downloaded on the first run)
"""
import json
import os

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
MODEL, EPOCHS, BS, LR, MAXLEN, SEED = "distilbert-base-uncased", 3, 16, 3e-5, 128, 0
DEV = "cuda" if torch.cuda.is_available() else "cpu"

rows = load_rows(os.path.join(DATA, "run7b.csv"))
assert rows, "data/run7b.csv is missing or empty"
qkey = next((k for k in ("question", "query") if k in rows[0]), None)
assert qkey, f"no question/query column in run7b.csv, columns: {list(rows[0])}"
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
y = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)]).astype(int)
texts = [f"question: {r[qkey]} answer: {r['ans_B']}" for r in rows]
Xs = np.nan_to_num(np.array([[float(r[k]) for k in FEATS] for r in rows]))


def auroc(score, label):
    """Rank-based AUROC (ties get the average rank)."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                      # average ranks over ties
        m = score == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    pos = label == 1
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


def folds(y, k, seed):
    rng = np.random.default_rng(seed)
    idx = [[] for _ in range(k)]
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            idx[j % k].append(i)
    return [np.array(f) for f in idx]


def fit_logreg(X, yy, l2=1e-2, lr=0.1, epochs=300):
    w, b0 = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b0)))
        g = (p - yy) / len(yy)
        w -= lr * (X.T @ g + l2 * w); b0 -= lr * g.sum()
    return w, b0


tok = AutoTokenizer.from_pretrained(MODEL)


def encode(idx):
    return tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")


def train_predict(tr, te):
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(SEED)
    model.train()
    for _ in range(EPOCHS):
        perm = rng.permutation(tr)
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            enc = {k: v.to(DEV) for k, v in encode(b).items()}
            loss = model(**enc, labels=torch.tensor(y[b]).to(DEV)).loss
            loss.backward(); opt.step(); opt.zero_grad()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(te), 64):
            enc = {k: v.to(DEV) for k, v in encode(te[i:i + 64]).items()}
            lg = model(**enc).logits
            out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())      # logit of "correct"
    return np.concatenate(out)


fs = folds(y, 5, SEED)
d_score, s_score = np.zeros(n), np.zeros(n)
for i, te in enumerate(fs):
    tr = np.concatenate([f for j, f in enumerate(fs) if j != i])
    d_score[te] = train_predict(tr, te)
    mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-8
    w, b0 = fit_logreg((Xs[tr] - mu) / sd, y[tr])
    s_score[te] = ((Xs[te] - mu) / sd) @ w + b0
    print(f"fold {i + 1}/5 done | AUROC distilbert {auroc(d_score[te], y[te]):.3f}  step2 {auroc(s_score[te], y[te]):.3f}")


def rank01(v):
    return np.argsort(np.argsort(v)) / (len(v) - 1)


print(f"\n{n} queries | B accuracy {y.mean():.3f} | out-of-fold AUROC for 'B is correct'")
print(f"  DistilBERT (question + answer text)   {auroc(d_score, y):.3f}")
print(f"  Step 2 logistic (17 signals)          {auroc(s_score, y):.3f}")
print(f"  rank average of both                  {auroc(rank01(d_score) + rank01(s_score), y):.3f}")

out = os.path.join(DATA, "distilbert_oof.csv")
with open(out, "w") as f:
    f.write("row,distilbert_logit,step2_logit,label\n")
    for i in range(n):
        f.write(f"{i},{d_score[i]:.5f},{s_score[i]:.5f},{y[i]}\n")
print(f"\nsaved {out}")