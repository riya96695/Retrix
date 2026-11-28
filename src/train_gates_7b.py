"""Train the Step 1 gates again on the 7B data (data/run7b.csv) and save models/cascade7b.npz (same format as cascade.npz,
loadable with cascade.CascadeRouter(path)).
Gate 1: NO vs retrieve from the 5 draft-answer confidence features of the 7B run (mean_lp, min_lp, first_lp, first_ent, n_tok).
Gate 2: SIMPLE vs COMPLEX from the query embedding (data/emb_query.npy), trained only on queries whose draft answer is wrong.
Labels: draft answer A correct (strict, correct_A) -> NO; else HotpotQA -> COMPLEX; else SQuAD -> SIMPLE (dataset-defined).
Same scratch MLP as train_cascade.py (1 hidden layer of 32, Adam, class-weighted cross-entropy).
Run: python src/train_gates_7b.py
"""
import os

import numpy as np

from common import DATA, load_rows

CONF = ["mean_lp", "min_lp", "first_lp", "first_ent", "n_tok"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "cascade7b.npz")

rows = load_rows(os.path.join(DATA, "run7b.csv"))
lab = load_rows(os.path.join(DATA, "labels_relaxed.csv"))
emb = np.load(os.path.join(DATA, "emb_query.npy"))
assert len(emb) == len(lab), "emb_query.npy and labels_relaxed.csv have different lengths"
qidx = {r["query"]: i for i, r in enumerate(lab)}
rows = [r for r in rows if r["query"] in qidx]
sA = np.array([int(r["correct_A"]) for r in rows])
cx = np.array(["hotpot" in r["source_dataset"].lower() for r in rows]).astype(int)
C = np.nan_to_num(np.array([[float(r[k]) for k in CONF] for r in rows]))
Q = np.array([emb[qidx[r["query"]]] for r in rows])
y = np.where(sA == 1, 0, np.where(cx == 1, 2, 1))             # 0 NO, 1 SIMPLE, 2 COMPLEX
print(f"{len(y)} queries | NO {(y == 0).sum()} | SIMPLE {(y == 1).sum()} | COMPLEX {(y == 2).sum()}")


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train(Xtr, ytr, seed, k, hidden=32, epochs=300, lr=0.01, wd=1e-4):
    rng = np.random.default_rng(seed)
    d = Xtr.shape[1]
    W1 = rng.normal(0, np.sqrt(2 / d), (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, k)); b2 = np.zeros(k)
    cw = len(ytr) / (k * np.maximum(np.bincount(ytr, minlength=k).astype(float), 1))
    Y = np.eye(k)[ytr]
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, epochs + 1):
        h = np.maximum(0, Xtr @ W1 + b1)
        p = softmax(h @ W2 + b2)
        dz2 = (p - Y) * cw[ytr][:, None] / len(ytr)
        dh = dz2 @ W2.T
        dh[h <= 0] = 0
        grads = [Xtr.T @ dh + wd * W1, dh.sum(0), h.T @ dz2 + wd * W2, dz2.sum(0)]
        for i, (par, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            par -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def fit_gate(X, ylab, seed=0):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    W1, b1, W2, b2 = train((X - mu) / sd, ylab, seed, 2)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "mu": mu, "sd": sd}


g1 = fit_gate(C, (y != 0).astype(int))                        # 0 = NO, 1 = retrieve
non = y != 0
g2 = fit_gate(Q[non], y[non] - 1)                             # 0 = SIMPLE, 1 = COMPLEX
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT, conf_names=np.array(CONF), **{"g1_" + k: v for k, v in g1.items()}, **{"g2_" + k: v for k, v in g2.items()})
print("saved", os.path.abspath(OUT))

from cascade import CascadeRouter                               # sanity check through the inference class (in-sample)

router = CascadeRouter(OUT)
IDX = {"NO_RETRIEVAL": 0, "SINGLE_STEP": 1, "MULTI_STEP": 2}
pred = np.array([IDX[router.predict(dict(zip(CONF, C[i])), Q[i])["route"]] for i in range(len(y))])
print(f"in-sample accuracy {(pred == y).mean():.3f} | predicted NO {(pred == 0).sum()} "
      f"SIMPLE {(pred == 1).sum()} COMPLEX {(pred == 2).sum()} (sanity check only, not a result)")