"""Train the final RL router (contextual bandit, REINFORCE) on all 1200 queries and save it to models/rl_router.npz.
Actions: ANSWER_B | RETRY_C | REFUSE. Reward: correct +1, wrong -1, refuse 0, minus LAMBDA per search
(B = 1 search, C = 1 + C rounds, refuse = 1). Bandit feedback: only the reward of the sampled action is used.
Inputs (22): the 17 Step 2 signals of the B answer + the 5 draft-answer confidence features. 5 networks (seeds 0-4)
are trained and their probabilities are averaged at inference.
Run: python src/train_rl_router.py          (LAMBDA = 0.1)
     python src/train_rl_router.py 0.2      (another LAMBDA)
"""
import json
import os
import sys

import numpy as np

from common import DATA, load_rows, relaxed_correct

FEATS = ["bm25_top1", "bm25_gap", "bm25_mean", "bm25_top1_per_tok", "agree_mean", "agree_min",
         "b_mean_lp", "b_min_lp", "b_first_lp", "b_mean_ent", "b_max_ent", "b_n_tok",
         "lex_all", "lex_top1", "sem_top1", "sem_max", "sem_mean"]
CONF = ["mean_lp", "min_lp", "first_lp", "first_ent", "n_tok"]
NAMES = FEATS + CONF
WRONG, N_NETS = -1.0, 5
LAM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "rl_router.npz")

rows = load_rows(os.path.join(DATA, "run7b.csv"))
assert rows, "data/run7b.csv is missing or empty"
n = len(rows)
gold = [json.loads(r["gold_answers"]) for r in rows]
okB = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)]).astype(int)
okC = np.array([relaxed_correct(r["ans_C"], g) for r, g in zip(rows, gold)]).astype(int)
nC = np.array([int(r["n_rounds"]) for r in rows])
X = np.nan_to_num(np.array([[float(r[k]) for k in NAMES] for r in rows]))
SEARCH = np.stack([np.ones(n), 1 + nC, np.ones(n)], axis=1)
R = np.stack([np.where(okB == 1, 1.0, WRONG), np.where(okC == 1, 1.0, WRONG), np.zeros(n)], axis=1) - LAM * SEARCH


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_rl(Xtr, Rtr, seed, hidden=32, steps=1500, lr=0.01, beta=0.01, wd=1e-4):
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
        r = Rtr[idx, a]                                                   # bandit feedback: chosen action only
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


mu, sd = X.mean(0), X.std(0) + 1e-8
Z = (X - mu) / sd
save = {"feat_names": np.array(NAMES), "mu": mu, "sd": sd, "lam": np.array(LAM), "n_nets": np.array(N_NETS)}
for i in range(N_NETS):
    W1, b1, W2, b2 = train_rl(Z, R, i)
    save.update({f"W1_{i}": W1, f"b1_{i}": b1, f"W2_{i}": W2, f"b2_{i}": b2})
    print(f"trained network {i + 1}/{N_NETS}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT, **save)
print("saved", os.path.abspath(OUT), f"| lambda = {LAM}")

# sanity check: reload through the inference class and route the training queries (in-sample, not a result)
from rl_router import ACTIONS, RLRouter

router = RLRouter()
act = np.array([ACTIONS.index(router.predict(dict(zip(NAMES, X[i])))["action"]) for i in range(n)])
i = np.arange(n)
print(f"in-sample: B {np.mean(act == 0):.0%} | C {np.mean(act == 1):.0%} | refuse {np.mean(act == 2):.0%} | "
      f"mean reward {R[i, act].mean():.3f} | searches {SEARCH[i, act].mean():.2f}")