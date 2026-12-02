"""RL router for live use. Loads models/rl_router.npz written by train_rl_router.py.
Input: a dict with the 22 features (17 Step 2 signals from the B answer + 5 draft-answer confidence features).
Output: the action with the highest policy probability (average of 5 trained networks): ANSWER_B / RETRY_C / REFUSE.
"""
import os

import numpy as np

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "rl_router.npz")
ACTIONS = ["ANSWER_B", "RETRY_C", "REFUSE"]


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class RLRouter:
    def __init__(self, path=PATH):
        z = np.load(path)
        self.names = [str(n) for n in z["feat_names"]]
        self.mu, self.sd = z["mu"], z["sd"]
        self.lam = float(z["lam"])
        self.nets = [(z[f"W1_{i}"], z[f"b1_{i}"], z[f"W2_{i}"], z[f"b2_{i}"]) for i in range(int(z["n_nets"]))]

    def predict(self, feats):
        x = (np.array([[float(feats[n]) for n in self.names]]) - self.mu) / self.sd
        p = np.mean([_softmax(np.maximum(0, x @ W1 + b1) @ W2 + b2)[0] for W1, b1, W2, b2 in self.nets], axis=0)
        return {"action": ACTIONS[int(p.argmax())], "probs": {a: round(float(v), 4) for a, v in zip(ACTIONS, p)}}