"""Where does B (7B + hybrid) fail? Near-miss vs real miss, answer length, per dataset.
Run: python src/exp_error_analysis.py   (reads data/run7b.csv)
"""
import json
import os
import re
import string

import numpy as np

from common import DATA, load_rows, relaxed_correct

rows = load_rows(os.path.join(DATA, "run7b.csv"))
P = set(string.punctuation)


def toks(s):
    s = "".join(c for c in s.lower() if c not in P)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return s.split()


def recall(ans, golds):
    a = set(toks(ans)); best = 0.0
    for g in golds:
        gt = toks(g)
        if gt:
            best = max(best, sum(t in a for t in gt) / len(gt))
    return best


gold = [json.loads(r["gold_answers"]) for r in rows]
ok = np.array([relaxed_correct(r["ans_B"], g) for r, g in zip(rows, gold)])
rec = np.array([recall(r["ans_B"], g) for r, g in zip(rows, gold)])
alen = np.array([len(toks(r["ans_B"])) for r in rows])
glen = np.array([np.mean([len(toks(x)) for x in g]) for g in gold])
ds = np.array([r["source_dataset"] for r in rows])
wrong = ~ok
print(f"B accuracy {ok.mean():.3f} | wrong {wrong.sum()}")
print("\nWrong answers by gold-token recall:")
for lo, hi in [(0, 0.001), (0.001, 0.4), (0.4, 0.8), (0.8, 1.01)]:
    m = wrong & (rec >= lo) & (rec < hi)
    print(f"  recall [{lo:.1f},{min(hi,1):.1f}): {m.sum():4d} ({m.sum()/wrong.sum():.0%} of wrong)")
print(f"\nAnswer length (words): correct {alen[ok].mean():.1f}, wrong {alen[wrong].mean():.1f}, gold {glen.mean():.1f}")
print(f"Wrong answers longer than 3x gold: {(wrong & (alen > 3 * np.maximum(glen, 1))).sum()}")
for d in sorted(set(ds)):
    m = ds == d
    print(f"{d}: B accuracy {ok[m].mean():.3f}")
print("\n10 near-miss examples (recall 0.4-0.8):")
idx = np.where(wrong & (rec >= 0.4) & (rec < 0.8))[0][:10]
for i in idx:
    print(f"- Q: {rows[i]['query'][:90]}\n  gold: {gold[i][:2]} | B: {rows[i]['ans_B'][:100]}")