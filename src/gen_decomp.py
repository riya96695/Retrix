"""Strategy D (decomposition) data for eval_decomp.py. Resumable. Run on a Kaggle GPU (T4 x2).
Per query: Qwen splits the question into at most 3 sub-questions -> one hybrid search (top 3) per sub-question
-> ONE final answer from all retrieved chunks. Cost of D = number of sub-questions.
Writes data/run7b_decomp.csv: query, ans_D, n_sub, subs, d_mean_lp, d_min_lp, d_first_lp, d_mean_ent, d_max_ent, d_n_tok
and data/emb_query.npy (query embeddings in labels_relaxed.csv order) if it does not exist yet.
Run: python src/gen_decomp.py [N]    N = how many queries to run, picked in a fixed random order (default 300).
A partial run is fine: eval_decomp.py only uses the queries that are in run7b_decomp.csv.
"""
import json
import os
import re
import sys

import numpy as np

from common import DATA, load_rows, save_rows

MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_SUB, TOP_K_D = 3, 3
OUT = os.path.join(DATA, "run7b_decomp.csv")
DECOMP_PROMPT = ("Break the question into the smallest independent sub-questions needed to answer it (at most 3). "
                 "If it is already one simple question, return it unchanged. "
                 "Reply with one sub-question per line, no numbering, no explanation.\n\nQuestion: {q}")


def parse_subs(reply, query):
    subs = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if line and line.lower() not in (s.lower() for s in subs):
            subs.append(line)
    return subs[:MAX_SUB] or [query]


if __name__ == "__main__":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import embed as E
    from retriever import HybridRetriever

    N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    with open(os.path.join(DATA, "corpus.jsonl"), encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    by_id = {d["doc_id"]: d for d in docs}
    retr = HybridRetriever(docs)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto").eval()
    _eos = model.generation_config.eos_token_id
    EOS = set(_eos if isinstance(_eos, (list, tuple)) else [_eos]) | {tok.eos_token_id}
    EOS.discard(None)

    @torch.no_grad()
    def embed_quiet(texts, bs=32):      # same as embed.embed (bge-small, 128 tokens, CLS, L2), without printing
        out = []
        for i in range(0, len(texts), bs):
            enc = retr.tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                           return_tensors="pt").to(E.DEVICE)
            h = retr.model(**enc).last_hidden_state[:, 0]
            out.append((h / h.norm(dim=1, keepdim=True)).cpu().numpy())
        return np.concatenate(out)

    def generate(prompt, max_new, scores=False):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, pad_token_id=tok.eos_token_id, do_sample=False, max_new_tokens=max_new,
                                 return_dict_in_generate=scores, output_scores=scores)
        seq = (out.sequences if scores else out)[0, inp["input_ids"].shape[1]:].tolist()
        return (seq, out.scores) if scores else tok.decode(seq, skip_special_tokens=True).strip()

    def run_d(query):
        subs = parse_subs(generate(DECOMP_PROMPT.format(q=query), 80), query)
        seen = {}
        for sq in subs:
            for d, _ in retr.search(sq, k=TOP_K_D):
                seen.setdefault(d, by_id[d])
        ctx = "\n\n".join(f"[{c['title']}] {c['text']}" for c in seen.values())
        seq, sc = generate("Use the context to answer. Answer in a few words, no explanation.\n\n"
                           f"Context:\n{ctx}\n\nQuestion: {query}", 32, scores=True)
        lp, ent = [], []
        for t, s in enumerate(sc):
            tid = seq[t]
            if tid in EOS:
                break
            logp = torch.log_softmax(s[0].float(), dim=-1)
            lp.append(logp[tid].item())
            ent.append(-(logp.exp() * logp).sum().item())
        n_tok = len(lp)
        if not lp:
            lp, ent = [0.0], [0.0]
        ans = tok.decode([t for t in seq if t not in EOS], skip_special_tokens=True).strip()
        return ans, subs, {"d_mean_lp": float(np.mean(lp)), "d_min_lp": float(np.min(lp)), "d_first_lp": lp[0],
                           "d_mean_ent": float(np.mean(ent)), "d_max_ent": float(np.max(ent)), "d_n_tok": n_tok}

    emb_path = os.path.join(DATA, "emb_query.npy")
    if not os.path.exists(emb_path):    # eval_decomp.py needs these in labels_relaxed.csv order
        lab = load_rows(os.path.join(DATA, "labels_relaxed.csv"))
        np.save(emb_path, embed_quiet([r["query"] for r in lab]))
        print(f"wrote {emb_path} for {len(lab)} queries")

    rows = load_rows(os.path.join(DATA, "run7b.csv"))
    order = np.random.default_rng(0).permutation(len(rows))[:N]      # fixed order: mix of HotpotQA and SQuAD
    out = load_rows(OUT)
    done = {r["query"] for r in out}
    todo = [rows[i] for i in order if rows[i]["query"] not in done]
    print(f"{N} queries wanted | {len(out)} already done, {len(todo)} to go")

    for n, r in enumerate(todo, 1):
        ans, subs, f = run_d(r["query"])
        out.append({"query": r["query"], "ans_D": ans, "n_sub": len(subs), "subs": json.dumps(subs), **f})
        out[-1] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out[-1].items()}
        if n % 10 == 0:
            save_rows(OUT, out)
            print(f"{n}/{len(todo)} | {len(subs)} sub | {r['query'][:50]} -> {ans[:30]}")
    save_rows(OUT, out)
    print(f"\ndone: {len(out)} queries in {OUT}, avg sub-questions {np.mean([int(x['n_sub']) for x in out]):.2f}")