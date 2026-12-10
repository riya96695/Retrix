"""RAG with Part 1 (query classification) driving retrieval  [ROUTING_MODE = "gate", the default].
Flow of ask() in gate mode:
  1. Qwen answers the query without search; 5 confidence signals (token log-probs / entropy) -> Gate 1
  2. Gate 1: P(NO) >= GATE1_T (high confidence) -> that answer goes straight to the user, no search
  3. otherwise Gate 2 (query embedding) labels the query SIMPLE or COMPLEX
  4. Qwen answers again with retrieval: SIMPLE -> 1 search; COMPLEX -> the question is split into at most 3
     sub-questions (Step 1 decomposition, strategy D), one search each, one final answer
     (RETRIX_COMPLEX=iterative uses the iterative strategy C instead, up to GATE_MAX_ROUNDS searches)
  5. SIMPLE path: Step 2 signals -> answer_confidence -> Step 4 router (RETRIX_STEP4=0 turns it off) picks
     ANSWER_B / RETRY_C (the COMPLEX strategy) / REFUSE; an answer that says it is not in the documents -> "I don't know."
  No documents uploaded: nothing to retrieve, Qwen's own answer is returned (normal chatbot).
ROUTING_MODE = "rl" (env RETRIX_ROUTING=rl) is the old flow below: RL router on top of the Step 2 signals.

RAG on top of the RL router.
Documents -> chunks -> hybrid index (BM25 from scratch + bge-small, RRF). Per query:
  A: the LLM answers without search (draft answer + 5 confidence features)
  B: one hybrid search over the chunks (top 5), the LLM answers from them (17 Step 2 signals)
  RL router (models/rl_router.npz) looks at the 22 features and picks one action:
     ANSWER_B -> return B's answer
     RETRY_C  -> iterative search, the LLM writes follow-up searches (max 3), return that answer
     REFUSE   -> "I don't know"
If the RL router, the Step 2 model or the documents are missing, the old cascade-router flow is used instead.
answer_confidence (Step 2 score, 0..1) is returned for ANSWER_B and REFUSE; None otherwise.
Rule-based check: if the LLM answers "not mentioned" (or similar) after a search, the result becomes REFUSE.
Part 3: "confident" = answer_confidence >= CONF_T (conformal risk control, alpha 0.20); None if no score.

Needs a GPU for the LLM (run on Kaggle/Colab).
Usage:  python src/rag.py --doc notes.txt --doc more.txt "your question"
"""
import argparse
import json
import os
import re

import numpy as np

from bm25 import BM25
from route import Retrix

TOP_K_B, TOP_K_C, MAX_ROUNDS = 5, 3, 3   # same values as gen_answers_B.py / gen_answers_C.py
GATE1_T = 0.9         # gate mode: P(NO) >= this -> answer without search (strict: Gate 1 over-predicts NO)
GATE_MAX_ROUNDS = 3   # gate mode, COMPLEX_STRATEGY "iterative": max searches (the value evaluated for strategy C)
COMPLEX_STRATEGY = os.environ.get("RETRIX_COMPLEX", "decomp")   # "decomp" (strategy D) or "iterative" (strategy C)
USE_STEP4 = os.environ.get("RETRIX_STEP4", "1") == "1"   # gate mode, SIMPLE path: let the RL router decide answer / retry / refuse
MAX_SUB, TOP_K_D = 3, 3   # strategy D: max sub-questions, chunks per sub-question (as in gen_decomp.py)
DECOMP_PROMPT = ("Break the question into the smallest independent sub-questions needed to answer it (at most 3). "
                 "If it is already one simple question, return it unchanged. "
                 "Reply with one sub-question per line, no numbering, no explanation.\n\nQuestion: {q}")
ROUTING_MODE = os.environ.get("RETRIX_ROUTING", "gate")   # "gate" or "rl"
CONF_T = 0.5608   # Part 3 threshold on answer_confidence: conformal risk control, alpha 0.20, calibrated on 1200 queries


def chunk_words(text, size=120, overlap=30):
    """Split text into overlapping word windows."""
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), size - overlap)]


class DocStore:
    """User documents as chunks. Hybrid search (BM25 + bge-small, RRF) like the 7B experiments;
    falls back to BM25 only if the dense part cannot be loaded."""

    def __init__(self, size=120, overlap=30, hybrid=True):
        self.size, self.overlap = size, overlap
        self.chunks, self.index, self.dense = [], None, None
        if hybrid:
            try:
                from live_hybrid import LiveHybridIndex
                self.dense = LiveHybridIndex()
            except Exception as e:
                print(f"hybrid retrieval disabled, using BM25 only: {e}")

    def add_text(self, name, text):
        old = len(self.chunks)
        new = chunk_words(text, self.size, self.overlap)
        for i, c in enumerate(new):
            self.chunks.append({"doc_id": f"{name}#{old + i}", "title": name, "text": c})
        if self.dense and self.chunks:
            self.dense.set_chunks(self.chunks, old)
        else:
            self.index = BM25(self.chunks) if self.chunks else None
        return len(new)

    def add_file(self, path):
        with open(path, encoding="utf-8", errors="ignore") as f:
            return self.add_text(os.path.basename(path), f.read())

    def search(self, query, k=5):
        """Returns [(chunk, score)], best first."""
        if not self.chunks:
            return []
        if self.dense:
            return self.dense.search(query, k)
        by_id = {c["doc_id"]: c for c in self.chunks}
        return [(by_id[d], s) for d, s in self.index.search(query, k=k)]

    def bm25_scores(self, query, k=5):
        """BM25's own top-k scores (the bm25_* signals are computed from these)."""
        if not self.chunks:
            return []
        if self.dense:
            return self.dense.bm25_scores(query, k)
        return [float(s) for _, s in self.index.search(query, k=k)]


_NOT_FOUND = re.compile(
    r"^\W*(not mentioned|not (found|available|specified|provided)|"
    r"i (do not|don't) know|no information|cannot be determined|unknown)\b"
    r"|unrelated to the (given |provided )?(context|documents?|text|passage)"
    r"|(context|documents?|text|passage) (does not|doesn't|did not|do not) (contain|mention|provide|include|specify|say)"
    r"|\bnot (mentioned|stated|specified|provided|found|available) in the (given |provided )?(context|documents?|text|passage)"
    r"|\bnot\b[^.]{0,60}\b(according to|based on) the (given |provided )?(context|documents?|text|passage)"
    r"|\bno (relevant )?information (is )?(available |provided |given )?(in|about|on)\b",
    re.I,
)


def looks_unanswerable(ans):
    """Rule-based detector: the LLM itself says the answer is not in the documents."""
    return bool(_NOT_FOUND.search(ans or ""))


def _context(chunks):
    return "\n\n".join(f"[{c['title']}] {c['text']}" for c in chunks)


def _retrieved(hits):
    return [{"chunk_id": c["doc_id"], "doc": c["title"], "chunk": c["text"],
             "score": round(float(s), 3)} for c, s in hits]


def parse_subs(reply, query):
    subs = []
    for line in (reply or "").splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if line and line.lower() not in (x.lower() for x in subs):
            subs.append(line)
    return subs[:MAX_SUB] or [query]


def _gen_long(llm, prompt, n=80):
    """llm.generate with more new tokens (the decomposition reply is longer than an answer)."""
    try:
        return llm.generate(prompt, max_new=n)
    except TypeError:               # an LLM object whose generate() has no max_new (e.g. the backend mock)
        return llm.generate(prompt)


class RagSystem:
    def __init__(self, retrix, store=None):
        self.retrix, self.store = retrix, store or DocStore()
        llm = getattr(retrix, "llm", None)
        # LiveConfidence needs the tokenizer, model, generation settings, and
        # EOS IDs exposed by QwenLLM. Lightweight adapters such as backend.MockLLM
        # implement answer_with_confidence()/generate() but do not provide those
        # token-level objects, so leave Step 2 confidence disabled for them and
        # let the normal retrieval path use llm.generate() instead.
        supports_token_confidence = all(
            hasattr(llm, name)
            for name in ("tok", "model", "device", "gen_kwargs", "eos_ids")
        )
        try:                                     # Step 2 score; the system still works without it
            if not supports_token_confidence:
                raise RuntimeError("LLM adapter does not expose token-level generation state")
            from live_signals import LiveConfidence
            self.conf = LiveConfidence(llm)
        except Exception as e:
            self.conf = None
            print(f"answer_confidence disabled: {e}")
        try:                                     # final Step 4: RL router
            from rl_router import RLRouter
            self.rl = RLRouter()
        except Exception as e:
            self.rl = None
            print(f"RL router disabled, using the cascade router: {e}")

    def _multi_step(self, query, max_rounds=MAX_ROUNDS):
        """Strategy C. Returns (final answer, {doc_id: (chunk, score)}, number of search rounds)."""
        llm = self.retrix.llm
        seen, search_q, final, rnd = {}, query, "", 0
        for rnd in range(1, max_rounds + 1):
            for c, s in self.store.search(search_q, TOP_K_C):
                seen.setdefault(c["doc_id"], (c, s))
            last = rnd == max_rounds
            if last:
                instr = "Answer the question in a few words, no explanation."
            else:
                instr = ("If the context is enough, reply exactly 'ANSWER: <short answer>'. "
                         "Otherwise reply exactly 'SEARCH: <short new search query for the missing fact>'.")
            reply = llm.generate(
                f"{instr}\n\nContext:\n{_context([c for c, _ in seen.values()])}\n\nQuestion: {query}")
            if not last and reply.upper().startswith("SEARCH:"):
                search_q = reply[7:].strip() or query
                continue
            final = reply.split(":", 1)[1].strip() if reply.upper().startswith("ANSWER:") else reply
            break
        return final, seen, rnd

    def _decompose_answer(self, query):
        """Strategy D (Step 1 decomposition). Returns (final answer, {doc_id: (chunk, score)}, sub-questions)."""
        llm = self.retrix.llm
        subs = parse_subs(_gen_long(llm, DECOMP_PROMPT.format(q=query)), query)
        seen = {}
        for sq in subs:
            for c, sc in self.store.search(sq, TOP_K_D):
                seen.setdefault(c["doc_id"], (c, sc))
        final = llm.generate("Use the context to answer. Answer in a few words, no explanation.\n\n"
                             f"Context:\n{_context([c for c, _ in seen.values()])}\n\nQuestion: {query}")
        return final, seen, subs

    def ask(self, query):
        out = None
        if ROUTING_MODE == "gate":
            out = self._ask_gate(query)
        elif self.rl and self.conf and self.store.chunks:
            out = self._ask_rl(query)
        if out is None:
            out = self._ask_cascade(query)
        # rule-based unanswerable detector: the LLM said "not mentioned" -> refuse
        if out["n_searches"] > 0 and looks_unanswerable(out["final_answer"]):
            out["route"], out["action"] = "REFUSE", "REFUSE"
            out["final_answer"] = "I don't know."
            out["note"] = "the LLM said the answer is not in the documents"
        conf = out.get("answer_confidence")
        out["confident"] = None if conf is None else bool(conf >= CONF_T)
        if out["route"] == "REFUSE":
            out["confident"] = False
        return out

    def _gate_probs(self, feats, query):
        """(P(NO) from Gate 1, label + P(simple) from Gate 2); (None, None, None) if the cascade router is not loaded."""
        rt = self.retrix
        c = getattr(rt, "cascade", None)
        if c is None:
            return None, None, None
        from cascade import _forward
        x1 = (np.array([[float(feats[n]) for n in c.names]]) - c.g1["mu"]) / c.g1["sd"]
        p_no = float(_forward(c.g1, x1)[0])
        q_emb = rt._E.embed(rt._etok, rt._emodel, [query])[0]
        x2 = (np.asarray(q_emb, dtype=float)[None, :] - c.g2["mu"]) / c.g2["sd"]
        p_simple = float(_forward(c.g2, x2)[0])
        return p_no, ("SIMPLE" if p_simple >= 0.5 else "COMPLEX"), p_simple

    def _complex_path(self, query):
        """COMPLEX strategy: (answer, {id: (chunk, score)}, number of searches, action, note)."""
        if COMPLEX_STRATEGY == "decomp":
            final, seen, subs = self._decompose_answer(query)
            return final, seen, len(subs), "DECOMPOSE", "sub-questions: " + " | ".join(subs)
        final, seen, rounds = self._multi_step(query, GATE_MAX_ROUNDS)
        return final, seen, rounds, "MULTI_SEARCH", ""

    def _ask_gate(self, query):
        llm = self.retrix.llm
        draft, cf = llm.answer_with_confidence(query)                     # 1. Qwen answer without search + 5 signals
        p_no, label, p_simple = self._gate_probs(cf, query)
        probs = None if p_no is None else {"NO_RETRIEVAL": round(p_no, 4),
                                           "SINGLE_STEP": round((1 - p_no) * p_simple, 4),
                                           "MULTI_STEP": round((1 - p_no) * (1 - p_simple), 4)}
        base = {"routing": "gate", "probs": probs, "hypothetical_answer": draft,
                "confidence": {k: round(v, 5) if isinstance(v, float) else v for k, v in cf.items()}}

        if p_no is not None and p_no >= GATE1_T:                          # 2. Gate 1: confident -> answer directly
            return {**base, "route": "NO_RETRIEVAL", "action": "ANSWER_LLM", "query_gate": "NO_RETRIEVAL",
                    "final_answer": draft, "n_searches": 0, "answer_confidence": None, "retrieved": [],
                    "note": "Gate 1: the LLM is confident, answered without search"}
        if not self.store.chunks:                                         # nothing to retrieve from
            return {**base, "route": "NO_RETRIEVAL", "action": "ANSWER_LLM", "query_gate": label,
                    "final_answer": draft, "n_searches": 0, "answer_confidence": None, "retrieved": [],
                    "note": "no documents loaded: the LLM answers from its own knowledge"}

        note = "" if label else "Part 1 model not loaded: treated as SIMPLE"
        extra = {}
        if label == "COMPLEX":                                            # Gate 2: COMPLEX -> decompose / iterate
            final, seen, searches, action, n2 = self._complex_path(query)
            hits, route, answer_conf, note = list(seen.values()), "MULTI_STEP", None, n2
        else:                                                             # SIMPLE -> 1 search, Step 2 signals, Step 4
            hits, searches = self.store.search(query, TOP_K_B), 1
            route, action, sig = "SINGLE_STEP", "SINGLE_SEARCH", None
            if self.conf:
                final, sig, answer_conf = self.conf.answer_with_features(query, hits, self.store.bm25_scores(query, TOP_K_B))
            else:
                final, answer_conf = llm.generate(
                    "Use the context to answer. Answer in a few words, no explanation.\n\n"
                    f"Context:\n{_context([c for c, _ in hits])}\n\nQuestion: {query}"), None
            if USE_STEP4 and self.rl and sig is not None:                 # Step 4: answer / retry / refuse
                dec = self.rl.predict({**sig, **cf})
                action, extra = dec["action"], {"step4_probs": dec["probs"]}
                if action == "RETRY_C":
                    final, seen, n, _, n2 = self._complex_path(query)
                    hits, route, searches, answer_conf, note = list(seen.values()), "MULTI_STEP", 1 + n, None, n2
                elif action == "REFUSE":
                    route, final, note = "REFUSE", "I don't know.", "Step 4: the router refused, the answer looked unreliable"
        return {**base, **extra, "route": route, "action": action, "query_gate": label or "SIMPLE", "final_answer": final,
                "n_searches": searches, "note": note, "answer_confidence": answer_conf, "retrieved": _retrieved(hits)}

    def _ask_rl(self, query):
        llm = self.retrix.llm
        draft, cf = llm.answer_with_confidence(query)                     # A: no search
        hits = self.store.search(query, TOP_K_B)                          # B: one search
        ans_b, sig, score = self.conf.answer_with_features(query, hits, self.store.bm25_scores(query, TOP_K_B))
        if sig is None:                                                   # fewer than 2 chunks: no signals
            return None
        dec = self.rl.predict({**sig, **cf})
        action, searches, note = dec["action"], 1, ""
        if action == "ANSWER_B":
            route, final, answer_conf = "SINGLE_STEP", ans_b, score
        elif action == "RETRY_C":
            final, seen, rounds = self._multi_step(query)
            route, searches, hits, answer_conf = "MULTI_STEP", 1 + rounds, list(seen.values()), None
        else:
            route, final, answer_conf = "REFUSE", "I don't know.", score
            note = "the router refused: the answer looked unreliable"
        return {"route": route, "action": action, "probs": dec["probs"],
                "hypothetical_answer": draft,
                "confidence": {k: round(v, 5) if isinstance(v, float) else v for k, v in cf.items()},
                "final_answer": final, "n_searches": searches, "note": note,
                "answer_confidence": answer_conf, "retrieved": _retrieved(hits)}

    def _ask_cascade(self, query):
        """Old flow: cascade router (Gate 1 / Gate 2) decides NO_RETRIEVAL / SINGLE_STEP / MULTI_STEP."""
        r = self.retrix.route(query)            # route, probs, hypothetical_answer, confidence
        llm = self.retrix.llm
        hits, searches, note, answer_conf = [], 0, "", None

        if r["route"] == "NO_RETRIEVAL":
            final = r["hypothetical_answer"]
        elif not self.store.chunks:
            final = r["hypothetical_answer"]
            note = "no documents loaded: returning the LLM's own answer"
        elif r["route"] == "SINGLE_STEP":
            hits, searches = self.store.search(query, TOP_K_B), 1
            if self.conf:
                final, answer_conf = self.conf.answer_with_score(query, hits, self.store.bm25_scores(query, TOP_K_B))
            else:
                final = llm.generate(
                    "Use the context to answer. Answer in a few words, no explanation.\n\n"
                    f"Context:\n{_context([c for c, _ in hits])}\n\nQuestion: {query}")
        else:                                    # MULTI_STEP
            final, seen, searches = self._multi_step(query)
            hits = list(seen.values())

        return {**r, "final_answer": final, "n_searches": searches, "note": note,
                "answer_confidence": answer_conf, "retrieved": _retrieved(hits)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", action="append", default=[], help="path to a .txt file (repeatable)")
    ap.add_argument("query", nargs="+")
    args = ap.parse_args()

    system = RagSystem(Retrix())
    for path in args.doc:
        print(f"{path}: {system.store.add_file(path)} chunks")
    print(json.dumps(system.ask(" ".join(args.query)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
