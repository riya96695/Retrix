"""RAG on top of the RL router.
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

from bm25 import BM25
from route import Retrix

TOP_K_B, TOP_K_C, MAX_ROUNDS = 5, 3, 3   # same values as gen_answers_B.py / gen_answers_C.py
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
    r"i (do not|don't) know|no information|cannot be determined|unknown)\b",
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


class RagSystem:
    def __init__(self, retrix, store=None):
        self.retrix, self.store = retrix, store or DocStore()
        try:                                     # Step 2 score; the system still works without it
            from live_signals import LiveConfidence
            self.conf = LiveConfidence(retrix.llm)
        except Exception as e:
            self.conf = None
            print(f"answer_confidence disabled: {e}")
        try:                                     # final Step 4: RL router
            from rl_router import RLRouter
            self.rl = RLRouter()
        except Exception as e:
            self.rl = None
            print(f"RL router disabled, using the cascade router: {e}")

    def _multi_step(self, query):
        """Strategy C. Returns (final answer, {doc_id: (chunk, score)}, number of search rounds)."""
        llm = self.retrix.llm
        seen, search_q, final, rnd = {}, query, "", 0
        for rnd in range(1, MAX_ROUNDS + 1):
            for c, s in self.store.search(search_q, TOP_K_C):
                seen.setdefault(c["doc_id"], (c, s))
            last = rnd == MAX_ROUNDS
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

    def ask(self, query):
        out = None
        if self.rl and self.conf and self.store.chunks:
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