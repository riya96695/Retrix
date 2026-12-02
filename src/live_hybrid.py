"""Hybrid retriever for the user's documents (live): BM25 (scratch) + dense bge-small, fused with RRF.
Same ranking recipe as retriever.HybridRetriever (used in the 7B experiments), but built on the uploaded chunks
and without the corpus embedding cache (so it never touches data/emb_corpus.npy).
Dense search uses a FAISS index (IndexFlatIP on L2-normalised vectors = exact cosine, same ranking as the old numpy
version). If faiss is not installed it falls back to numpy, so the system still works.  pip install faiss-cpu
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import embed as E
from bm25 import BM25
from retriever import MAXLEN, POOL, PREFIX, RRF_K

try:
    import faiss
except Exception:                      # faiss missing: numpy cosine instead
    faiss = None


class LiveHybridIndex:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(E.MODEL)
        self.model = AutoModel.from_pretrained(E.MODEL).to(E.DEVICE).eval()
        self.chunks, self.D, self.bm25 = [], None, None
        self.faiss_index = None
        print("dense search:", "FAISS (IndexFlatIP)" if faiss else "numpy cosine (faiss not installed)")

    @torch.no_grad()
    def _encode(self, texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=MAXLEN,
                           return_tensors="pt").to(E.DEVICE)
            h = self.model(**enc).last_hidden_state[:, 0]
            out.append((h / h.norm(dim=1, keepdim=True)).cpu().numpy())
        return np.concatenate(out)

    def set_chunks(self, chunks, n_old):
        """chunks = all chunks so far; only chunks[n_old:] are new and get embedded."""
        new = self._encode([c["title"] + ". " + c["text"] for c in chunks[n_old:]])
        self.D = new if self.D is None else np.concatenate([self.D, new])
        if faiss:
            if self.faiss_index is None:
                self.faiss_index = faiss.IndexFlatIP(self.D.shape[1])
            self.faiss_index.add(np.ascontiguousarray(new, dtype="float32"))
        self.chunks, self.bm25 = chunks, BM25(chunks)

    def bm25_scores(self, query, k=5):
        """Scores of BM25's own top-k (these are the bm25_* signals the router was trained on)."""
        return [float(s) for _, s in self.bm25.search(query, k=k)]

    def _dense_top(self, qv, k):
        """Indices of the k chunks closest to the query vector, best first."""
        if self.faiss_index is not None:
            _, idx = self.faiss_index.search(np.ascontiguousarray(qv[None], dtype="float32"),
                                             min(k, self.faiss_index.ntotal))
            return [int(i) for i in idx[0] if i >= 0]
        return list(np.argsort(-(self.D @ qv))[:k])

    def search(self, query, k=5):
        """Returns [(chunk, rrf_score)], best first."""
        by_id = {c["doc_id"]: c for c in self.chunks}
        ids = [c["doc_id"] for c in self.chunks]
        bm = [d for d, _ in self.bm25.search(query, k=POOL)]
        qv = self._encode([PREFIX + query])[0]
        dense = [ids[i] for i in self._dense_top(qv, POOL)]
        fused = {}
        for ranking in (bm, dense):
            for r, d in enumerate(ranking, 1):
                fused[d] = fused.get(d, 0.0) + 1.0 / (RRF_K + r)
        return [(by_id[d], s) for d, s in sorted(fused.items(), key=lambda x: -x[1])[:k]]