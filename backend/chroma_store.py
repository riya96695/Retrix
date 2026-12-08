"""Per-user Chroma store implementing the document-store interface used by RagSystem."""

from uuid import uuid4

import numpy as np

from bm25 import BM25
from rag import chunk_words

# These lightweight retrieval constants mirror src/retriever.py without importing
# its PyTorch-backed training retriever into the backend's module initialization.
PREFIX = "Represent this sentence for searching relevant passages: "
POOL = 100
RRF_K = 60


class BGEEmbedder:
    """Use the project's BGE-small embed function for explicit Chroma vectors."""

    def __init__(self, retrix=None):
        self.encoder_module = None
        self.tokenizer = None
        self.model = None

        if retrix is not None and all(
            hasattr(retrix, name) for name in ("_E", "_etok", "_emodel")
        ):
            self.encoder_module = retrix._E
            self.tokenizer = retrix._etok
            self.model = retrix._emodel
        else:
            import embed as encoder_module
            from transformers import AutoModel, AutoTokenizer

            self.encoder_module = encoder_module
            self.tokenizer = AutoTokenizer.from_pretrained(encoder_module.MODEL)
            self.model = (
                AutoModel.from_pretrained(encoder_module.MODEL)
                .to(encoder_module.DEVICE)
                .eval()
            )

    def encode(self, texts):
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self.encoder_module.embed(self.tokenizer, self.model, texts)
        return np.asarray(vectors, dtype=np.float32)


class ChromaStore:
    """User-scoped vector search plus an in-memory BM25 signal index."""

    def __init__(
        self,
        user_id,
        collection,
        embedder,
        size=120,
        overlap=30,
        ready_document_ids=None,
    ):
        self.user_id = str(user_id)
        self.collection = collection
        self.embedder = embedder
        self.size = size
        self.overlap = overlap
        self.ready_document_ids = (
            None
            if ready_document_ids is None
            else {str(document_id) for document_id in ready_document_ids}
        )
        self.chunks = self._load_chunks()
        self.index = BM25(self.chunks) if self.chunks else None

    def refresh_ready_documents(self, document_ids):
        self.ready_document_ids = {str(document_id) for document_id in document_ids}
        self.chunks = self._load_chunks()
        self._rebuild_bm25()

    def _load_chunks(self):
        stored = self.collection.get(
            where={"user_id": self.user_id},
            include=["documents", "metadatas"],
        )
        chunks = []
        ids = stored.get("ids", [])
        texts = stored.get("documents", [])
        metadatas = stored.get("metadatas", [])
        for chunk_id, text, metadata in zip(ids, texts, metadatas):
            metadata = metadata or {}
            document_id = metadata.get("doc_id")
            if (
                self.ready_document_ids is not None
                and str(document_id) not in self.ready_document_ids
            ):
                continue
            chunk = {
                "doc_id": metadata.get("chunk_id", chunk_id),
                "document_id": document_id,
                "title": metadata.get("filename", ""),
                "text": text or "",
            }
            if metadata.get("page") is not None:
                chunk["page"] = int(metadata["page"])
            chunks.append(chunk)
        return chunks

    def _rebuild_bm25(self):
        self.index = BM25(self.chunks) if self.chunks else None

    def add_text(self, name, text, document_id=None, page_texts=None, ready=True):
        """Chunk and persist text, optionally preserving page numbers from a PDF."""
        if document_id is None:
            document_id = str(uuid4())

        page_texts = page_texts if page_texts is not None else [(None, text)]
        new_chunks = []
        chunk_index = 0
        for page, page_text in page_texts:
            for chunk_text in chunk_words(page_text, self.size, self.overlap):
                chunk_id = f"{document_id}#{chunk_index}"
                chunk = {
                    "doc_id": chunk_id,
                    "document_id": str(document_id),
                    "title": name,
                    "text": chunk_text,
                }
                if page is not None:
                    chunk["page"] = int(page)
                new_chunks.append(chunk)
                chunk_index += 1

        if not new_chunks:
            return 0

        vectors = np.asarray(
            self.embedder.encode(
                [f"{chunk['title']}. {chunk['text']}" for chunk in new_chunks]
            ),
            dtype=np.float32,
        )
        metadatas = []
        for index, chunk in enumerate(new_chunks):
            metadata = {
                "user_id": self.user_id,
                "doc_id": str(document_id),
                "chunk_id": chunk["doc_id"],
                "filename": name,
                "chunk_index": index,
            }
            if chunk.get("page") is not None:
                metadata["page"] = chunk["page"]
            metadatas.append(metadata)

        self.collection.add(
            ids=[chunk["doc_id"] for chunk in new_chunks],
            embeddings=vectors.tolist(),
            documents=[chunk["text"] for chunk in new_chunks],
            metadatas=metadatas,
        )
        if ready:
            if self.ready_document_ids is not None:
                self.ready_document_ids.add(str(document_id))
            self.chunks.extend(new_chunks)
            self._rebuild_bm25()
        return len(new_chunks)

    def _query_filter(self):
        if self.ready_document_ids is None:
            return {"user_id": self.user_id}
        if not self.ready_document_ids:
            return None
        return {
            "$and": [
                {"user_id": self.user_id},
                {"doc_id": {"$in": sorted(self.ready_document_ids)}},
            ]
        }

    def search(self, query, k=5):
        """Return BM25+dense RRF results, best first, for ready user documents."""
        if not self.chunks or k <= 0:
            return []

        where = self._query_filter()
        if where is None:
            return []

        query_vector = np.asarray(
            self.embedder.encode([PREFIX + query]),
            dtype=np.float32,
        )[0].tolist()
        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(POOL, len(self.chunks)),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        dense_ids = result.get("ids", [[]])[0]
        by_id = {chunk["doc_id"]: chunk for chunk in self.chunks}
        bm25_ids = [
            chunk_id for chunk_id, _ in self.index.search(query, k=POOL)
        ] if self.index else []
        fused = {}
        for ranking in (bm25_ids, dense_ids):
            for rank, chunk_id in enumerate(ranking, start=1):
                if chunk_id in by_id:
                    fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        ranked = sorted(fused.items(), key=lambda item: -item[1])[:k]
        return [(by_id[chunk_id], score) for chunk_id, score in ranked]

    def bm25_scores(self, query, k=5):
        if not self.index:
            return []
        return [float(score) for _, score in self.index.search(query, k=k)]

    def delete_document(self, document_id):
        """Delete only the selected user's chunks for one owned document."""
        try:
            self.collection.delete(
                where={
                    "$and": [
                        {"user_id": self.user_id},
                        {"doc_id": str(document_id)},
                    ]
                }
            )
        finally:
            self.revoke_document(document_id)

    def revoke_document(self, document_id):
        if self.ready_document_ids is not None:
            self.ready_document_ids.discard(str(document_id))
        self.chunks = [
            chunk for chunk in self.chunks
            if chunk.get("document_id") != str(document_id)
        ]
        self._rebuild_bm25()


def create_chroma_collection(persist_directory):
    """Create the persistent collection without using Chroma's implicit embedder."""
    import chromadb

    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_or_create_collection(
        name="retriX_chunks",
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection
