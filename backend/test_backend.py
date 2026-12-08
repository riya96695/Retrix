"""Offline API contract tests using local Supabase and Chroma fakes."""

import copy
import io
import os
import sys
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
for path in (BACKEND_DIR, ROOT_DIR, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from fastapi.testclient import TestClient

import main


USER_A = "11111111-1111-4111-8111-111111111111"
USER_B = "22222222-2222-4222-8222-222222222222"
TEST_SECRET = "local-test-signing-key-only-for-offline-tests"
TEST_URL = "https://unit-test.supabase.co"


def _where_matches(metadata, where):
    if not where:
        return True
    if "$and" in where:
        return all(_where_matches(metadata, condition) for condition in where["$and"])
    return all(
        metadata.get(key) in value["$in"]
        if isinstance(value, dict) and "$in" in value
        else metadata.get(key) == value
        for key, value in where.items()
    )


class FakeCollection:
    def __init__(self):
        self.records = {}
        self.fail_add_after_write = False

    def get(self, where=None, include=None):
        selected = [
            (key, value)
            for key, value in self.records.items()
            if _where_matches(value["metadata"], where)
        ]
        return {
            "ids": [key for key, _ in selected],
            "documents": [value["text"] for _, value in selected],
            "metadatas": [copy.deepcopy(value["metadata"]) for _, value in selected],
        }

    def add(self, ids, embeddings, documents, metadatas):
        for key, vector, text, metadata in zip(ids, embeddings, documents, metadatas):
            self.records[key] = {
                "embedding": vector,
                "text": text,
                "metadata": copy.deepcopy(metadata),
            }
        if self.fail_add_after_write:
            raise RuntimeError("Simulated partial Chroma write.")

    def query(self, query_embeddings, n_results, where, include):
        selected = [
            (key, value)
            for key, value in self.records.items()
            if _where_matches(value["metadata"], where)
        ][:n_results]
        return {
            "ids": [[key for key, _ in selected]],
            "documents": [[value["text"] for _, value in selected]],
            "metadatas": [[copy.deepcopy(value["metadata"]) for _, value in selected]],
            "distances": [[0.1 for _ in selected]],
        }

    def delete(self, where=None, ids=None):
        selected_ids = ids or [
            key
            for key, value in self.records.items()
            if _where_matches(value["metadata"], where)
        ]
        for key in selected_ids:
            self.records.pop(key, None)


class FakeEmbedder:
    def encode(self, texts):
        return [[0.1, 0.2] for _ in texts]


class FakeStorageBucket:
    def __init__(self, storage):
        self.storage = storage

    def upload(self, path, content, file_options=None):
        self.storage.objects[path] = bytes(content)

    def remove(self, paths):
        for path in paths:
            self.storage.objects.pop(path, None)
        return []


class FakeStorage:
    def __init__(self):
        self.objects = {}

    def from_(self, bucket_name):
        if bucket_name != "documents":
            raise AssertionError("Unexpected Storage bucket.")
        return FakeStorageBucket(self)


class FakeQuery:
    def __init__(self, database, table):
        self.database = database
        self.table_name = table
        self.operation = "select"
        self.values = None
        self.columns = "*"
        self.filters = {}
        self.max_rows = None
        self.sort_column = None

    def select(self, columns="*"):
        self.columns = columns
        return self

    def insert(self, values):
        self.operation = "insert"
        self.values = values
        return self

    def update(self, values):
        self.operation = "update"
        self.values = values
        return self

    def delete(self):
        self.operation = "delete"
        return self

    def eq(self, column, value):
        self.filters[column] = value
        return self

    def order(self, column, desc=False):
        self.sort_column = column
        return self

    def limit(self, number):
        self.max_rows = number
        return self

    def execute(self):
        table = self.database.tables.setdefault(self.table_name, [])
        if self.operation == "insert":
            records = self.values if isinstance(self.values, list) else [self.values]
            inserted = []
            for record in records:
                row = copy.deepcopy(record)
                row.setdefault("created_at", "2026-01-01T00:00:00Z")
                row.setdefault("id", str(uuid4()))
                table.append(row)
                inserted.append(row)
            return FakeResponse(self._project(inserted))

        selected = [
            row for row in table
            if all(row.get(column) == value for column, value in self.filters.items())
        ]
        if self.max_rows is not None:
            selected = selected[:self.max_rows]
        if self.operation == "update":
            for row in selected:
                row.update(copy.deepcopy(self.values))
            return FakeResponse(self._project(selected))
        if self.operation == "delete":
            self.database.tables[self.table_name] = [
                row for row in table if row not in selected
            ]
            return FakeResponse(selected)
        return FakeResponse(self._project(selected))

    def _project(self, records):
        if self.columns == "*":
            return copy.deepcopy(records)
        columns = [column.strip() for column in self.columns.split(",")]
        return [
            {key: copy.deepcopy(row.get(key)) for key in columns}
            for row in records
        ]


class FakeResponse:
    def __init__(self, data):
        self.data = data


class FakeSupabase:
    def __init__(self):
        self.tables = {"documents": [], "messages": []}
        self.storage = FakeStorage()

    def table(self, name):
        return FakeQuery(self, name)


class FakeRetrix:
    def route(self, query):
        return {"route": "SINGLE_STEP", "probs": {"SINGLE_STEP": 1.0}}


class FakeRag:
    def __init__(self):
        self.retrix = FakeRetrix()
        self.store = None
        self.next_result = None

    def ask(self, query):
        if self.next_result is not None:
            result = self.next_result
            self.next_result = None
            return copy.deepcopy(result)

        if self.store.chunks:
            chunk = self.store.chunks[0]
            return {
                "route": "SINGLE_STEP",
                "action": "SINGLE_SEARCH",
                "probs": {"SINGLE_STEP": 1.0},
                "final_answer": f"Answer based on {chunk['title']}",
                "n_searches": 1,
                "answer_confidence": None,
                "confident": None,
                "retrieved": [{
                    "chunk_id": chunk["doc_id"],
                    "doc": chunk["title"],
                    "chunk": chunk["text"],
                    "score": 0.9,
                }],
            }

        return {
            "route": "NO_RETRIEVAL",
            "action": "ANSWER_LLM",
            "probs": {"NO_RETRIEVAL": 1.0},
            "final_answer": "Direct answer",
            "n_searches": 0,
            "answer_confidence": None,
            "confident": None,
            "retrieved": [],
        }


def make_runtime():
    rag = FakeRag()
    retrix = rag.retrix
    return main.BackendRuntime(
        rag=rag,
        retrix=retrix,
        supabase=FakeSupabase(),
        collection=FakeCollection(),
        embedder=FakeEmbedder(),
        is_mock=True,
    )


class TestRetrixBackend(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ,
            {
                "SUPABASE_URL": TEST_URL,
                "SUPABASE_JWT_SECRET": TEST_SECRET,
                "SUPABASE_JWT_AUDIENCE": "authenticated",
                "MOCK_LLM": "1",
            },
        )
        self.environment.start()
        self.runtime = make_runtime()
        self.runtime_factory = patch("main.create_runtime", return_value=self.runtime)
        self.runtime_factory.start()
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.token_a = self._token(USER_A)
        self.token_b = self._token(USER_B)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.runtime_factory.stop()
        self.environment.stop()

    @staticmethod
    def _token(user_id, **overrides):
        import jwt

        claims = {
            "sub": user_id,
            "iss": f"{TEST_URL}/auth/v1",
            "aud": "authenticated",
            "exp": int(time.time()) + 600,
        }
        claims.update(overrides)
        return jwt.encode(claims, TEST_SECRET, algorithm="HS256")

    @staticmethod
    def _auth(token):
        return {"Authorization": f"Bearer {token}"}

    def _upload(self, token, filename, content):
        return self.client.post(
            "/upload",
            headers=self._auth(token),
            files={"file": (filename, io.BytesIO(content), "application/octet-stream")},
        )

    def test_public_health_and_protected_endpoint_authentication(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/documents").status_code, 401)
        self.assertEqual(
            self.client.get("/documents", headers=self._auth("not-a-jwt")).status_code,
            401,
        )
        import jwt

        valid_claims = {
            "sub": USER_A,
            "iss": f"{TEST_URL}/auth/v1",
            "aud": "authenticated",
            "exp": int(time.time()) + 600,
        }
        invalid_tokens = [
            jwt.encode(
                valid_claims,
                "different-local-test-key-only-for-negative-case",
                algorithm="HS256",
            ),
            self._token(USER_A, exp=int(time.time()) - 1),
            self._token(USER_A, iss="https://wrong-issuer.example"),
            self._token(USER_A, aud="wrong-audience"),
        ]
        for token in invalid_tokens:
            response = self.client.get("/documents", headers=self._auth(token))
            self.assertEqual(response.status_code, 401)

    def test_upload_formats_and_document_isolation(self):
        response = self._upload(
            self.token_a,
            "notes.txt",
            b"Retrix retrieves document text using per-user semantic search.",
        )
        self.assertEqual(response.status_code, 200, response.text)
        document = response.json()["document"]
        self.assertEqual(document["file_type"], "txt")
        self.assertGreater(document["n_chunks"], 0)
        self.assertIn("storage_path", document)
        self.assertEqual(document["status"], "ready")

        markdown = self.client.post(
            "/upload",
            headers=self._auth(self.token_a),
            files={"file": ("notes.md", io.BytesIO(b"# Retrix\nMarkdown works."), "text/markdown")},
        )
        self.assertEqual(markdown.status_code, 200, markdown.text)

        listed_a = self.client.get("/documents", headers=self._auth(self.token_a))
        listed_b = self.client.get("/documents", headers=self._auth(self.token_b))
        self.assertEqual(len(listed_a.json()["documents"]), 2)
        self.assertEqual(listed_b.json()["documents"], [])
        for field in ("id", "filename", "file_type", "size_bytes", "n_chunks",
                      "status", "created_at", "storage_path"):
            self.assertIn(field, listed_a.json()["documents"][0])
        self.assertEqual(listed_a.json()["documents"][0]["status"], "ready")
        self.assertTrue(all(
            item["metadata"]["user_id"] == USER_A
            for item in self.runtime.collection.records.values()
        ))

    def test_chroma_store_uses_chunk_metadata_bm25_and_user_filter(self):
        collection = FakeCollection()
        document_id = str(uuid4())
        store = main.ChromaStore(
            USER_A,
            collection,
            FakeEmbedder(),
        )
        count = store.add_text(
            "guide.pdf",
            "Text on page two. Text on page three.",
            document_id=document_id,
            page_texts=[(2, "retrieval on page two"), (3, "other details")],
        )
        self.assertEqual(count, 2)
        self.assertEqual(store.chunks[0]["doc_id"], f"{document_id}#0")
        self.assertEqual(store.chunks[0]["page"], 2)
        metadata = collection.records[f"{document_id}#0"]["metadata"]
        self.assertEqual(metadata["user_id"], USER_A)
        self.assertEqual(metadata["doc_id"], document_id)
        self.assertEqual(metadata["chunk_index"], 0)
        self.assertEqual(metadata["page"], 2)
        self.assertTrue(store.bm25_scores("retrieval", k=2))
        hits = store.search("retrieval", k=2)
        self.assertEqual(hits[0][0]["document_id"], document_id)
        self.assertEqual(hits[0][0]["page"], 2)
        self.assertEqual(store.add_text("plain.txt", "Plain interface call."), 1)
        generated_chunk = store.chunks[-1]
        self.assertTrue(
            generated_chunk["doc_id"].startswith(generated_chunk["document_id"] + "#")
        )

        other_user_store = main.ChromaStore(USER_B, collection, FakeEmbedder())
        self.assertEqual(other_user_store.chunks, [])
        self.assertEqual(other_user_store.search("retrieval"), [])

    def test_only_ready_documents_are_searchable(self):
        uploaded = self._upload(self.token_a, "ready.txt", b"Ready text is searchable.")
        document_id = uploaded.json()["document"]["id"]
        store = self.runtime.store_for(USER_A)
        self.assertTrue(store.search("searchable"))

        row = self.runtime.supabase.tables["documents"][0]
        self.assertEqual(row["id"], document_id)
        row["status"] = "failed"
        refreshed_store = self.runtime.store_for(USER_A)
        self.assertEqual(refreshed_store.chunks, [])
        self.assertEqual(refreshed_store.search("searchable"), [])
        response = self.client.post(
            "/ask",
            headers=self._auth(self.token_a),
            json={"query": "What is searchable?"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["retrieved"], [])

    def test_chroma_store_with_local_chroma_collection(self):
        import chromadb

        client = chromadb.EphemeralClient()
        collection = client.create_collection(
            name=f"test_{uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )
        document_id = str(uuid4())
        store = main.ChromaStore(USER_A, collection, FakeEmbedder())
        self.assertEqual(
            store.add_text(
                "chroma.txt",
                "BGE vectors are provided explicitly to Chroma.",
                document_id=document_id,
            ),
            1,
        )
        hits = store.search("vectors", k=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0]["document_id"], document_id)
        self.assertEqual(len(store.bm25_scores("vectors", k=1)), 1)
        store.delete_document(document_id)
        self.assertEqual(store.chunks, [])
        other_user_store = main.ChromaStore(USER_B, collection, FakeEmbedder())
        self.assertEqual(other_user_store.search("vectors"), [])

    def test_pdf_upload_preserves_page_and_rejects_scanned_pdf(self):
        try:
            import pymupdf
        except ImportError:
            self.skipTest("PyMuPDF is not installed.")

        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Retrix PDF page extraction.")
        content = pdf.tobytes()
        pdf.close()

        response = self._upload(self.token_a, "manual.pdf", content)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(any(
            record["metadata"].get("page") == 1
            for record in self.runtime.collection.records.values()
        ))

        blank = pymupdf.open()
        blank.new_page()
        scanned_content = blank.tobytes()
        blank.close()
        scanned = self._upload(self.token_a, "scan.pdf", scanned_content)
        self.assertEqual(scanned.status_code, 422)
        self.assertIn("scanned", scanned.json()["detail"].lower())

    def test_ask_contract_persists_only_authenticated_users_message(self):
        self._upload(self.token_a, "private.txt", b"Private facts for user A.")
        response = self.client.post(
            "/ask",
            headers=self._auth(self.token_a),
            json={"query": "What is in my file?", "history": [{"role": "user", "content": "old"}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        for field in (
            "final_answer", "action", "route", "probs", "retrieved",
            "answer_confidence", "response_time_sec",
        ):
            self.assertIn(field, result)
        self.assertEqual(result["action"], "ANSWER")
        self.assertEqual(result["route"], "Single")
        self.assertEqual(result["retrieved"][0]["filename"], "private.txt")
        self.assertEqual(result["retrieved"][0]["document_id"], result["retrieved"][0]["chunk_id"].split("#")[0])
        self.assertIsNone(result["answer_confidence"])
        self.assertEqual(self.runtime.supabase.tables["messages"][0]["user_id"], USER_A)
        self.assertEqual(len(self.runtime.supabase.tables["messages"]), 1)

        other_user = self.client.post(
            "/ask",
            headers=self._auth(self.token_b),
            json={"query": "What is in my file?", "history": []},
        )
        self.assertEqual(other_user.status_code, 200, other_user.text)
        self.assertEqual(other_user.json()["retrieved"], [])
        self.assertEqual(other_user.json()["route"], "No search")
        self.assertEqual(self.runtime.supabase.tables["messages"][1]["user_id"], USER_B)
        self.assertEqual(len(self.runtime.supabase.tables["messages"]), 2)

    def test_complex_null_confidence_and_refusal_normalization(self):
        self.runtime.rag.next_result = {
            "route": "MULTI_STEP",
            "action": "DECOMPOSE",
            "n_searches": 3,
            "answer_confidence": None,
            "confident": None,
            "final_answer": "Complex answer",
            "retrieved": [],
        }
        complex_result = self.client.post(
            "/ask", headers=self._auth(self.token_a), json={"query": "Complex question"}
        ).json()
        self.assertEqual(complex_result["route"], "Multi-step")
        self.assertIsNone(complex_result["answer_confidence"])
        self.assertIsNone(complex_result["confident"])

        self.runtime.rag.next_result = {
            "route": "REFUSE",
            "action": "REFUSE",
            "n_searches": 2,
            "answer_confidence": None,
            "confident": None,
            "final_answer": "Engine refusal",
            "retrieved": [],
        }
        refusal = self.client.post(
            "/ask", headers=self._auth(self.token_a), json={"query": "Unknown"}
        ).json()
        self.assertEqual(refusal["action"], "REFUSE")
        self.assertEqual(refusal["route"], "Multi-step")
        self.assertEqual(refusal["final_answer"], "Sorry, I don't know")

    def test_delete_requires_ownership_and_removes_all_data(self):
        uploaded = self._upload(self.token_a, "remove.txt", b"Text to remove.")
        document_id = uploaded.json()["document"]["id"]
        storage_path = f"{USER_A}/{document_id}/remove.txt"
        self.assertIn(storage_path, self.runtime.supabase.storage.objects)

        denied = self.client.delete(
            f"/documents/{document_id}", headers=self._auth(self.token_b)
        )
        self.assertEqual(denied.status_code, 404)
        self.assertIn(storage_path, self.runtime.supabase.storage.objects)

        deleted = self.client.delete(
            f"/documents/{document_id}", headers=self._auth(self.token_a)
        )
        self.assertEqual(deleted.status_code, 200, deleted.text)
        self.assertEqual(deleted.json(), {"deleted": True, "id": document_id})
        self.assertNotIn(storage_path, self.runtime.supabase.storage.objects)
        self.assertFalse(any(
            record["metadata"]["doc_id"] == document_id
            for record in self.runtime.collection.records.values()
        ))

    def test_delete_rejects_tampered_storage_path(self):
        uploaded = self._upload(self.token_a, "owned.txt", b"User-owned data.")
        document_id = uploaded.json()["document"]["id"]
        own_path = f"{USER_A}/{document_id}/owned.txt"
        row = self.runtime.supabase.tables["documents"][0]
        row["storage_path"] = f"{USER_B}/{uuid4()}/other.txt"

        response = self.client.delete(
            f"/documents/{document_id}", headers=self._auth(self.token_a)
        )
        self.assertEqual(response.status_code, 409)
        self.assertIn(own_path, self.runtime.supabase.storage.objects)
        self.assertEqual(len(self.runtime.supabase.tables["documents"]), 1)
        self.assertEqual(self.runtime.supabase.tables["documents"][0]["status"], "ready")
        self.assertTrue(self.runtime.collection.records)

    def test_failed_upload_cleans_storage_and_marks_document_failed(self):
        self.runtime.collection.fail_add_after_write = True
        response = self._upload(
            self.token_a,
            "partial.txt",
            b"Text for a simulated partial indexing failure.",
        )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.runtime.supabase.storage.objects, {})
        self.assertEqual(len(self.runtime.supabase.tables["documents"]), 1)
        row = self.runtime.supabase.tables["documents"][0]
        self.assertEqual(row["status"], "failed")
        self.assertFalse(self.runtime.collection.records)
        self.assertEqual(self.runtime.store_for(USER_A).search("simulated"), [])

    def test_unsupported_upload_is_rejected(self):
        response = self._upload(self.token_a, "program.exe", b"not a document")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.runtime.supabase.tables["documents"], [])

    def test_upload_enforces_bucket_size_limit(self):
        with patch.object(main, "MAX_FILE_SIZE", 3):
            response = self._upload(self.token_a, "too-large.txt", b"four")
        self.assertEqual(response.status_code, 413)
        self.assertEqual(self.runtime.supabase.tables["documents"], [])

    def test_invalid_queries_and_cors(self):
        empty = self.client.post(
            "/ask", headers=self._auth(self.token_a), json={"query": " "}
        )
        self.assertEqual(empty.status_code, 400)
        cors = self.client.options(
            "/ask",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        self.assertEqual(cors.status_code, 200)
        self.assertEqual(
            cors.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
