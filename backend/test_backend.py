"""Comprehensive test suite for the Retrix FastAPI backend.

Tests:
1. GET /health
2. POST /route with valid query
3. POST /route with empty query
4. POST /docs and POST /upload with valid TXT file
5. POST /upload with unsupported file and oversized content
6. POST /ask with valid query (verifies route, action, answer_confidence, confident, etc.)
7. POST /ask with empty query
8. MOCK_LLM=1 local development mode (verifies keyword matching fix)
9. CORS configuration
"""
import io
import os
import sys
import unittest

# Ensure backend and src are in path
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")

for p in [BACKEND_DIR, ROOT_DIR, SRC_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["MOCK_LLM"] = "1"

from fastapi.testclient import TestClient
from main import app


class TestRetrixBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    # 1. GET /health
    def test_01_health_check(self):
        """Test GET /health returns status ok."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data, {"status": "ok"})

    # 2. POST /route with valid query
    def test_02_route_valid_query(self):
        """Test POST /route returns actual route and probabilities from Router without retrieval."""
        response = self.client.post("/route", json={"query": "What is machine learning?"})
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertIn("route", data)
        self.assertIn("probs", data)
        self.assertIn("hypothetical_answer", data)
        self.assertIn("confidence", data)

        self.assertIn(data["route"], ["NO_RETRIEVAL", "SINGLE_STEP", "MULTI_STEP", "REFUSE"])
        self.assertIsInstance(data["probs"], dict)
        self.assertAlmostEqual(sum(data["probs"].values()), 1.0, places=2)

    # 3. POST /route with empty query
    def test_03_route_empty_query(self):
        """Test POST /route validates empty query with 400 Bad Request."""
        res_empty_str = self.client.post("/route", json={"query": "   "})
        self.assertEqual(res_empty_str.status_code, 400)
        self.assertIn("empty", res_empty_str.json()["detail"].lower())

        res_none = self.client.post("/route", json={})
        self.assertEqual(res_none.status_code, 400)
        self.assertIn("empty", res_none.json()["detail"].lower())

    # 4. POST /docs and POST /upload with valid TXT file
    def test_04_docs_and_upload_valid_txt(self):
        """Test both POST /docs and POST /upload chunk and index valid text."""
        content = (
            "Machine learning is a field of artificial intelligence. "
            "BM25 is a ranking function used by search engines to estimate relevance."
        ).encode("utf-8")

        # Test POST /docs
        res_docs = self.client.post(
            "/docs",
            files={"file": ("knowledge.txt", io.BytesIO(content), "text/plain")},
        )
        self.assertEqual(res_docs.status_code, 200)
        data_docs = res_docs.json()
        self.assertIn("n_chunks", data_docs)
        self.assertGreaterEqual(data_docs["n_chunks"], 1)

        # Test POST /upload (mentor alias)
        res_upload = self.client.post(
            "/upload",
            files={"file": ("upload_test.txt", io.BytesIO(content), "text/plain")},
        )
        self.assertEqual(res_upload.status_code, 200)
        data_upload = res_upload.json()
        self.assertIn("n_chunks", data_upload)
        self.assertGreaterEqual(data_upload["n_chunks"], 1)

    # 5. POST /upload with unsupported file and empty content
    def test_05_upload_validation_and_errors(self):
        """Test upload validation rejects non-TXT files and empty content."""
        fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
        response = self.client.post(
            "/upload",
            files={"file": ("document.pdf", fake_pdf, "application/pdf")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("only .txt", response.json()["detail"].lower())

        # Test empty document content
        empty_txt = io.BytesIO(b"   ")
        response_empty = self.client.post(
            "/upload",
            files={"file": ("empty.txt", empty_txt, "text/plain")},
        )
        self.assertEqual(response_empty.status_code, 400)
        self.assertIn("empty", response_empty.json()["detail"].lower())

    # 6. POST /ask with valid query
    def test_06_ask_valid_query(self):
        """Test POST /ask executes full RAG pipeline and returns all engine fields."""
        doc_text = "The Retrix framework decides how much retrieval a question needs before retrieving."
        self.client.post(
            "/upload",
            files={"file": ("retrix_info.txt", io.BytesIO(doc_text.encode("utf-8")), "text/plain")},
        )

        response = self.client.post("/ask", json={"query": "What does the Retrix framework decide?"})
        self.assertEqual(response.status_code, 200)
        data = response.json()

        # Check all required fields from contract and mentor requirements
        for field in [
            "route",
            "action",
            "probs",
            "hypothetical_answer",
            "confidence",
            "final_answer",
            "n_searches",
            "note",
            "answer_confidence",
            "confident",
            "retrieved",
            # Frontend aliases
            "answer",
            "chunks",
        ]:
            self.assertIn(field, data, f"Missing required field: {field}")

        self.assertIn(data["route"], ["SINGLE_STEP", "MULTI_STEP", "NO_RETRIEVAL", "REFUSE"])
        self.assertIsInstance(data["retrieved"], list)
        if data["retrieved"]:
            first = data["retrieved"][0]
            self.assertIn("chunk_id", first)
            self.assertIn("doc", first)
            self.assertIn("chunk", first)
            self.assertIn("score", first)

    # 7. POST /ask with empty query
    def test_07_ask_empty_query(self):
        """Test POST /ask validates empty query with 400 Bad Request."""
        res = self.client.post("/ask", json={"query": ""})
        self.assertEqual(res.status_code, 400)
        self.assertIn("empty", res.json()["detail"].lower())

    # 8. MOCK_LLM=1 local development mode & keyword matching fix
    def test_08_mock_mode_flag_and_word_boundaries(self):
        """Test MOCK_LLM=1 mode uses real router and fixes keyword matching for 'machine' vs 'hi'."""
        self.assertTrue(getattr(app.state, "is_mock", False))
        
        # 'What is machine learning?' must NOT trigger 'hi' keyword -> routes to SINGLE_STEP
        res_ml = self.client.post("/route", json={"query": "What is machine learning?"})
        self.assertEqual(res_ml.status_code, 200)
        data_ml = res_ml.json()
        self.assertEqual(data_ml["route"], "SINGLE_STEP")

        # Explicit 'hi' query does trigger high confidence -> routes to NO_RETRIEVAL
        res_hi = self.client.post("/route", json={"query": "hi there"})
        self.assertEqual(res_hi.status_code, 200)
        data_hi = res_hi.json()
        self.assertEqual(data_hi["route"], "NO_RETRIEVAL")

    # 9. CORS configuration
    def test_09_cors_headers(self):
        """Test CORS headers allow Vite frontend origin."""
        headers = {"Origin": "http://localhost:5173"}
        response = self.client.get("/health", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "http://localhost:5173")

        # Test preflight OPTIONS
        preflight = self.client.options(
            "/route",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        self.assertEqual(preflight.status_code, 200)
        self.assertEqual(preflight.headers.get("access-control-allow-origin"), "http://localhost:5173")


if __name__ == "__main__":
    unittest.main(verbosity=2)
