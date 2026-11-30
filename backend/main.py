"""Retrix Backend: FastAPI service for Adaptive RAG with Confidence-Calibrated Routing.

Exposes:
- GET  /health : Server health check.
- POST /route  : Confidence-based routing of queries without document retrieval.
- POST /docs   : Upload and chunk TXT documents into the BM25 store.
- POST /ask    : Routed RAG answer generation (NO_RETRIEVAL, SINGLE_STEP, MULTI_STEP).
"""
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure src/ is accessible for imports
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Load environment variables
load_dotenv()


# ==============================================================================
# Mock LLM Adapter (Local CPU / Laptop Development)
# ==============================================================================
class MockLLM:
    """Mock LLM adapter for local development when GPU / Qwen2.5-3B is unavailable.
    
    Provides:
    - Realistic token log-probability confidence features matching gen_conf.py distribution.
    - Clearly marked '[MOCK_LLM]' answers to distinguish from real model inference.
    - Full compatibility with the Router (models/router.npz) and RagSystem interfaces.
    """

    def answer_with_confidence(self, query: str):
        """Generates a mock answer and realistic confidence features for the real Router."""
        q = query.strip().lower()
        # High confidence (low entropy, high log-probs) -> Router predicts NO_RETRIEVAL
        if any(k in q for k in ["who wrote", "capital of", "simple", "hello", "hi"]):
            feats = {
                "mean_lp": -0.05,
                "min_lp": -0.15,
                "first_lp": -0.02,
                "first_ent": 0.10,
                "n_tok": 4,
            }
        # Moderate confidence (medium log-probs & entropy) -> Router predicts MULTI_STEP
        elif any(k in q for k in ["compare", "difference", "explain steps", "multi", "how does"]):
            feats = {
                "mean_lp": -0.40,
                "min_lp": -1.20,
                "first_lp": -0.50,
                "first_ent": 1.50,
                "n_tok": 8,
            }
        # Lower confidence -> Router predicts SINGLE_STEP
        else:
            feats = {
                "mean_lp": -1.80,
                "min_lp": -3.20,
                "first_lp": -2.50,
                "first_ent": 4.50,
                "n_tok": 25,
            }
        return f"[MOCK_LLM] Direct answer for: {query}", feats

    def generate(self, prompt: str) -> str:
        """Greedy answer mock for retrieval paths in RagSystem."""
        if "reply exactly 'ANSWER:" in prompt:
            return "ANSWER: [MOCK_LLM] Answer synthesized from multi-step search context."
        return "[MOCK_LLM] Answer synthesized from retrieved context."


# ==============================================================================
# Lifespan: Load Router and RAG Components Once at Startup
# ==============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes models once on startup and keeps them in memory for all requests."""
    mock_llm_flag = os.getenv("MOCK_LLM", "1").strip().lower() in ("1", "true", "yes")
    model_path = os.path.join(ROOT_DIR, "models", "router.npz")

    try:
        from rag import DocStore, RagSystem
        from route import Retrix, Router

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Router model weights not found at: {model_path}")

        # Always load the REAL Router using numpy and the trained MLP weights
        router = Router(path=model_path)

        if mock_llm_flag:
            llm = MockLLM()
            print(f"[Retrix Backend] Initialized in MOCK_LLM mode. Router loaded from {model_path}.")
        else:
            try:
                from route import QwenLLM
                llm = QwenLLM()
                print("[Retrix Backend] Initialized with real Qwen2.5-3B LLM.")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to initialize real Qwen LLM: {e}. "
                    "Ensure PyTorch and Transformers are installed with GPU access, "
                    "or set MOCK_LLM=1 for local development."
                )

        retrix = Retrix(llm=llm, router=router)
        doc_store = DocStore()
        rag_system = RagSystem(retrix=retrix, store=doc_store)

        app.state.retrix = retrix
        app.state.rag = rag_system
        app.state.is_mock = mock_llm_flag
        app.state.init_error = None
    except Exception as err:
        print(f"[Retrix Backend] Startup Error: {err}")
        app.state.retrix = None
        app.state.rag = None
        app.state.is_mock = mock_llm_flag
        app.state.init_error = str(err)

    yield

    # Clean-up on shutdown if needed
    print("[Retrix Backend] Shutting down.")


# ==============================================================================
# FastAPI Application & CORS Setup
# ==============================================================================
app = FastAPI(
    title="Retrix Backend API",
    description="Adaptive RAG with Confidence-Calibrated Routing backend service.",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS for React frontend (Vite port 5173 / localhost)
cors_env = os.getenv("CORS_ORIGINS", "")
if cors_env.strip():
    allowed_origins = [o.strip() for o in cors_env.split(",") if o.strip()]
else:
    allowed_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Request and Response Schemas
# ==============================================================================
class QueryRequest(BaseModel):
    query: Optional[str] = Field(None, description="User question or query.")
    question: Optional[str] = Field(None, description="Frontend alias for query.")


# ==============================================================================
# API Endpoints
# ==============================================================================
@app.get("/health")
def health_check():
    """Health check endpoint to verify backend status."""
    if getattr(app.state, "init_error", None):
        raise HTTPException(
            status_code=503,
            detail=f"Backend initialization failed: {app.state.init_error}",
        )
    return {"status": "ok"}


@app.post("/route")
def route_query(req: QueryRequest):
    """Route a query using the Retrix router without document retrieval."""
    q = (req.query or req.question or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    retrix = getattr(app.state, "retrix", None)
    if not retrix:
        raise HTTPException(
            status_code=503,
            detail=f"Model not initialized: {getattr(app.state, 'init_error', 'unknown error')}",
        )

    try:
        # Calls the existing Retrix router
        result = retrix.route(q)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Routing execution failed: {str(e)}")


@app.post("/docs")
async def upload_document(file: UploadFile = File(...)):
    """Upload and store a TXT document in the RAG BM25 document store."""
    filename = file.filename or ""
    if not filename.lower().endswith(".txt"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type for '{filename}'. Only .txt files are supported.",
        )

    rag = getattr(app.state, "rag", None)
    if not rag:
        raise HTTPException(
            status_code=503,
            detail=f"RAG system not initialized: {getattr(app.state, 'init_error', 'unknown error')}",
        )

    try:
        content_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {str(e)}")

    if not content_bytes or not content_bytes.strip():
        raise HTTPException(status_code=400, detail="Document content cannot be empty.")

    # Decode safely with UTF-8
    try:
        text = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = content_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(status_code=400, detail="File is not valid UTF-8 text.")

    if not text.strip():
        raise HTTPException(status_code=400, detail="Document content cannot be empty.")

    try:
        # Call the existing RAG document store
        n_chunks = rag.store.add_text(filename, text)
        return {
            "n_chunks": n_chunks,
            # Additional keys for frontend compatibility
            "chunks": n_chunks,
            "chunks_added": n_chunks,
            "filename": filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to index document: {str(e)}")


@app.post("/ask")
def ask_question(req: QueryRequest):
    """Execute routed RAG pipeline for the query and return the answer with retrieved evidence."""
    q = (req.query or req.question or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    rag = getattr(app.state, "rag", None)
    if not rag:
        raise HTTPException(
            status_code=503,
            detail=f"RAG system not initialized: {getattr(app.state, 'init_error', 'unknown error')}",
        )

    try:
        # Call the existing RagSystem.ask method
        result = rag.ask(q)

        # Preserve actual return structure from src/rag.py
        # and provide compatible fields for the React frontend
        response_data = {
            "route": result.get("route"),
            "probs": result.get("probs"),
            "hypothetical_answer": result.get("hypothetical_answer"),
            "confidence": result.get("confidence"),
            "final_answer": result.get("final_answer"),
            "n_searches": result.get("n_searches"),
            "note": result.get("note"),
            "retrieved": result.get("retrieved", []),
            # Frontend compatibility fields
            "answer": result.get("final_answer", ""),
            "chunks": [
                {
                    "id": c.get("chunk_id"),
                    "text": c.get("chunk"),
                    "source": c.get("doc"),
                    "score": c.get("score"),
                }
                for c in result.get("retrieved", [])
            ],
        }
        return response_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG execution failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

