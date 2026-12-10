"""Authenticated FastAPI service integrating Retrix, Supabase, and Chroma."""
import os
import re
import sys
import logging
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

# Ensure src/ is accessible for imports using safe absolute paths
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Load backend settings before importing engine modules that read environment values.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

if __package__:
    from .auth import AuthConfigurationError, InvalidAccessToken, verify_supabase_access_token
    from .chroma_store import BGEEmbedder, ChromaStore, create_chroma_collection
else:
    from auth import AuthConfigurationError, InvalidAccessToken, verify_supabase_access_token
    from chroma_store import BGEEmbedder, ChromaStore, create_chroma_collection

# Supabase's documents bucket is limited to 50 MiB.
MAX_FILE_SIZE = min(
    int(os.getenv("MAX_FILE_SIZE_BYTES", str(50 * 1024 * 1024))),
    50 * 1024 * 1024,
)
logger = logging.getLogger("retriX.backend")


# ==============================================================================
# Mock LLM Adapter (Local CPU / Laptop Development)
# ==============================================================================
class MockLLM:
    """Mock LLM adapter for local development when GPU / Qwen is unavailable.
    
    Provides:
    - Realistic token log-probability confidence features matching gen_conf.py distribution.
    - Clearly marked '[MOCK_LLM]' answers to distinguish from real model inference.
    - Full compatibility with the Router (models/router.npz) and RagSystem interfaces.
    """

    def answer_with_confidence(self, query: str):
        """Generates a mock answer and realistic confidence features for the Router."""
        q = query.strip().lower()
        words = set(re.findall(r"\b\w+\b", q))

        # High confidence (low entropy, high log-probs) -> Router predicts NO_RETRIEVAL
        # Note: 'hi' uses whole-word check so it does not match inside 'machine'
        if any(phrase in q for phrase in ["who wrote", "capital of", "simple", "hello"]) or "hi" in words:
            feats = {
                "mean_lp": -0.05,
                "min_lp": -0.15,
                "first_lp": -0.02,
                "first_ent": 0.10,
                "n_tok": 4,
            }
        # Moderate confidence (medium log-probs & entropy) -> Router predicts MULTI_STEP
        elif any(phrase in q for phrase in ["compare", "difference", "explain steps", "multi", "how does"]):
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
        """Greedy answer mock for retrieval paths in RagSystem.
        
        Extracts the most relevant grounded sentence from the retrieved context
        so that mock mode returns a realistic, document-grounded answer.
        """
        extracted = None
        if "Context:\n" in prompt:
            parts = prompt.split("Context:\n", 1)
            ctx = parts[1]
            q_text = ""
            if "\n\nQuestion:" in ctx:
                ctx, q_text = ctx.split("\n\nQuestion:", 1)
                q_text = q_text.strip().split("\n")[0].strip()

            # Clean document title markers like [filename.txt]
            clean_text = re.sub(r"\[[^\]]+\]\s*", "", ctx)
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]

            if sentences:
                stop = {
                    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
                    "is", "was", "are", "were", "be", "been", "being", "have", "has", "had",
                    "do", "does", "did", "the", "a", "an", "and", "or", "in", "on", "at",
                    "to", "for", "with", "by", "about", "that", "this", "it", "its", "as",
                    "an", "of", "your", "my", "me", "please", "explain", "describe", "tell"
                }
                q_words = set(
                    w for w in re.findall(r"\b[a-zA-Z0-9]+\b", q_text.lower())
                    if w not in stop and len(w) > 1
                )
                q_normalized = " ".join(re.findall(r"\b[a-zA-Z0-9]+\b", q_text.lower()))
                ranked_sentences = []
                q_lower = q_text.lower()
                for position, raw_sent in enumerate(sentences):
                    sent = re.sub(r"^[\s>*•\-]+", "", raw_sent).strip()
                    sent = re.sub(
                        r"^(?:(?:q(?:uestion)?|a(?:nswer)?)\s*\d*[.)]?|\d+[.)]|reference points?|coverage note)\s*:?\s*",
                        "",
                        sent,
                        flags=re.IGNORECASE,
                    ).strip()
                    # A mock extractor must not return the question itself as its answer.
                    if not sent or sent.rstrip().endswith("?"):
                        continue
                    sent_normalized = " ".join(re.findall(r"\b[a-zA-Z0-9]+\b", sent.lower()))
                    if sent_normalized == q_normalized:
                        continue
                    s_words = set(re.findall(r"\b[a-zA-Z0-9]+\b", sent.lower()))
                    overlap = len(q_words & s_words)
                    if q_words and overlap == 0:
                        continue
                    score = float(overlap)
                    # Bonus for numbers/dates if question asks when/year/date
                    if any(k in q_lower for k in ["when", "year", "date", "age", "time"]):
                        if re.search(r"\b\d{4}\b|\b\d+\b", sent):
                            score += 1.5
                    # Bonus for person names if question asks who/author/designer
                    if any(k in q_lower for k in ["who", "author", "designer", "creator", "person"]):
                        if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", sent):
                            score += 1.5
                    # Prefer statements containing more of the query's key terms,
                    # then keep the original document order for ties.
                    ranked_sentences.append((score, overlap, -position, sent))

                if ranked_sentences:
                    ranked_sentences.sort(reverse=True)
                    extracted = ranked_sentences[0][3]

        ans = extracted or "Not mentioned in the provided documents."
        if "reply exactly 'ANSWER:" in prompt:
            return f"ANSWER: [MOCK_LLM] {ans}"
        return f"[MOCK_LLM] {ans}"


class BackendRuntime:
    """Resources shared by requests; store switching and inference use one lock."""

    def __init__(self, rag, retrix, supabase, collection, embedder, is_mock):
        self.rag = rag
        self.retrix = retrix
        self.supabase = supabase
        self.collection = collection
        self.embedder = embedder
        self.is_mock = is_mock
        self.lock = threading.RLock()
        self.stores = {}

    def store_for(self, user_id):
        user_id = str(user_id)
        rows = _rows(
            _execute(
                self.supabase.table("documents")
                .select("id")
                .eq("user_id", user_id)
                .eq("status", "ready")
            )
        )
        ready_document_ids = {str(row["id"]) for row in rows}
        if user_id not in self.stores:
            self.stores[user_id] = ChromaStore(
                user_id=user_id,
                collection=self.collection,
                embedder=self.embedder,
                ready_document_ids=ready_document_ids,
            )
        else:
            self.stores[user_id].refresh_ready_documents(ready_document_ids)
        return self.stores[user_id]


def create_runtime():
    """Initialize the engine and backend integrations once, when the app starts."""
    supabase_url = os.getenv("SUPABASE_URL", "").strip()
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not supabase_url or not service_key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be configured.")

    from rag import DocStore, RagSystem
    from route import Retrix, Router
    from supabase import create_client

    is_mock = os.getenv("MOCK_LLM", "1").strip().lower() in ("1", "true", "yes")
    if is_mock:
        model_path = os.path.join(ROOT_DIR, "models", "router.npz")
        if not os.path.exists(model_path):
            raise FileNotFoundError("Router model weights are missing.")
        retrix = Retrix(llm=MockLLM(), router=Router(path=model_path))
        rag = RagSystem(retrix=retrix, store=DocStore(hybrid=False))
    else:
        # A failed Qwen load must fail startup; do not silently substitute MockLLM.
        retrix = Retrix()
        rag = RagSystem(retrix)

    supabase = create_client(supabase_url, service_key)
    persist_directory = os.getenv(
        "CHROMA_PERSIST_DIRECTORY",
        os.path.join(ROOT_DIR, "data", "chroma"),
    )
    _, collection = create_chroma_collection(persist_directory)
    embedder = BGEEmbedder(retrix)
    return BackendRuntime(rag, retrix, supabase, collection, embedder, is_mock)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create one engine/runtime per process and expose initialization failures safely."""
    try:
        runtime = create_runtime()
        app.state.runtime = runtime
        app.state.rag = runtime.rag
        app.state.retrix = runtime.retrix
        app.state.is_mock = runtime.is_mock
        app.state.init_error = None
    except Exception:
        logger.exception("Backend startup initialization failed.")
        app.state.runtime = None
        app.state.rag = None
        app.state.retrix = None
        app.state.is_mock = os.getenv("MOCK_LLM", "1").strip().lower() in ("1", "true", "yes")
        app.state.init_error = "Backend initialization failed; check dependencies and configuration."

    yield


def get_runtime():
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(
            status_code=503,
            detail=getattr(app.state, "init_error", None) or "Backend is not initialized.",
        )
    return runtime


bearer_scheme = HTTPBearer(auto_error=False)


def authenticated_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
):
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="A valid Supabase bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return verify_supabase_access_token(credentials.credentials)
    except AuthConfigurationError:
        raise HTTPException(status_code=503, detail="JWT verification is not configured.")
    except InvalidAccessToken:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@contextmanager
def user_engine(runtime, user_id):
    """Select the user's store while preventing cross-user shared-state races."""
    with runtime.lock:
        store = runtime.store_for(user_id)
        runtime.rag.store = store
        yield store


def _execute(query):
    response = query.execute()
    return getattr(response, "data", None)


def _rows(data):
    if data is None:
        return []
    return data if isinstance(data, list) else [data]


def _safe_filename(filename):
    return (filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()


def _validated_storage_path(user_id, document_id, filename, storage_path):
    safe_filename = _safe_filename(filename)
    expected_path = f"{user_id}/{document_id}/{safe_filename}"
    if (
        not safe_filename
        or safe_filename != filename
        or storage_path != expected_path
    ):
        raise HTTPException(
            status_code=409,
            detail="Stored document path does not match its owner and document ID.",
        )
    return expected_path


def extract_document_pages(content, file_type):
    """Return parsed document text and page-labelled text segments."""
    if file_type in ("txt", "md"):
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="Text file must use UTF-8 encoding.") from exc
        if not text.strip():
            raise HTTPException(status_code=400, detail="Document content cannot be empty.")
        return text, [(None, text)]

    try:
        import pymupdf
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="PDF support requires the PyMuPDF dependency.") from exc

    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            pages = [
                (page_number, page.get_text("text").strip())
                for page_number, page in enumerate(pdf, start=1)
            ]
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded PDF could not be read.") from exc

    page_texts = [(page, text) for page, text in pages if text]
    if not page_texts:
        raise HTTPException(
            status_code=422,
            detail="This PDF contains no extractable text. Scanned/image-only PDFs are not supported.",
        )
    return "\n\n".join(text for _, text in page_texts), page_texts


def _normalize_action(result):
    route = str(result.get("route", "")).upper()
    action = str(result.get("action", "")).upper()
    return "REFUSE" if route == "REFUSE" or "REFUSE" in action else "ANSWER"


def _normalize_route(result, action):
    searches = max(0, int(result.get("n_searches") or 0))
    if action == "REFUSE":
        if searches == 0:
            return "No search"
        return "Single" if searches == 1 else "Multi-step"

    raw_route = str(result.get("route", "")).upper()
    if raw_route in {"NO_RETRIEVAL", "NO SEARCH"} or searches == 0:
        return "No search"
    if raw_route in {"MULTI_STEP", "MULTI-STEP"} or searches > 1:
        return "Multi-step"
    return "Single"


def _normalize_retrieved(items, store):
    chunks_by_id = {chunk.get("doc_id"): chunk for chunk in store.chunks}
    retrieved = []
    for item in items or []:
        chunk_id = item.get("chunk_id") or item.get("doc_id")
        source = chunks_by_id.get(chunk_id, {})
        filename = item.get("filename") or item.get("doc") or source.get("title", "")
        chunk_text = item.get("chunk") or item.get("text") or ""
        result = {
            "chunk_id": chunk_id,
            "document_id": item.get("document_id") or source.get("document_id"),
            "filename": filename,
            "document": filename,
            "doc": filename,
            "chunk": chunk_text,
            "snippet": chunk_text,
            "score": item.get("score"),
        }
        page = item.get("page", source.get("page"))
        if page is not None:
            result["page"] = page
        retrieved.append(result)
    return retrieved


# ==============================================================================
# FastAPI Application & CORS Setup
# ==============================================================================
app = FastAPI(
    title="Retrix Backend API",
    description="Adaptive RAG with per-user Supabase and Chroma storage.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

cors_env = os.getenv("CORS_ORIGINS", "")
if cors_env.strip():
    allowed_origins = [origin.strip() for origin in cors_env.split(",") if origin.strip()]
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


class QueryRequest(BaseModel):
    query: Optional[str] = Field(None, description="User question or query.")
    question: Optional[str] = Field(None, description="Legacy alias for query.")
    history: List[Dict[str, Any]] = Field(default_factory=list)


@app.get("/health")
def health_check():
    """Public health endpoint; does not reveal configuration or secret values."""
    if getattr(app.state, "init_error", None):
        raise HTTPException(status_code=503, detail="Backend initialization failed.")
    return {"status": "ok"}


@app.get("/documents")
def list_documents(
    user_id: str = Depends(authenticated_user),
    runtime: BackendRuntime = Depends(get_runtime),
):
    try:
        with user_engine(runtime, user_id):
            data = _execute(
                runtime.supabase.table("documents")
                .select(
                    "id,filename,file_type,size_bytes,n_chunks,status,created_at,storage_path"
                )
                .eq("user_id", user_id)
                .order("created_at", desc=True)
            )
        return {"documents": _rows(data)}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to list documents.")
        raise HTTPException(status_code=502, detail="Could not load documents.") from exc


@app.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    user_id: str = Depends(authenticated_user),
    runtime: BackendRuntime = Depends(get_runtime),
):
    filename = _safe_filename(file.filename)
    extension = os.path.splitext(filename)[1].lower().lstrip(".")
    if extension not in {"pdf", "txt", "md"}:
        raise HTTPException(status_code=400, detail="Only PDF, TXT, and MD files are supported.")
    if not filename:
        raise HTTPException(status_code=400, detail="A filename is required.")

    try:
        content = file.file.read(MAX_FILE_SIZE + 1)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read the uploaded file.") from exc
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_FILE_SIZE // (1024 * 1024)} MB size limit.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="Document content cannot be empty.")

    text, page_texts = extract_document_pages(content, extension)
    document_id = str(uuid4())
    storage_path = f"{user_id}/{document_id}/{filename}"
    content_types = {
        "pdf": "application/pdf",
        "txt": "text/plain",
        "md": "text/markdown",
    }

    storage_uploaded = False
    with user_engine(runtime, user_id) as store:
        try:
            runtime.supabase.storage.from_("documents").upload(
                storage_path,
                content,
                file_options={"content-type": content_types[extension], "upsert": "false"},
            )
            storage_uploaded = True
            inserted = _execute(
                runtime.supabase.table("documents")
                .insert(
                    {
                        "id": document_id,
                        "user_id": user_id,
                        "filename": filename,
                        "storage_path": storage_path,
                        "file_type": extension,
                        "size_bytes": len(content),
                        "n_chunks": 0,
                        "status": "processing",
                    }
                )
                .select("id,filename,file_type,size_bytes,created_at")
            )
            n_chunks = store.add_text(
                filename,
                text,
                document_id=document_id,
                page_texts=page_texts,
                ready=False,
            )
            ready_rows = _rows(
                _execute(
                    runtime.supabase.table("documents")
                    .update({"n_chunks": n_chunks, "status": "ready"})
                    .eq("id", document_id)
                    .eq("user_id", user_id)
                    .select("id")
                )
            )
            if not ready_rows:
                raise RuntimeError("Document metadata could not be marked ready.")
            runtime.store_for(user_id)
            document_rows = _rows(inserted)
            document = document_rows[0] if document_rows else {}
            document.update(
                {
                    "id": document_id,
                    "filename": filename,
                    "file_type": extension,
                    "size_bytes": len(content),
                    "n_chunks": n_chunks,
                    "status": "ready",
                    "storage_path": storage_path,
                }
            )
            return {"document": document}
        except Exception as exc:
            cleanup_failed = False
            store.revoke_document(document_id)
            try:
                store.delete_document(document_id)
            except Exception:
                cleanup_failed = True
                logger.exception("Failed to remove partial Chroma chunks.")
            if storage_uploaded:
                try:
                    runtime.supabase.storage.from_("documents").remove([storage_path])
                except Exception:
                    cleanup_failed = True
                    logger.exception("Failed to remove a partial Storage upload.")
            try:
                _execute(
                    runtime.supabase.table("documents")
                    .update({"status": "failed", "n_chunks": 0})
                    .eq("id", document_id)
                    .eq("user_id", user_id)
                )
            except Exception:
                cleanup_failed = True
                logger.exception("Failed to mark partial document metadata as failed.")
            try:
                runtime.store_for(user_id)
            except Exception:
                cleanup_failed = True
                logger.exception("Failed to refresh ready document filters after upload failure.")
            logger.exception("Document upload/indexing failed.")
            detail = "Document upload or indexing failed."
            if cleanup_failed:
                detail += " Partial cleanup also failed; contact support."
            raise HTTPException(status_code=502, detail=detail) from exc


@app.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    user_id: str = Depends(authenticated_user),
    runtime: BackendRuntime = Depends(get_runtime),
):
    try:
        UUID(document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Document ID must be a UUID.") from exc

    try:
        with user_engine(runtime, user_id) as store:
            document_id = str(UUID(document_id))
            rows = _rows(
                _execute(
                    runtime.supabase.table("documents")
                    .select("id,filename,storage_path")
                    .eq("id", document_id)
                    .eq("user_id", user_id)
                    .limit(1)
                )
            )
            if not rows:
                raise HTTPException(status_code=404, detail="Document not found.")
            storage_path = _validated_storage_path(
                user_id,
                document_id,
                rows[0]["filename"],
                rows[0]["storage_path"],
            )
            status_rows = _rows(
                _execute(
                    runtime.supabase.table("documents")
                    .update({"status": "failed"})
                    .eq("id", document_id)
                    .eq("user_id", user_id)
                    .select("id")
                )
            )
            if not status_rows:
                raise RuntimeError("Document could not be made unavailable for deletion.")
            runtime.store_for(user_id)
            runtime.supabase.storage.from_("documents").remove([storage_path])
            store.delete_document(document_id)
            _execute(
                runtime.supabase.table("documents")
                .delete()
                .eq("id", document_id)
                .eq("user_id", user_id)
            )
        return {"deleted": True, "id": document_id}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Document deletion failed.")
        raise HTTPException(
            status_code=502,
            detail="Could not fully delete document data.",
        ) from exc


@app.post("/route")
def route_query(
    req: QueryRequest,
    user_id: str = Depends(authenticated_user),
    runtime: BackendRuntime = Depends(get_runtime),
):
    query = (req.query or req.question or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        with user_engine(runtime, user_id):
            return runtime.retrix.route(query)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Query routing failed.")
        raise HTTPException(status_code=500, detail="Query routing failed.") from exc


@app.post("/ask")
def ask_question(
    req: QueryRequest,
    user_id: str = Depends(authenticated_user),
    runtime: BackendRuntime = Depends(get_runtime),
):
    query = (req.query or req.question or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    started_at = time.perf_counter()
    try:
        with user_engine(runtime, user_id) as store:
            result = runtime.rag.ask(query)
            action = _normalize_action(result)
            route = _normalize_route(result, action)
            final_answer = (
                "Sorry, I don't know"
                if action == "REFUSE"
                else str(result.get("final_answer") or "")
            )
            retrieved = _normalize_retrieved(result.get("retrieved"), store)
            response_time_sec = round(time.perf_counter() - started_at, 4)
            answer_confidence = result.get("answer_confidence")
            message = {
                "user_id": user_id,
                "question": query,
                "answer": final_answer,
                "route": route,
                "action": action,
                "query_gate": result.get("query_gate"),
                "n_searches": max(0, int(result.get("n_searches") or 0)),
                "answer_confidence": answer_confidence,
                "confident": result.get("confident"),
                "sources": retrieved,
                "latency_ms": round(response_time_sec * 1000),
            }
            _execute(runtime.supabase.table("messages").insert(message))

            return {
                "final_answer": final_answer,
                "answer": final_answer,
                "action": action,
                "route": route,
                "probs": result.get("probs"),
                "retrieved": retrieved,
                "answer_confidence": answer_confidence,
                "confident": result.get("confident"),
                "response_time_sec": response_time_sec,
                "responseTimeSec": response_time_sec,
                "model_mode": "mock" if runtime.is_mock else "qwen",
                "sources": retrieved,
                "confidence": result.get("confidence"),
            }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("RAG request or message persistence failed.")
        raise HTTPException(status_code=502, detail="Could not complete the RAG request.") from exc


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
