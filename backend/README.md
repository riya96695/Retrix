# Retrix Backend Service

FastAPI-powered backend for **Retrix: Adaptive RAG with Self-Correcting Retrieval via Confidence-Calibrated Routing**.

The backend serves the router and RAG pipeline as an HTTP API, allowing user queries to be routed dynamically between:
- `NO_RETRIEVAL`: Direct LLM answer without document search.
- `SINGLE_STEP`: Single BM25 search over user document chunks.
- `MULTI_STEP`: Multi-round iterative search with search query formulation.

---

## 1. Prerequisites

- **Operating System**: Windows (PowerShell), macOS, or Linux.
- **Python**: Python 3.10 or newer (tested with Python 3.14).
- **Git**: Installed and configured.
- **Model weights**: `models/router.npz` (already in the repository).

---

## 2. Python Environment Setup

Open **Windows PowerShell** in the repository root (`c:\Users\priya\Retrix`):

```powershell
# Check Python installation
python --version

# (Optional but recommended) Create a virtual environment
python -m venv venv

# Activate the virtual environment in PowerShell
.\venv\Scripts\Activate.ps1
```

> **Note**: If PowerShell shows a script execution error (`Execution_Policies`), run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

## 3. Dependency Installation

Install the required backend packages:

```powershell
pip install -r backend/requirements.txt
```

Backend packages:
- `fastapi`: Web framework.
- `uvicorn`: ASGI web server.
- `python-multipart`: For processing file uploads (`POST /docs`).
- `pydantic`: Request/response validation.
- `python-dotenv`: Environment variable management.
- `numpy`: Router MLP inference (CPU).
- `httpx`: HTTP client for testing.

---

## 4. Environment Configuration (.env)

Copy the provided example file to create your local `.env`:

```powershell
Copy-Item backend\.env.example backend\.env
```

Default contents:

```ini
# Retrix Backend Environment Configuration

# Set MOCK_LLM=1 to run locally on CPU/laptop without GPU or Qwen2.5-3B.
# The real Router (models/router.npz) and BM25 index are still executed!
MOCK_LLM=1

# Allowed CORS origins for the frontend (Vite React app defaults to port 5173)
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000

# Server host and port
HOST=0.0.0.0
PORT=8000
```

---

## 5. How to Enable Mock Mode vs Real Model Mode

### Local Development / Laptop Mode (`MOCK_LLM=1` - Default)
Local laptops often lack a dedicated GPU (e.g., Nvidia T4 / A100) or 8GB+ VRAM required to load `Qwen/Qwen2.5-3B-Instruct`.
- Keep `MOCK_LLM=1` in `backend/.env` or set it in PowerShell:
  ```powershell
  $env:MOCK_LLM="1"
  ```
- **What happens**:
  - The **real router** (`models/router.npz`) is loaded and calculates exact route probabilities on your CPU using NumPy.
  - The **real BM25 document store** chunks and indexes your uploaded documents.
  - LLM token generation uses a lightweight mock adapter with realistic token log-probability confidence features matching the training data distribution.
  - Mock answers are clearly prefixed with `[MOCK_LLM]`.

### Real Model Inference Mode (`MOCK_LLM=0` - Kaggle / Colab / GPU Server)
When running on a machine with CUDA GPU:
1. Install PyTorch and Transformers:
   ```powershell
   pip install torch transformers
   ```
2. Set `MOCK_LLM=0` in `.env`:
   ```powershell
   $env:MOCK_LLM="0"
   ```
3. Start the server. It will load `Qwen/Qwen2.5-3B-Instruct` onto your GPU.

---

## 6. How to Start the FastAPI Server

From the repository root, run:

```powershell
python backend/main.py
```

Or using `uvicorn` with auto-reload enabled:

```powershell
uvicorn backend.main:app --reload --port 8000
```

You will see:
```text
[Retrix Backend] Initialized in MOCK_LLM mode. Router loaded from .../models/router.npz.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Interactive API documentation (Swagger UI) is available in your browser at:
- **Swagger Docs**: http://localhost:8000/docs
- **Redoc**: http://localhost:8000/redoc

---

## 7. API Endpoints

### 1. `GET /health`
Verifies that the backend server is running and initialized.

- **Request**: `GET http://localhost:8000/health`
- **Response** (`200 OK`):
  ```json
  {
    "status": "ok"
  }
  ```

---

### 2. `POST /route`
Classifies a query using the Retrix router without performing document retrieval.

- **Request**: `POST http://localhost:8000/route`
- **Headers**: `Content-Type: application/json`
- **Body**:
  ```json
  {
    "query": "What is machine learning?"
  }
  ```
- **Response** (`200 OK`):
  ```json
  {
    "route": "SINGLE_STEP",
    "probs": {
      "NO_RETRIEVAL": 0.0,
      "SINGLE_STEP": 0.8242,
      "MULTI_STEP": 0.1758
    },
    "hypothetical_answer": "[MOCK_LLM] Direct answer for: What is machine learning?",
    "confidence": {
      "mean_lp": -1.8,
      "min_lp": -3.2,
      "first_lp": -2.5,
      "first_ent": 4.5,
      "n_tok": 25
    }
  }
  ```

---

### 3. `POST /upload` (and `POST /docs`)
Uploads and indexes a plain-text document (`.txt`) into the BM25 retrieval store.
- Both `POST /upload` and `POST /docs` point to the same handler for compatibility.
- Maximum file size: 10 MB.

- **Request**: `POST http://localhost:8000/upload` (or `http://localhost:8000/docs`)
- **Headers**: `Content-Type: multipart/form-data`
- **Body**: Form data with field `file` containing a `.txt` file.
- **Response** (`200 OK`):
  ```json
  {
    "n_chunks": 2,
    "chunks": 2,
    "chunks_added": 2,
    "filename": "sample.txt"
  }
  ```

---

### 4. `POST /ask`
Executes routed RAG. The router decides whether retrieval is needed (`NO_RETRIEVAL`, `SINGLE_STEP`, `MULTI_STEP`, or `REFUSE`), searches uploaded documents if needed, and returns the final answer with evidence.

- **Request**: `POST http://localhost:8000/ask`
- **Headers**: `Content-Type: application/json`
- **Body**:
  ```json
  {
    "query": "What is machine learning?"
  }
  ```
- **Response** (`200 OK`):
  ```json
  {
    "route": "SINGLE_STEP",
    "action": null,
    "probs": {
      "NO_RETRIEVAL": 0.0,
      "SINGLE_STEP": 0.8242,
      "MULTI_STEP": 0.1758
    },
    "hypothetical_answer": "[MOCK_LLM] Direct answer for: What is machine learning?",
    "confidence": {
      "mean_lp": -1.8,
      "min_lp": -3.2,
      "first_lp": -2.5,
      "first_ent": 4.5,
      "n_tok": 25
    },
    "final_answer": "[MOCK_LLM] Answer synthesized from retrieved context.",
    "n_searches": 1,
    "note": "",
    "answer_confidence": null,
    "confident": null,
    "retrieved": [
      {
        "chunk_id": "sample.txt#0",
        "doc": "sample.txt",
        "chunk": "Machine learning is a field of artificial intelligence...",
        "score": 0.863
      }
    ],
    "answer": "[MOCK_LLM] Answer synthesized from retrieved context.",
    "chunks": [
      {
        "id": "sample.txt#0",
        "text": "Machine learning is a field of artificial intelligence...",
        "source": "sample.txt",
        "score": 0.863
      }
    ]
  }
  ```

---

## 8. How to Test APIs Using Postman

1. **GET /health**:
   - Method: `GET`
   - URL: `http://localhost:8000/health`
   - Click **Send**. Status should be `200 OK`.

2. **POST /route**:
   - Method: `POST`
   - URL: `http://localhost:8000/route`
   - Headers: `Content-Type: application/json`
   - Body tab -> select **raw** -> format **JSON**:
     ```json
     {
       "query": "Who wrote Hamlet?"
     }
     ```
   - Click **Send**.

3. **POST /docs**:
   - Method: `POST`
   - URL: `http://localhost:8000/docs`
   - Body tab -> select **form-data**
   - Key: `file` -> hover over key and change dropdown from *Text* to **File**.
   - Value: Select any `.txt` file on your computer.
   - Click **Send**.

4. **POST /ask**:
   - Method: `POST`
   - URL: `http://localhost:8000/ask`
   - Headers: `Content-Type: application/json`
   - Body tab -> select **raw** -> format **JSON**:
     ```json
     {
       "query": "Who wrote Hamlet?"
     }
     ```
   - Click **Send**.

---

## 9. Automated Testing

Run the automated test suite with Python:

```powershell
python backend/test_backend.py
```

This executes 9 tests verifying:
- Server health check
- Valid and empty query handling on `/route`
- Valid TXT upload, unsupported file rejection, and empty document rejection on `/docs`
- Valid and empty query handling on `/ask`
- Verification of `MOCK_LLM=1` mode
- CORS preflight and origin headers for Vite frontend

---

## 10. Known Limitations

1. **Hardware Requirements for Real LLM**:
   Real generation and confidence feature extraction require `Qwen/Qwen2.5-3B-Instruct` with PyTorch and GPU (CUDA). On CPUs or standard laptops, `MOCK_LLM=1` must be used.
2. **File Types**:
   Currently only `.txt` files are supported by `/docs`. PDF parsing is out of scope for this backend module.
3. **In-Memory Store**:
   Uploaded document chunks are indexed in-memory using BM25 (`DocStore`). Restarting the server resets the document store.
