# Retrix backend

The backend is a FastAPI service that connects the Retrix engine to Supabase and
Chroma. Supabase Auth identifies the caller, Supabase Storage keeps the original
uploaded file, Postgres stores document metadata and chat history, and Chroma
stores per-user text chunks and BGE-small embeddings.

The backend uses the existing engine in `src/`. It does not change the engine's
SIMPLE/COMPLEX routing decisions. `MOCK_LLM=1` substitutes the answer generator
only; it does not skip authentication, Supabase, Chroma, or BGE embeddings.

## Before starting

1. Use Python 3.10 or later.
2. Set up the Supabase project using the SQL files in
   `adaptive-rag-database/sql/` (`001_tables.sql`, `002_rls.sql`, and
   `003_storage.sql`).
3. Install the root requirements for the existing Retrix engine, then backend
   requirements:

   ```powershell
   python -m pip install -r requirements.txt
   python -m pip install -r backend\requirements.txt
   ```

   The root requirements include PyTorch and Transformers. On a machine with a
   CUDA GPU, follow PyTorch's official installation instructions to select a
   compatible CUDA build.
4. Copy the example configuration and fill it in locally:

   ```powershell
   Copy-Item backend\.env.example backend\.env
   ```

   Required variables:

   - `SUPABASE_URL`: project URL.
   - `SUPABASE_SERVICE_ROLE_KEY`: backend-only service-role key. Never put it in
     frontend code, commit it, or share it.
   - `MOCK_LLM`: `1` for the development answer generator; `0` to load Qwen.

   JWT settings:

   - Asymmetric Supabase JWTs use `SUPABASE_JWKS_URL`, or the JWKS endpoint
     derived from `SUPABASE_URL`. The issuer is derived from `SUPABASE_URL`
     unless `SUPABASE_JWT_ISSUER` is set.
   - `SUPABASE_JWT_AUDIENCE` defaults to `authenticated`.
   - For legacy HS256 tokens only, set `SUPABASE_JWT_SECRET` in the local
     backend `.env`. Never put it in the frontend.

   Optional settings are `CORS_ORIGINS` (comma-separated frontend origins),
   `CHROMA_PERSIST_DIRECTORY` (defaults to `data\chroma` under the repository),
   and `MAX_FILE_SIZE_BYTES` (defaults to 50 MiB; the backend caps this at the
   Supabase Storage bucket limit).

## Run the backend

From the repository root in PowerShell:

```powershell
python backend\main.py
```

Or:

```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

The first real-model startup downloads Qwen and BGE model files from Hugging
Face if they are not cached. `MOCK_LLM=0` does not fall back to mock answers if
Qwen initialization fails. A GPU is recommended for Qwen2.5-7B-Instruct; this
backend does not require Kaggle or Colab specifically, but a local machine needs
enough memory and the appropriate PyTorch installation.

`GET /health` is public. Every other endpoint requires:

```text
Authorization: Bearer <Supabase access token>
```

The API validates the token's signature, issuer, audience, and expiry, and uses
its `sub` claim as the user ID. It never trusts a user ID supplied in a request
body.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Public health check. |
| `GET` | `/documents` | List the authenticated user's document metadata. |
| `POST` | `/upload` | Upload a PDF, TXT, or MD file using multipart field `file`. |
| `DELETE` | `/documents/{id}` | Delete an owned document, its Storage object, and its Chroma chunks. |
| `POST` | `/ask` | Ask a question with JSON `{ "query": "...", "history": [] }`. |

`/ask` returns `final_answer`, normalized `action` (`ANSWER` or `REFUSE`),
normalized `route` (`No search`, `Single`, or `Multi-step`), `probs`,
`retrieved`, `answer_confidence`, and `response_time_sec`. A refusal is displayed
as `"Sorry, I don't know"`. `answer_confidence` and `confident` remain `null`
when the engine does not produce them, including its COMPLEX path. Conversation
history is accepted for API compatibility; the current engine processes only
the current question. The response also includes `answer`, `sources`,
`confidence`, `responseTimeSec`, and `model_mode` aliases/metadata consumed by
the current frontend.

## Data handling

- Original files are stored in the private `documents` bucket at
  `{user_id}/{document_id}/{filename}`.
- `documents` contains metadata and status, not document text.
- PDF, TXT, and MD contents are split into chunks and embedded using the
  existing BGE-small implementation in `src/embed.py`. Chunks, embeddings, and
  user/document metadata are stored in Chroma. Dense results and the engine's
  BM25 results are combined using the same reciprocal-rank fusion constants
  as `src/live_hybrid.py`. Searches filter by the authenticated `user_id` and
  only include chunks belonging to `ready` documents.
- PDF text extraction keeps page numbers. PDFs with no selectable text, such
  as scanned/image-only files, are rejected with a clear error.
- The backend uses the existing `documents` and `messages` Postgres tables. It
  does not create or use a `query_log` table.
- Because the backend uses a service-role key, it checks document ownership in
  backend code even though that key bypasses Supabase RLS. Before deleting a
  Storage object it also validates that the stored path exactly matches
  `{user_id}/{document_id}/{filename}`. A document is marked failed before
  deletion begins so incomplete cleanup cannot leave its chunks searchable.
- The engine has shared mutable store state. A process-wide lock protects user
  store selection and the complete route/answer operation.

## Tests

Run the consolidated backend test suite from the repository root:

```powershell
python backend\test_backend.py
```

Most tests use local fakes for Supabase and Chroma and do not need Supabase
credentials or a Qwen/GPU environment. One test uses a real in-memory
ChromaDB collection with a fake embedder. Tests cover the API contract,
authentication, user isolation, ready-only retrieval, storage-path validation,
upload cleanup, deletion, and response normalization. A passing local suite
does not prove connectivity to a real Supabase project, real BGE embeddings,
or real Qwen inference.
