# Retrix Backend API Contract

This document describes the API used by the current frontend in
`src/api.js`. The backend must use the authenticated Supabase user's JWT
subject as the user ID. Never accept a user ID from request data.

## Authentication

Every endpoint except `GET /health` requires:

```http
Authorization: Bearer <supabase_access_token>
```

The backend validates the JWT signature, issuer, audience, and expiry. It
supports the project's configured JWKS signing keys and legacy HS256
configuration. The Supabase service-role key belongs only in the backend's
local `.env`; it must never be exposed to frontend code.

## Endpoints

### `GET /health`

Public startup/health check.

```json
{ "status": "ok" }
```

### `GET /documents`

Returns the current user's documents. The frontend accepts either the array or
the containing object shown here:

```json
{
  "documents": [
    {
      "id": "uuid",
      "filename": "guide.pdf",
      "file_type": "pdf",
      "size_bytes": 2048,
      "n_chunks": 4,
      "status": "ready",
      "created_at": "2026-01-01T00:00:00Z",
      "storage_path": "user-uuid/document-uuid/guide.pdf"
    }
  ]
}
```

Allowed status values are `processing`, `ready`, and `failed`. Only `ready`
documents may be retrieved.

### `POST /upload`

Accepts `multipart/form-data` with a `file` field. Supported file extensions
are PDF, TXT, and MD. The maximum upload size is 50 MiB, matching the private
Supabase Storage bucket limit. Scanned PDFs without selectable text return a
clear error.

The backend stores the original file at
`{user_id}/{document_id}/{filename}`, inserts document metadata, indexes
chunks/embeddings in Chroma, and marks the row ready when indexing succeeds.
Failures mark the row failed and trigger best-effort cleanup.

```json
{
  "document": {
    "id": "uuid",
    "filename": "guide.pdf",
    "file_type": "pdf",
    "size_bytes": 2048,
    "n_chunks": 4,
    "status": "ready",
    "created_at": "2026-01-01T00:00:00Z"
  }
}
```

### `DELETE /documents/{id}`

Deletes only a document owned by the authenticated user. Before deleting the
Storage object, the backend validates that the stored path exactly matches
`{user_id}/{document_id}/{filename}`. It then removes the original file, the
user-scoped Chroma chunks, and the metadata row.

```json
{ "deleted": true, "id": "uuid" }
```

### `POST /ask`

Request body:

```json
{
  "query": "What is the policy?",
  "history": []
}
```

History is accepted for frontend compatibility; the current engine handles
one question at a time. Response fields include:

- `final_answer` and the frontend-compatible alias `answer`
- `action`: `ANSWER` or `REFUSE`
- `route`: `No search`, `Single`, or `Multi-step`
- `probs`
- `retrieved` (also returned as `sources`)
- `answer_confidence`, which may be `null`
- `response_time_sec` and the alias `responseTimeSec`
- `model_mode`: `mock` or `qwen`

Each retrieved source includes chunk/document information, filename, snippet,
score, and page/document ID when available. Refusals display as
`"Sorry, I don't know"`.

The backend stores one row per live answer in `public.messages`. In live mode,
the frontend's `saveMessageRecord()` intentionally skips its own insert to
avoid duplicates. Mock mode may continue saving through its authenticated
Supabase client.

## Storage and retrieval

`public.documents` stores file metadata and processing status, not document
text. Original files live in the private `documents` bucket. Chunk text and
explicit BGE-small embeddings from the existing engine implementation live in
Chroma. The backend filters every vector/BM25 search by authenticated user and
by ready document IDs. Dense and BM25 rankings are fused using the engine's
existing reciprocal-rank fusion behavior.

PDF chunk metadata retains page numbers. The backend checks ownership itself
because service-role access bypasses row-level security. It does not create or
use a `query_log` table.

## Local development

See [`../backend/README.md`](../backend/README.md) for environment variables,
dependency installation, startup commands, and offline test instructions.
