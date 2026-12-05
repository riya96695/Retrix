# Backend API Contract (`BACKEND_SPEC.md`)

All protected endpoints expect the Supabase JWT access token in the request headers:

```http
Authorization: Bearer <supabase_access_token>
```

The backend should verify the JWT using Supabase's JWT secret / JWKS and scope all documents and vector retrieval to `user_id = sub`.

---

## Endpoints

### 1. List User Documents
- **Method & Path**: `GET /documents`
- **Response (`200 OK`)**:
```json
{
  "documents": [
    {
      "id": "doc_123",
      "filename": "company-policy.pdf",
      "file_type": "pdf",
      "size_bytes": 245760,
      "created_at": "2026-12-02T09:00:00Z"
    }
  ]
}
```

### 2. Upload Document
- **Method & Path**: `POST /documents/upload`
- **Content-Type**: `multipart/form-data` with field `file` (`.pdf`, `.txt`, or `.md`)
- **Response (`200` / `201`)**:
```json
{
  "document": {
    "id": "doc_124",
    "filename": "architecture.md",
    "file_type": "md",
    "size_bytes": 12480,
    "created_at": "2026-12-02T09:05:00Z"
  }
}
```

### 3. Delete Document
- **Method & Path**: `DELETE /documents/:id`
- **Response (`200` / `204`)**:
```json
{
  "deleted": true,
  "id": "doc_124"
}
```

### 4. Ask / Chat Query
- **Method & Path**: `POST /chat`
- **Body**:
```json
{
  "query": "What is the refund policy?",
  "history": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ]
}
```
- **Response (`200 OK`)**:
```json
{
  "answer": "Refunds are processed within 7 business days...",
  "action": "ANSWER",
  "route": "Single",
  "confidence": 0.91,
  "sources": [
    {
      "document_id": "doc_123",
      "filename": "company-policy.pdf",
      "page": 2,
      "snippet": "All eligible refund requests are processed within 7 business days..."
    }
  ]
}
```

#### Field Values
- `action`: `"ANSWER"` | `"REFUSE"`
  - When `"REFUSE"`, the frontend renders: `"Sorry, I don't know based on your documents."`
- `route`: `"No search"` | `"Single"` | `"Multi-step"` (also normalizes `"no_search"`, `"single"`, `"multi_step"`).
- `confidence`: number (`0.0` to `1.0`) or string (`"High"`, `"Medium"`, `"Low"`), or `null` when no documents are used.
- `sources`: array of source chunks (empty when no documents are uploaded).
