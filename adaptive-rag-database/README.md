# Adaptive RAG database (Supabase only)

This folder is the database half of the project. It does not contain the Python backend or Chroma.

## Who stores what

| Data | Where | Why |
| --- | --- | --- |
| Email, password, user id | Supabase Auth | Supabase hashes the password. Our tables never store it. |
| Original PDF / TXT / MD file | Supabase Storage bucket `documents` | The file survives even if the vector index is wiped. |
| File row: name, path, chunk count, status | `public.documents` | Dashboard document list. `status = ready` means the file can be queried. |
| Question, answer, route, confidence, sources, time | `public.messages` | Previous questions, Results page, and the report counts. |
| Chunk text, embedding, page, chunk index | Chroma (backend, not in this zip) | Dense search. Each chunk's metadata has `user_id` and `doc_id`. |

`documents.id` is the same value as Chroma metadata `doc_id`.

Chroma queries must filter `where user_id = <the logged-in user>`. That is what stops one person's PDF from showing up in another person's answers. Row Level Security does the same job inside Supabase: `user_id = auth.uid()`.

## How to run

1. Create a free project at [supabase.com](https://supabase.com).
2. Authentication → Providers → turn **Email** on.
3. SQL Editor → New query. Paste and run these files **in order**:
   1. `sql/001_tables.sql`
   2. `sql/002_rls.sql`
   3. `sql/003_storage.sql`
4. Project Settings → API. Copy:
   - Project URL → frontend `VITE_SUPABASE_URL`
   - `anon` public key → frontend `VITE_SUPABASE_ANON_KEY`
   - `service_role` key → backend only, never the frontend, never GitHub

## Tables

### `documents`

| Column | Meaning |
| --- | --- |
| `id` | Primary key. Also the Chroma `doc_id`. |
| `user_id` | `auth.users.id`. Defaults to the logged-in user. |
| `filename` | Name shown in the sidebar. |
| `storage_path` | Path inside the `documents` bucket. |
| `file_type` | `pdf`, `txt`, or `md`. |
| `size_bytes` | File size. |
| `n_chunks` | How many chunks were written to Chroma. |
| `status` | `processing`, `ready`, or `failed`. |
| `created_at` | Upload time. |

### `messages`

| Column | Meaning |
| --- | --- |
| `question` / `answer` | What the user asked and what they were shown. |
| `route` | `No search`, `Single`, or `Multi-step`. |
| `action` | `ANSWER` or `REFUSE`. |
| `query_gate` | Gate result from the engine, if the backend sends one. |
| `n_searches` | How many retrievals ran. `0` when there is no document. |
| `answer_confidence` | 0 to 1. Empty when the answer did not use documents. |
| `confident` | Whether the score passed the calibrated threshold. |
| `sources` | JSON of filename, page, score, snippet. |
| `latency_ms` | Response time for the Results page. |

## Upload path the backend should follow

1. Save the file in Storage at `{user_id}/{document_id}/{filename}`.
2. Insert `documents` with `status = 'processing'`.
3. Extract text, chunk it, embed it, write chunks to Chroma with `user_id` and `doc_id`.
4. Set `n_chunks` and `status = 'ready'`.

Delete removes the storage object, the `documents` row, and the Chroma rows for that `doc_id`.

## What you should see after a test

Table Editor → `documents`: one row per upload, your user id, status moving to `ready`.

Table Editor → `messages`: one row per question, with route and answer.

Authentication → Users: the account, with no password column in `documents` or `messages`.
