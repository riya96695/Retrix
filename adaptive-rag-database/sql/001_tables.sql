-- Adaptive RAG — Supabase tables
-- Run this whole file in the Supabase SQL Editor.
--
-- What lives here:
--   auth.users     login, email, password hash, user id  (Supabase Auth owns this)
--   documents      file metadata for each user
--   messages       question / answer history
--   storage        the real PDF / TXT / MD file
--
-- What does NOT live here:
--   passwords in our tables
--   embeddings
--   chunks
--   a custom users table
--
-- Chunks and embeddings stay in Chroma (backend). documents.id is the
-- doc_id stored in Chroma metadata, so one row here matches that user's chunks.

create extension if not exists pgcrypto;

create table if not exists public.documents (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade default auth.uid(),
  filename text not null,
  storage_path text not null,
  file_type text,
  size_bytes bigint,
  n_chunks integer not null default 0,
  status text not null default 'processing'
    check (status in ('processing', 'ready', 'failed')),
  created_at timestamptz not null default now()
);

comment on table public.documents is
  'One row per uploaded file. The file bytes live in the documents storage bucket. Chunks live in Chroma, keyed by this id.';

comment on column public.documents.status is
  'processing while text is extracted and embedded; ready when the file can be queried; failed if indexing did not finish.';

create table if not exists public.messages (
  id bigint generated always as identity primary key,
  user_id uuid not null references auth.users (id) on delete cascade default auth.uid(),
  question text not null,
  answer text,
  route text,
  action text,
  query_gate text,
  n_searches integer,
  answer_confidence real,
  confident boolean,
  sources jsonb,
  latency_ms integer,
  created_at timestamptz not null default now(),
  constraint messages_route_check check (
    route is null or route in ('No search', 'Single', 'Multi-step')
  ),
  constraint messages_action_check check (
    action is null or action in ('ANSWER', 'REFUSE')
  )
);

comment on table public.messages is
  'Chat history and the numbers used by the results page: route, confidence, sources, latency.';

comment on column public.messages.route is
  'No search = chatbot, no documents. Single = one retrieval. Multi-step = decomposed retrieval.';

comment on column public.messages.sources is
  'JSON array of chunks shown in the UI: filename, page, score, snippet. The vectors themselves stay in Chroma.';

create index if not exists documents_user_created_idx
  on public.documents (user_id, created_at desc);

create index if not exists documents_user_status_idx
  on public.documents (user_id, status);

create index if not exists messages_user_created_idx
  on public.messages (user_id, created_at desc);
