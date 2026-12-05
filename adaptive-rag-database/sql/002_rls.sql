-- Row Level Security
-- Each logged-in user can read and write only rows where user_id = their auth id.
-- Supabase Auth sets auth.uid(). Passwords are never stored in these tables.
-- The backend service_role key bypasses RLS, so the API must still set user_id
-- from the JWT subject and must filter Chroma with that same user id.

alter table public.documents enable row level security;
alter table public.messages enable row level security;

grant usage on schema public to authenticated;
grant select, insert, update, delete on table public.documents to authenticated;
grant select, insert, update, delete on table public.messages to authenticated;
grant usage, select on all sequences in schema public to authenticated;

drop policy if exists documents_select_own on public.documents;
drop policy if exists documents_insert_own on public.documents;
drop policy if exists documents_update_own on public.documents;
drop policy if exists documents_delete_own on public.documents;

create policy documents_select_own
  on public.documents
  for select
  to authenticated
  using (user_id = auth.uid());

create policy documents_insert_own
  on public.documents
  for insert
  to authenticated
  with check (user_id = auth.uid());

create policy documents_update_own
  on public.documents
  for update
  to authenticated
  using (user_id = auth.uid())
  with check (user_id = auth.uid());

create policy documents_delete_own
  on public.documents
  for delete
  to authenticated
  using (user_id = auth.uid());

drop policy if exists messages_select_own on public.messages;
drop policy if exists messages_insert_own on public.messages;
drop policy if exists messages_update_own on public.messages;
drop policy if exists messages_delete_own on public.messages;

create policy messages_select_own
  on public.messages
  for select
  to authenticated
  using (user_id = auth.uid());

create policy messages_insert_own
  on public.messages
  for insert
  to authenticated
  with check (user_id = auth.uid());

create policy messages_update_own
  on public.messages
  for update
  to authenticated
  using (user_id = auth.uid())
  with check (user_id = auth.uid());

create policy messages_delete_own
  on public.messages
  for delete
  to authenticated
  using (user_id = auth.uid());
