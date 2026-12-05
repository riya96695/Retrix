# Adaptive RAG Frontend

Clean, responsive React + Vite frontend for an Adaptive RAG engine with Supabase authentication, per-user document management (PDF, TXT, MD), grounded Q&A with citations, automatic refusal handling, and direct LLM chat fallback.

## Features

- **Landing Page (`/`)**: Minimal, professional overview of the workspace.
- **Separate Auth Pages (`/login`, `/signup`)**: Email & password authentication powered by Supabase Auth, redirecting to `/dashboard` on login.
- **Protected Dashboard (`/dashboard`)**:
  - **Document Sidebar**: Upload (`PDF`, `TXT`, `MD`) and delete user-scoped documents.
  - **ChatGPT-Style Chat**: Sends the Supabase JWT in the `Authorization: Bearer <token>` header.
  - **Adaptive Answer Rendering**:
    - When documents are uploaded: displays grounded answers, **confidence badge**, and **sources**.
    - When backend returns `action: "REFUSE"`: displays `"Sorry, I don't know based on your documents."`
    - When no documents are uploaded: operates as a normal chatbot with no sources shown.
    - Displays the retrieval **route** (`No search` / `Single` / `Multi-step`) beneath each assistant response.
- **Dark / Light Mode**, mobile-responsive drawer layout, loading indicators, and error handling.
- **Mock Demo Mode (`VITE_USE_MOCK=true`)**: Preview the complete UI and test all routes (`No search`, `Single`, `Multi-step`, and `REFUSE`) without running the backend.

## How the pages connect

The look matches the dark purple Adaptive RAG dashboard: sidebar, cards, cyan / amber / green route bars.

You can open any tab from the sidebar. Two moves happen on their own:

1. **Upload a file on Documents** (or paste text and click Add document). The app switches to **Query**. You do not have to click the Query tab.
2. **Ask a question on Query.** The answer, route label, confidence, and sources appear on that page. Click **View full result** (or a row under Recent Queries / the dashboard) to open **Results** for that same question.

Dashboard, Query, and Results all read the same question history. Deleting a document updates the list used by Query.

With `VITE_USE_MOCK=true`, documents and the demo login stay in the browser. With mock off, login is Supabase Auth and questions go to the backend API in `BACKEND_SPEC.md`. The frontend does not talk to Chroma.

## Getting Started

### 1. Open this folder

```bash
cd adaptive-rag-frontend
```

### 2. Install Dependencies

```bash
npm install
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` (never commit `.env`):

```bash
cp .env.example .env
```

#### Option A: Demo Mode First (`VITE_USE_MOCK=true`)

Keep `VITE_USE_MOCK=true` in `.env`. You can sign up / log in immediately in demo mode (or with Supabase keys if added) and test:
- **No documents uploaded** → normal chatbot (`No search` route).
- **Upload a document** → ask about `"architecture"`, `"summary"`, or `"policy"` for grounded answers with sources & confidence (`Single` / `Multi-step`), or ask about `"weather"` / `"unknown"` to trigger `REFUSE`.

#### Option B: Connect Supabase + Live Backend

1. Create a free project at [supabase.com](https://supabase.com) and enable **Email** provider under **Authentication → Providers**.
2. Update `.env`:

```env
VITE_USE_MOCK=false
VITE_API_BASE_URL=http://localhost:8000
VITE_SUPABASE_URL=https://your-project-id.supabase.co
VITE_SUPABASE_ANON_KEY=your-supabase-anon-key
```

### 4. Run Development Server

```bash
npm run dev
```

Open `http://localhost:5173`.

### 5. Build for Production

```bash
npm run build
npm run preview
```

## Notes for Backend Integration

- See `BACKEND_SPEC.md` and `src/api.js` for the expected request/response schema and `Authorization: Bearer <token>` contract.
- If your existing repo already has specific endpoint paths in `src/api.js`, keep those paths in `src/api.js` and ensure the `Authorization` header is passed as implemented here.
