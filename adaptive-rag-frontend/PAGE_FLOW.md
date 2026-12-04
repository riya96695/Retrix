# Page flow

Colour and layout follow the Adaptive RAG screenshots: dark navy and purple, violet active nav, cyan Single-step bar, coral Multi-step bar, amber Fallback bar, green confidence.

| Screen | Route | What it shows |
| --- | --- | --- |
| Landing | `/` | Short intro, links to sign up and login |
| Sign up | `/signup` | Email + password through Supabase Auth |
| Login | `/login` | Email + password, then `/dashboard` |
| Dashboard | `/dashboard` tab Dashboard | Counts, latest question, recent questions |
| Documents | `/dashboard` tab Documents | Upload, paste text, indexed files |
| Query | `/dashboard` tab Query | Chat, router bars, retrieved chunks |
| Results | `/dashboard` tab Results | One question in full, plus static report numbers |
| Settings / About | same dashboard | Theme is also in the top bar |

## Automatic links

- Documents → Query: after a successful upload or pasted document, Query opens with a notice naming the file.
- Query → Results: each answer has a control that opens Results for that answer. Recent questions on Dashboard and Query do the same.
- Results → Query: the Results page can send you back to ask another question. The selected question stays selected.

Sidebar clicks still work whenever you want to look at another tab yourself.

## What the user sees after login

No documents yet: Query behaves as a normal chatbot. Route label is **No search**. No sources.

Documents uploaded: the answer uses those files. Sources show the file name and page or chunk. Route is **Single** or **Multi-step**. If the backend action is `REFUSE`, the text is `Sorry, I don't know based on your documents.`

Sample data (mock mode, top bar) loads the screenshot example: logistic regression, three chunks from `ML_Notes_Max_30_Pages.pdf`, and a refused question.
