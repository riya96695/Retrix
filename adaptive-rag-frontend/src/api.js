import { isSupabaseConfigured, supabase } from './lib/supabase';

const ENV_USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';
const ENV_API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
).replace(/\/+$/, '');

export const REFUSAL_DOCS_MESSAGE = "Sorry, I don't know based on your documents.";
export const REFUSAL_NO_DOCS_MESSAGE =
  'Mock mode is enabled, so no real LLM is connected. Turn off Mock mode in Settings and start the Retrix backend to get a direct answer.';
export const ALLOWED_EXTENSIONS = ['pdf', 'txt', 'md'];

const SETTINGS_KEY = 'reTrix_settings_v2';

export function getRuntimeSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}');
    return {
      apiBaseUrl: (saved.apiBaseUrl || ENV_API_BASE_URL).replace(/\/+$/, ''),
      useMock: typeof saved.useMock === 'boolean' ? saved.useMock : ENV_USE_MOCK,
      chunksPerQuery: Number(saved.chunksPerQuery) || 3,
      avatarLetter: saved.avatarLetter || '',
    };
  } catch {
    return {
      apiBaseUrl: ENV_API_BASE_URL,
      useMock: ENV_USE_MOCK,
      chunksPerQuery: 3,
      avatarLetter: '',
    };
  }
}

export function saveRuntimeSettings(next) {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
}

export function normalizeRoute(rawRoute) {
  if (!rawRoute) return 'No search';
  const normalized = String(rawRoute).trim().toLowerCase().replace(/[_-]/g, ' ');
  if (normalized.includes('multi')) return 'Multi-step';
  if (normalized.includes('single')) return 'Single';
  if (normalized.includes('refuse')) return 'REFUSE';
  if (
    normalized.includes('no search') ||
    normalized.includes('no retrieval') ||
    normalized === 'none' ||
    normalized === 'direct'
  ) {
    return 'No search';
  }
  return String(rawRoute);
}

function buildAuthHeaders(accessToken, extraHeaders = {}) {
  const headers = { ...extraHeaders };
  if (accessToken) {
    headers.Authorization = `Bearer ${accessToken}`;
  }
  return headers;
}

async function parseErrorResponse(response) {
  let detail = `Request failed (${response.status})`;
  try {
    const data = await response.json();
    detail = data.detail || data.message || data.error || detail;
  } catch {
    // Ignore non-JSON error bodies
  }
  return new Error(detail);
}

// ---------------------------------------------------------------------------
// Mock storage & adaptive RAG simulator (active when mock mode is enabled)
// ---------------------------------------------------------------------------

function mockDocsKey(userId = 'demo') {
  return `adaptive_rag_mock_docs_${userId}`;
}

function previewCacheKey(userId = 'demo') {
  return `adaptive_rag_doc_previews_${userId}`;
}

function canUseSupabaseStorage(userId) {
  return Boolean(
    isSupabaseConfigured &&
      supabase &&
      userId &&
      !String(userId).startsWith('demo-')
  );
}

function readPreviewCache(userId) {
  try {
    return JSON.parse(localStorage.getItem(previewCacheKey(userId)) || '{}');
  } catch {
    return {};
  }
}

function writePreviewCache(userId, docId, preview) {
  try {
    const cache = readPreviewCache(userId);
    cache[docId] = preview;
    localStorage.setItem(previewCacheKey(userId), JSON.stringify(cache));
  } catch {
    // Ignore storage quota issues for optional preview cache
  }
}

function removePreviewCache(userId, docId) {
  try {
    const cache = readPreviewCache(userId);
    delete cache[docId];
    localStorage.setItem(previewCacheKey(userId), JSON.stringify(cache));
  } catch {
    // Ignore
  }
}

function getMimeTypeForExtension(ext) {
  if (ext === 'pdf') return 'application/pdf';
  if (ext === 'md') return 'text/markdown';
  return 'text/plain';
}

function mapSupabaseDocRow(row, preview = '') {
  return {
    id: row.id,
    filename: row.filename,
    storage_path: row.storage_path,
    file_type: row.file_type || getFileExtension(row.filename || ''),
    size_bytes: row.size_bytes ?? 0,
    n_chunks: row.n_chunks ?? 0,
    chunks: row.n_chunks ?? 0,
    status: row.status || 'ready',
    created_at: row.created_at,
    preview,
  };
}

async function hydrateDocPreviews(rows, userId) {
  const cache = readPreviewCache(userId);
  return Promise.all(
    rows.map(async (row) => {
      if (typeof cache[row.id] === 'string' && cache[row.id].length > 0) {
        return mapSupabaseDocRow(row, cache[row.id]);
      }

      const ext = row.file_type || getFileExtension(row.filename || '');
      if ((ext === 'txt' || ext === 'md') && row.storage_path) {
        try {
          const { data: blob, error } = await supabase.storage
            .from('documents')
            .download(row.storage_path);
          if (!error && blob) {
            const text = (await blob.text()).trim();
            writePreviewCache(userId, row.id, text);
            return mapSupabaseDocRow(row, text);
          }
        } catch {
          // Ignore download error for preview hydration
        }
      }

      const fallbackPreview =
        ext === 'pdf'
          ? 'PDF stored in Supabase Storage. Connect the Retrix backend for full PDF chunk extraction.'
          : '';
      return mapSupabaseDocRow(row, fallbackPreview);
    })
  );
}

function readMockDocs(userId) {
  try {
    return JSON.parse(localStorage.getItem(mockDocsKey(userId)) || '[]');
  } catch {
    return [];
  }
}

function writeMockDocs(userId, docs) {
  localStorage.setItem(mockDocsKey(userId), JSON.stringify(docs));
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function getFileExtension(filename) {
  const parts = filename.split('.');
  return parts.length > 1 ? parts.pop().toLowerCase() : 'txt';
}

async function readTextSnippet(file, ext) {
  if (ext === 'txt' || ext === 'md') {
    try {
      const text = await file.text();
      return text.trim();
    } catch {
      return '';
    }
  }
  return 'PDF text cannot be extracted in mock mode. Turn off Mock mode and upload through the Retrix backend.';
}

function estimateChunks(sizeBytes, previewText) {
  if (previewText && previewText.length > 0) {
    return Math.max(1, Math.ceil(previewText.length / 260));
  }
  return Math.max(1, Math.round((sizeBytes || 2048) / 4096));
}

function generateMockRagResponse(query, docs, chunksLimit = 3) {
  const q = query.trim();
  const qLower = q.toLowerCase();

  // Mock mode has no language model. Be explicit instead of presenting canned text as an answer.
  if (!docs || docs.length === 0) {
    return {
      answer: REFUSAL_NO_DOCS_MESSAGE,
      action: 'REFUSE',
      route: 'No search',
      confidence: null,
      sources: [],
      probabilities: null,
      responseTimeSec: null,
    };
  }

  // Case 2: Documents ARE uploaded
  const isMultiStep =
    docs.length > 1 &&
    (qLower.includes('compare') ||
      qLower.includes('difference') ||
      qLower.includes(' and ') ||
      q.length > 65);

  const route = isMultiStep ? 'Multi-step' : 'Single';
  const probabilities = null;

  const queryTerms = qLower.split(/\W+/).filter((w) => w.length > 2);
  const scoredDocs = docs
    .map((doc) => {
      const hay = `${doc.filename} ${doc.preview || ''}`.toLowerCase();
      const hits = queryTerms.reduce((acc, term) => (hay.includes(term) ? acc + 1 : acc), 0);
      return { doc, hits };
    })
    .sort((a, b) => b.hits - a.hits);

  const matches = scoredDocs.filter((entry) => entry.hits > 0);
  if (matches.length === 0) {
    return {
      answer: "Mock mode found no matching text. Use the Retrix backend for document retrieval and LLM answers.",
      action: 'REFUSE',
      route,
      confidence: null,
      sources: [],
      probabilities: null,
      responseTimeSec: null,
    };
  }
  const chosenEntries = matches.slice(0, chunksLimit);
  const chosen = chosenEntries.map((entry) => entry.doc);

  const sources = chosen.map((doc, idx) => ({
    document_id: doc.id,
    filename: doc.filename,
    page: null,
    score: Number((chosenEntries[idx].hits / Math.max(1, queryTerms.length)).toFixed(3)),
    snippet:
      doc.preview && doc.preview.length > 15
        ? doc.preview.slice(0, 220) + (doc.preview.length > 220 ? '...' : '')
        : `Matched excerpt inside ${doc.filename} relevant to "${q}".`,
  }));

  const confidence = Math.max(
    0,
    Math.min(0.95, chosen.reduce((sum, doc) => {
    const match = scoredDocs.find((entry) => entry.doc.id === doc.id);
      return sum + (match?.hits || 0);
    }, 0) / Math.max(1, queryTerms.length))
  );
  const answer = isMultiStep
    ? `Synthesized from ${chosen.map((d) => d.filename).join(', ')}:\n\n${sources
        .map((s, i) => `${i + 1}. (${s.filename}) ${s.snippet}`)
        .join('\n\n')}`
    : `Based on ${chosen[0].filename}:\n\n${sources[0].snippet}`;

  return {
    answer,
    action: 'ANSWER',
    route,
    confidence,
    sources,
    probabilities,
    responseTimeSec: null,
  };
}

// ---------------------------------------------------------------------------
// Public API Contract
// ---------------------------------------------------------------------------

export async function fetchDocuments({ accessToken, userId } = {}) {
  const { useMock, apiBaseUrl } = getRuntimeSettings();
  if (useMock) {
    if (canUseSupabaseStorage(userId)) {
      const { data, error } = await supabase
        .from('documents')
        .select('*')
        .order('created_at', { ascending: false });
      if (error) throw new Error(error.message || 'Failed to load documents from Supabase.');
      return hydrateDocPreviews(data || [], userId);
    }

    await delay(220);
    return readMockDocs(userId);
  }

  const response = await fetch(`${apiBaseUrl}/documents`, {
    method: 'GET',
    headers: buildAuthHeaders(accessToken),
  });
  if (!response.ok) throw await parseErrorResponse(response);
  const data = await response.json();
  return Array.isArray(data) ? data : data.documents || [];
}

export async function uploadDocument(file, { accessToken, userId } = {}) {
  const ext = getFileExtension(file.name);
  if (!ALLOWED_EXTENSIONS.includes(ext)) {
    throw new Error('Unsupported file type. Please upload PDF, TXT, or MD files.');
  }

  const { useMock, apiBaseUrl } = getRuntimeSettings();
  if (useMock) {
    const preview = await readTextSnippet(file, ext);
    const nChunks = estimateChunks(file.size, preview);

    if (canUseSupabaseStorage(userId)) {
      const docId =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
      const safeFileName = file.name.replace(/[^a-zA-Z0-9._-]/g, '_');
      const storagePath = `${userId}/${docId}/${safeFileName}`;
      const contentType = getMimeTypeForExtension(ext);

      const { error: uploadError } = await supabase.storage
        .from('documents')
        .upload(storagePath, file, { contentType, upsert: false });

      if (uploadError) {
        throw new Error(uploadError.message || 'Failed to upload file to Supabase Storage.');
      }

      const { data: insertedRow, error: insertError } = await supabase
        .from('documents')
        .insert({
          id: docId,
          user_id: userId,
          filename: file.name,
          storage_path: storagePath,
          file_type: ext,
          size_bytes: file.size,
          n_chunks: nChunks,
          status: 'ready',
        })
        .select()
        .single();

      if (insertError) {
        await supabase.storage.from('documents').remove([storagePath]);
        throw new Error(insertError.message || 'Failed to save document metadata.');
      }

      writePreviewCache(userId, insertedRow.id, preview);
      return mapSupabaseDocRow(insertedRow, preview);
    }

    await delay(350);
    const newDoc = {
      id: `doc_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      filename: file.name,
      file_type: ext,
      size_bytes: file.size,
      chunks: nChunks,
      created_at: new Date().toISOString(),
      preview,
    };
    const existing = readMockDocs(userId);
    writeMockDocs(userId, [newDoc, ...existing]);
    return newDoc;
  }

  const formData = new FormData();
  formData.append('file', file);

  const response = await fetch(`${apiBaseUrl}/upload`, {
    method: 'POST',
    headers: buildAuthHeaders(accessToken),
    body: formData,
  });
  if (!response.ok) throw await parseErrorResponse(response);
  const data = await response.json();
  return data.document || data;
}

export async function uploadTextDocument(
  filename,
  content,
  { accessToken, userId } = {}
) {
  const safeName = filename.trim() || `notes_${Date.now()}.txt`;
  const finalName = /\.(txt|md)$/i.test(safeName) ? safeName : `${safeName}.txt`;
  const file = new File([content], finalName, { type: 'text/plain' });
  return uploadDocument(file, { accessToken, userId });
}

export async function deleteDocument(
  documentId,
  { accessToken, userId, storagePath } = {}
) {
  const { useMock, apiBaseUrl } = getRuntimeSettings();
  if (useMock) {
    if (canUseSupabaseStorage(userId)) {
      let pathToDelete = storagePath;
      if (!pathToDelete) {
        const { data: docRow } = await supabase
          .from('documents')
          .select('storage_path')
          .eq('id', documentId)
          .maybeSingle();
        pathToDelete = docRow?.storage_path || null;
      }

      const { error: deleteError } = await supabase
        .from('documents')
        .delete()
        .eq('id', documentId);
      if (deleteError) {
        throw new Error(deleteError.message || 'Failed to delete document.');
      }

      if (pathToDelete) {
        await supabase.storage.from('documents').remove([pathToDelete]);
      }
      removePreviewCache(userId, documentId);
      return { deleted: true, id: documentId };
    }

    await delay(200);
    const existing = readMockDocs(userId);
    writeMockDocs(
      userId,
      existing.filter((doc) => doc.id !== documentId)
    );
    return { deleted: true, id: documentId };
  }

  const response = await fetch(
    `${apiBaseUrl}/documents/${encodeURIComponent(documentId)}`,
    {
      method: 'DELETE',
      headers: buildAuthHeaders(accessToken),
    }
  );
  if (!response.ok) throw await parseErrorResponse(response);
  if (response.status === 204) return { deleted: true, id: documentId };
  return response.json();
}

export async function sendChatQuery(
  { query, history = [] },
  { accessToken, userId, hasDocuments = false, docs = null } = {}
) {
  const { useMock, apiBaseUrl, chunksPerQuery } = getRuntimeSettings();

  if (useMock) {
    const startedAt = performance.now();
    await delay(120);
    let activeDocs = Array.isArray(docs) ? docs : null;
    if (!activeDocs) {
      activeDocs = canUseSupabaseStorage(userId)
        ? await fetchDocuments({ accessToken, userId })
        : readMockDocs(userId);
    }
    const result = generateMockRagResponse(query, activeDocs, chunksPerQuery);
    return {
      ...result,
      responseTimeSec: Number(((performance.now() - startedAt) / 1000).toFixed(3)),
    };
  }

  const startedAt = performance.now();
  const response = await fetch(`${apiBaseUrl}/ask`, {
    method: 'POST',
    headers: buildAuthHeaders(accessToken, {
      'Content-Type': 'application/json',
    }),
    body: JSON.stringify({ query, history }),
  });
  if (!response.ok) throw await parseErrorResponse(response);

  const data = await response.json();
  const elapsedSec = Number(((performance.now() - startedAt) / 1000).toFixed(2));
  const rawAction = String(data.action || 'ANSWER').toUpperCase();
  const action = rawAction.includes('REFUSE') ? 'REFUSE' : 'ANSWER';
  const route = normalizeRoute(data.route);

  let answerText = data.answer || data.final_answer || data.hypothetical_answer || '';
  const rawProbs = data.probs || data.probabilities || {};
  const asPercent = (value) =>
    typeof value === 'number' ? Math.round(value <= 1 ? value * 100 : value) : null;
  const probabilities = {
    single: asPercent(rawProbs.SINGLE_STEP ?? rawProbs.single),
    multi: asPercent(rawProbs.MULTI_STEP ?? rawProbs.multi),
    fallback: asPercent(rawProbs.NO_RETRIEVAL ?? rawProbs.fallback),
  };
  const hasProbabilities = Object.values(probabilities).some((value) => value !== null);
  const retrieved = Array.isArray(data.retrieved) ? data.retrieved : [];
  const chunks = Array.isArray(data.chunks) ? data.chunks : [];
  const sources = (retrieved.length ? retrieved : chunks).map((item) => ({
    document_id: item.document_id || item.id || item.chunk_id,
    filename: item.filename || item.doc || item.source || 'Document',
    page: item.page ?? null,
    score: item.score ?? null,
    snippet: item.snippet || item.chunk || item.text || '',
  }));
  const modelMode = data.model_mode || null;
  if (modelMode === 'mock' && sources.length === 0 && action !== 'REFUSE') {
    answerText = 'MOCK_LLM is enabled. Turn it off in backend/.env (set MOCK_LLM=0) to get a real direct LLM answer.';
  }
  const confidence =
    typeof data.answer_confidence === 'number'
      ? data.answer_confidence
      : typeof data.confidence === 'number'
        ? data.confidence
        : null;

  return {
    answer: answerText,
    action,
    route,
    modelMode,
    confidence,
    sources,
    probabilities: hasProbabilities ? probabilities : null,
    responseTimeSec: Number(data.response_time_sec ?? data.responseTimeSec ?? elapsedSec),
  };
}

export async function testBackendConnection(accessToken) {
  const { apiBaseUrl } = getRuntimeSettings();
  const response = await fetch(`${apiBaseUrl}/health`, {
    method: 'GET',
    headers: buildAuthHeaders(accessToken),
  });
  return response.ok;
}

const VALID_DB_ROUTES = new Set(['No search', 'Single', 'Multi-step']);

function toValidDbRoute(route) {
  const normalized = normalizeRoute(route);
  return VALID_DB_ROUTES.has(normalized) ? normalized : null;
}

export async function fetchMessageHistory({ userId } = {}) {
  if (!canUseSupabaseStorage(userId)) {
    return { messages: [], queryLogs: [] };
  }

  const { data, error } = await supabase
    .from('messages')
    .select('*')
    .order('created_at', { ascending: true });

  if (error) {
    throw new Error(error.message || 'Failed to load message history.');
  }

  const rows = data || [];
  const messages = [];
  const telemetries = [];

  for (const row of rows) {
    const sources = Array.isArray(row.sources) ? row.sources : [];
    const responseTimeSec =
      typeof row.latency_ms === 'number'
        ? Number((row.latency_ms / 1000).toFixed(3))
        : null;
    const action = row.action === 'REFUSE' ? 'REFUSE' : 'ANSWER';
    const route = VALID_DB_ROUTES.has(row.route) ? row.route : 'No search';
    const confidence =
      typeof row.answer_confidence === 'number' ? row.answer_confidence : null;

    const telemetry = {
      id: String(row.id),
      query: row.question,
      answer: row.answer || '',
      action,
      route,
      modelMode: null,
      confidence,
      sources,
      probabilities: null,
      responseTimeSec,
      createdAt: row.created_at,
    };

    telemetries.push(telemetry);
    messages.push({
      id: `user_${row.id}`,
      role: 'user',
      content: row.question,
    });
    messages.push({
      id: `assistant_${row.id}`,
      role: 'assistant',
      content: row.answer || '',
      action,
      route,
      confidence,
      sources,
      usedDocuments: sources.length > 0,
      responseTimeSec,
      modelMode: null,
      telemetry,
    });
  }

  return {
    messages,
    queryLogs: telemetries.reverse(),
  };
}

export async function saveMessageRecord({ userId, query, result } = {}) {
  if (!canUseSupabaseStorage(userId) || !result) return null;

  const route = toValidDbRoute(result.route);
  const action = result.action === 'REFUSE' ? 'REFUSE' : 'ANSWER';
  const nSearches =
    route === 'No search' || !route
      ? 0
      : route === 'Multi-step'
        ? Math.max(2, result.sources?.length || 2)
        : 1;
  const answerConfidence =
    typeof result.confidence === 'number' ? result.confidence : null;
  const confident =
    answerConfidence !== null ? action !== 'REFUSE' : null;
  const latencyMs =
    typeof result.responseTimeSec === 'number'
      ? Math.round(result.responseTimeSec * 1000)
      : null;

  const { data, error } = await supabase
    .from('messages')
    .insert({
      user_id: userId,
      question: query,
      answer: result.answer || '',
      route,
      action,
      query_gate: action === 'REFUSE' ? 'refuse' : 'pass',
      n_searches: nSearches,
      answer_confidence: answerConfidence,
      confident,
      sources: Array.isArray(result.sources) ? result.sources : [],
      latency_ms: latencyMs,
    })
    .select()
    .single();

  if (error) {
    throw new Error(error.message || 'Failed to save message to Supabase.');
  }
  return data;
}

export async function clearMessageHistory({ userId } = {}) {
  if (!canUseSupabaseStorage(userId)) return;
  const { error } = await supabase
    .from('messages')
    .delete()
    .eq('user_id', userId);
  if (error) {
    throw new Error(error.message || 'Failed to clear message history.');
  }
}

export async function clearAllUserData({ userId } = {}) {
  localStorage.removeItem(mockDocsKey(userId || 'demo'));
  localStorage.removeItem(previewCacheKey(userId || 'demo'));

  if (!canUseSupabaseStorage(userId)) return;

  const { data: docs } = await supabase
    .from('documents')
    .select('storage_path')
    .eq('user_id', userId);

  const paths = (docs || []).map((d) => d.storage_path).filter(Boolean);
  if (paths.length > 0) {
    await supabase.storage.from('documents').remove(paths);
  }

  await supabase.from('documents').delete().eq('user_id', userId);
  await supabase.from('messages').delete().eq('user_id', userId);
}

export function seedSampleMockData(userId) {
  const sampleDocs = [
    {
      id: 'sample_ml_notes',
      filename: 'ML_Notes_Max_30_Pages.pdf',
      file_type: 'pdf',
      size_bytes: 324000,
      chunks: 79,
      created_at: new Date().toISOString(),
      preview:
        'Logistic Regression and Classification: Despite its name, logistic regression is commonly used for binary classification using the sigmoid function to map outputs between 0 and 1.',
    },
    {
      id: 'sample_notes_txt',
      filename: 'adaptive_rag_notes.txt',
      file_type: 'txt',
      size_bytes: 4200,
      chunks: 6,
      created_at: new Date().toISOString(),
      preview:
        'Adaptive RAG routes queries across No search (direct LLM), Single-step retrieval, and Multi-step iterative retrieval, returning REFUSE when confidence is below threshold.',
    },
  ];
  writeMockDocs(userId, sampleDocs);
  return sampleDocs;
}
