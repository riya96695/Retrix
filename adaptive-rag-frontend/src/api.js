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
      if (['txt', 'md', 'pdf'].includes(ext) && row.storage_path) {
        try {
          const { data: blob, error } = await supabase.storage
            .from('documents')
            .download(row.storage_path);
          if (!error && blob) {
            const text = await readTextSnippet(blob, ext);
            if (text) writePreviewCache(userId, row.id, text);
            return mapSupabaseDocRow(row, text);
          }
        } catch {
          // Ignore download error for preview hydration
        }
      }

      const fallbackPreview =
        ext === 'pdf'
          ? ''
          : '';
      return mapSupabaseDocRow(row, fallbackPreview);
    })
  );
}

function readMockDocs(userId) {
  try {
    return JSON.parse(localStorage.getItem(mockDocsKey(userId)) || '[]').map((doc) => {
      if (doc.file_type === 'pdf' && doc.preview?.startsWith('PDF text cannot be extracted')) {
        return { ...doc, preview: '', chunks: 0 };
      }
      return doc;
    });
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
  if (ext === 'pdf') {
    const [pdfjsLib, workerModule] = await Promise.all([
      import('pdfjs-dist'),
      import('pdfjs-dist/build/pdf.worker.min.mjs?url'),
    ]);
    pdfjsLib.GlobalWorkerOptions.workerSrc = workerModule.default;
    const pdf = await pdfjsLib.getDocument({ data: await file.arrayBuffer() }).promise;
    const pages = [];
    for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
      const page = await pdf.getPage(pageNumber);
      const content = await page.getTextContent();
      const text = content.items.map((item) => item.str).join(' ').trim();
      if (text) pages.push(`[Page ${pageNumber}] ${text}`);
    }
    return pages.join('\n\n');
  }
  return 'PDF text cannot be extracted in mock mode. Turn off Mock mode and upload through the Retrix backend.';
}

function estimateChunks(sizeBytes, previewText) {
  if (previewText && previewText.length > 0) {
    return Math.max(1, Math.ceil(previewText.length / 260));
  }
  return 0;
}

const COMMON_WORDS = new Set([
  'what', 'when', 'where', 'which', 'who', 'why', 'how', 'does', 'do', 'did',
  'is', 'are', 'was', 'were', 'the', 'a', 'an', 'of', 'in', 'on', 'for', 'to',
  'and', 'or', 'with', 'from', 'my', 'me', 'about', 'please', 'explain', 'tell',
  'describe', 'summarize', 'summary', 'compare', 'between', 'document', 'documents',
  'file', 'uploaded', 'key', 'points', 'this', 'that', 'it',
]);

function terms(text) {
  return String(text || '').toLowerCase().match(/[\p{L}\p{N}]+/gu)?.filter(
    (word) => word.length > 2 && !COMMON_WORDS.has(word)
  ) || [];
}

function splitIntoChunks(doc) {
  const paragraphs = String(doc.preview || '').split(/\n+/).map((p) => p.trim()).filter(Boolean);
  const chunks = [];
  let current = '';
  for (const paragraph of paragraphs) {
    if (current && current.length + paragraph.length > 700) {
      chunks.push(current);
      current = '';
    }
    current = current ? `${current}\n${paragraph}` : paragraph;
  }
  if (current) chunks.push(current);
  return chunks.map((text, index) => ({ doc, text, index }));
}

function extractAnswer(query, chunks) {
  const queryTerms = [...new Set(terms(query))];
  const sentences = chunks.flatMap((chunk) => chunk.text.match(/[^.!?\n]+[.!?]?/g) || [])
    .map((text) => text.trim()).filter((text) => text.length > 20);
  return sentences.map((text) => {
    const sentenceTerms = new Set(terms(text));
    const hits = queryTerms.filter((word) => sentenceTerms.has(word)).length;
    return { text, hits, coverage: queryTerms.length ? hits / queryTerms.length : 0 };
  }).filter((item) => item.hits > 0)
    .sort((a, b) => b.coverage - a.coverage || b.hits - a.hits)
    .slice(0, 4).map((item) => item.text).join(' ');
}

function generateMockRagResponse(query, docs, chunksLimit = 3) {
  const startedAt = performance.now();
  const queryTerms = [...new Set(terms(query))];
  const ranked = (docs || []).flatMap(splitIntoChunks).map((chunk) => {
    const chunkTerms = new Set(terms(chunk.text));
    const hits = queryTerms.filter((word) => chunkTerms.has(word)).length;
    return { ...chunk, hits, coverage: queryTerms.length ? hits / queryTerms.length : 0 };
  }).sort((a, b) => b.coverage - a.coverage || b.hits - a.hits);
  const relevant = ranked.filter((item) => item.hits > 0 && item.coverage >= 0.25)
    .slice(0, Math.max(1, chunksLimit));
  const multiPart = /\b(compare|difference|versus|vs\.?|both|across)\b/i.test(query) ||
    (query.match(/\?/g) || []).length > 1;
  const route = relevant.length ? (multiPart && relevant.length > 1 ? 'Multi-step' : 'Single') : 'No search';
  const probabilities = route === 'Multi-step'
    ? { single: 18, multi: 72, fallback: 10 }
    : route === 'Single'
      ? { single: 76, multi: 14, fallback: 10 }
      : { single: 10, multi: 5, fallback: 85 };
  const responseTimeSec = () => Number(((performance.now() - startedAt) / 1000).toFixed(3));

  if (!docs?.length) return {
    answer: REFUSAL_NO_DOCS_MESSAGE, action: 'REFUSE', route: 'No search', confidence: null,
    sources: [], probabilities, responseTimeSec: responseTimeSec(),
  };
  if (!relevant.length) {
    const hasPdf = docs.some((doc) => doc.file_type === 'pdf' && !doc.preview);
    return {
      answer: hasPdf
        ? 'No searchable PDF text is available. Scanned PDFs need OCR; selectable-text PDFs can be queried after uploading again in Mock mode.'
        : REFUSAL_DOCS_MESSAGE,
      action: 'REFUSE', route: 'No search', confidence: 0, sources: [],
      probabilities: { single: 12, multi: 8, fallback: 80 }, responseTimeSec: responseTimeSec(),
    };
  }
  const answer = extractAnswer(query, relevant);
  if (!answer) return {
    answer: REFUSAL_DOCS_MESSAGE, action: 'REFUSE', route: 'No search', confidence: 0,
    sources: [], probabilities: { single: 12, multi: 8, fallback: 80 }, responseTimeSec: responseTimeSec(),
  };

  const sources = relevant.map((item) => ({
    document_id: item.doc.id, filename: item.doc.filename,
    page: item.text.match(/^\[Page (\d+)\]/)?.[1] ? Number(item.text.match(/^\[Page (\d+)\]/)[1]) : null,
    score: Number(item.coverage.toFixed(3)), snippet: item.text.slice(0, 500),
  }));
  const confidence = Math.min(0.98, Math.max(0.25,
    relevant.reduce((sum, item) => sum + item.coverage, 0) / relevant.length));
  return {
    answer, action: 'ANSWER', route, confidence: Number(confidence.toFixed(2)),
    sources, probabilities, responseTimeSec: responseTimeSec(),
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
        const metadataMessage =
          insertError.message || 'Failed to save document metadata.';
        let cleanupError = null;
        try {
          const { error } = await supabase.storage
            .from('documents')
            .remove([storagePath]);
          cleanupError = error;
        } catch (error) {
          cleanupError = error;
        }
        if (cleanupError) {
          const cleanupMessage =
            cleanupError.message || 'Storage cleanup request failed.';
          throw new Error(
            `${metadataMessage} The uploaded file could not be removed from Storage: ${cleanupMessage}`
          );
        }
        throw new Error(metadataMessage);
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
  { accessToken, userId } = {}
) {
  const { useMock, apiBaseUrl } = getRuntimeSettings();
  if (useMock) {
    if (canUseSupabaseStorage(userId)) {
      const { data: docRow, error: lookupError } = await supabase
        .from('documents')
        .select('*')
        .eq('id', documentId)
        .eq('user_id', userId)
        .maybeSingle();
      if (lookupError) {
        throw new Error(lookupError.message || 'Failed to load document.');
      }

      if (!docRow) {
        removePreviewCache(userId, documentId);
        return { deleted: true, id: documentId };
      }

      const { error: deleteError } = await supabase
        .from('documents')
        .delete()
        .eq('id', documentId)
        .eq('user_id', userId);
      if (deleteError) {
        throw new Error(deleteError.message || 'Failed to delete document.');
      }

      if (docRow.storage_path) {
        let storageError = null;
        try {
          const { error } = await supabase.storage
            .from('documents')
            .remove([docRow.storage_path]);
          storageError = error;
        } catch (error) {
          storageError = error;
        }

        if (storageError) {
          let restoreError = null;
          try {
            const { error } = await supabase
              .from('documents')
              .insert(docRow);
            restoreError = error;
          } catch (error) {
            restoreError = error;
          }

          const storageMessage =
            storageError.message || 'Storage cleanup request failed.';
          if (restoreError) {
            const restoreMessage =
              restoreError.message || 'Database record restoration failed.';
            throw new Error(
              `Failed to remove the document from Storage: ${storageMessage}. The document record could not be restored: ${restoreMessage}.`
            );
          }
          throw new Error(
            `Failed to remove the document from Storage: ${storageMessage}. The document record was restored.`
          );
        }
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
  // The live backend persists each answer; only mock mode writes directly here.
  if (!getRuntimeSettings().useMock) return null;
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

export async function clearAllUserData({ userId, accessToken } = {}) {
  localStorage.removeItem(mockDocsKey(userId || 'demo'));
  localStorage.removeItem(previewCacheKey(userId || 'demo'));

  if (!canUseSupabaseStorage(userId)) return;

  if (!getRuntimeSettings().useMock) {
    const docs = await fetchDocuments({ accessToken, userId });
    for (const doc of docs) {
      await deleteDocument(doc.id, { accessToken, userId });
    }
    await clearMessageHistory({ userId });
    return;
  }

  const { data: docs, error: listError } = await supabase
    .from('documents')
    .select('storage_path')
    .eq('user_id', userId);
  if (listError) {
    throw new Error(listError.message || 'Failed to load documents for reset.');
  }

  const paths = (docs || []).map((d) => d.storage_path).filter(Boolean);
  if (paths.length > 0) {
    const { error: storageError } = await supabase.storage
      .from('documents')
      .remove(paths);
    if (storageError) {
      throw new Error(storageError.message || 'Failed to remove uploaded documents.');
    }
  }

  const { error: documentsError } = await supabase
    .from('documents')
    .delete()
    .eq('user_id', userId);
  if (documentsError) {
    throw new Error(documentsError.message || 'Failed to remove document records.');
  }
  await clearMessageHistory({ userId });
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
