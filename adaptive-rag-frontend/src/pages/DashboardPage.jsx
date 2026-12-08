import { Database, Menu, Moon, Sun, X } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  clearAllUserData,
  clearMessageHistory,
  deleteDocument,
  fetchDocuments,
  fetchMessageHistory,
  getRuntimeSettings,
  saveMessageRecord,
  seedSampleMockData,
  sendChatQuery,
  uploadDocument,
  uploadTextDocument,
} from '../api';
import WorkspaceSidebar from '../components/WorkspaceSidebar';
import AboutTab from '../components/tabs/AboutTab';
import DocumentsTab from '../components/tabs/DocumentsTab';
import OverviewTab from '../components/tabs/OverviewTab';
import QueryTab from '../components/tabs/QueryTab';
import ResultsTab from '../components/tabs/ResultsTab';
import SettingsTab from '../components/tabs/SettingsTab';
import { MENTOR_DEMO_SCENARIOS } from '../demoScenarios';
import { useAuth } from '../context/AuthContext';
import { useTheme } from '../context/ThemeContext';

const TAB_META = {
  dashboard: {
    title: 'Adaptive RAG Dashboard',
    subtitle: 'Monitor your question processing, router decisions and performance',
  },
  documents: {
    title: 'Documents',
    subtitle: 'Upload PDF, TXT, or MD files — automatically opens Query when ready',
  },
  query: {
    title: 'Query',
    subtitle: 'Chat with your documents or ask general questions via direct LLM',
  },
  results: {
    title: 'Results',
    subtitle: 'Inspect router probabilities, confidence score, and retrieved chunks',
  },
  settings: {
    title: 'Settings',
    subtitle: 'Backend connection and display options',
  },
  about: {
    title: 'About',
    subtitle: 'Retrix: adaptive RAG with confidence-calibrated routing',
  },
};

export default function DashboardPage() {
  const { user, accessToken, signOut } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState('dashboard');
  const [sidebarOpenMobile, setSidebarOpenMobile] = useState(false);

  const [runtimeSettings, setRuntimeSettings] = useState(getRuntimeSettings);
  const [documents, setDocuments] = useState([]);
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [docError, setDocError] = useState('');

  const [messages, setMessages] = useState([]);
  const [queryLogs, setQueryLogs] = useState([]);
  const [selectedResult, setSelectedResult] = useState(null);
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState('');
  const [queryNotice, setQueryNotice] = useState('');
  const [previewItem, setPreviewItem] = useState(null);

  const loadDocuments = useCallback(async () => {
    setLoadingDocs(true);
    setDocError('');
    try {
      const list = await fetchDocuments({
        accessToken,
        userId: user?.id,
      });
      setDocuments(list);
    } catch (err) {
      setDocError(err.message || 'Failed to load documents.');
    } finally {
      setLoadingDocs(false);
    }
  }, [accessToken, user?.id]);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  const loadHistory = useCallback(async () => {
    try {
      const { messages: savedMessages, queryLogs: savedLogs } =
        await fetchMessageHistory({ userId: user?.id });
      setMessages(savedMessages);
      setQueryLogs(savedLogs);
      setSelectedResult(savedLogs[0] || null);
    } catch (err) {
      setChatError(err.message || 'Failed to load chat history.');
    }
  }, [user?.id]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const handleUploadFiles = async (files) => {
    setDocError('');
    setUploading(true);
    try {
      const uploaded = [];
      for (const file of files) {
        const doc = await uploadDocument(file, {
          accessToken,
          userId: user?.id,
        });
        uploaded.push(doc);
      }
      setDocuments((prev) => [...uploaded, ...prev]);
      const names = uploaded.map((d) => d.filename).join(', ');
      setQueryNotice(`Uploaded "${names}". Ask your question below!`);
      setActiveTab('query');
    } catch (err) {
      setDocError(err.message || 'Failed to upload document.');
    } finally {
      setUploading(false);
    }
  };

  const handleAddPastedText = async (docName, content) => {
    setDocError('');
    setUploading(true);
    try {
      const doc = await uploadTextDocument(docName, content, {
        accessToken,
        userId: user?.id,
      });
      setDocuments((prev) => [doc, ...prev]);
      setQueryNotice(`Added "${doc.filename}". Ask your question below!`);
      setActiveTab('query');
      return true;
    } catch (err) {
      setDocError(err.message || 'Failed to add document.');
      return false;
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDocument = async (documentId) => {
    setDocError('');
    setDeletingId(documentId);
    const targetDoc = documents.find((doc) => doc.id === documentId);
    try {
      await deleteDocument(documentId, {
        accessToken,
        userId: user?.id,
        storagePath: targetDoc?.storage_path,
      });
      setDocuments((prev) => prev.filter((doc) => doc.id !== documentId));
    } catch (err) {
      setDocError(err.message || 'Failed to delete document.');
    } finally {
      setDeletingId(null);
    }
  };

  const handleSendQuery = async (queryText) => {
    const query = queryText.trim();
    if (!query || sending) return;

    setChatError('');
    const userMsg = {
      id: `user_${Date.now()}`,
      role: 'user',
      content: query,
    };

    const historyPayload = messages.map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessages((prev) => [...prev, userMsg]);
    setSending(true);

    try {
      const hasDocs = documents.length > 0;
      const res = await sendChatQuery(
        { query, history: historyPayload },
        {
          accessToken,
          userId: user?.id,
          hasDocuments: hasDocs,
          docs: documents,
        }
      );

      let savedRow = null;
      try {
        savedRow = await saveMessageRecord({
          userId: user?.id,
          query,
          result: res,
        });
      } catch (saveErr) {
        setChatError(saveErr.message || 'Answer generated, but failed to save to Supabase.');
      }

      const telemetry = {
        id: savedRow?.id ? String(savedRow.id) : `q_${Date.now()}`,
        query,
        answer: res.answer,
        action: res.action,
        route: res.route,
        modelMode: res.modelMode,
        confidence: res.confidence,
        sources: res.sources,
        probabilities: res.probabilities,
        responseTimeSec: res.responseTimeSec,
      };

      const assistantMsg = {
        id: `assistant_${Date.now()}`,
        role: 'assistant',
        content: res.answer,
        action: res.action,
        route: res.route,
        confidence: telemetry.confidence,
        sources: telemetry.sources,
        usedDocuments: res.sources.length > 0,
        responseTimeSec: res.responseTimeSec,
        modelMode: res.modelMode,
        telemetry,
      };

      setMessages((prev) => [...prev, assistantMsg]);
      setQueryLogs((prev) => [telemetry, ...prev]);
      setSelectedResult(telemetry);
      setActiveTab('results');
    } catch (err) {
      setChatError(err.message || 'Failed to process query.');
    } finally {
      setSending(false);
    }
  };

  const handleInspectQuery = (telemetryItem) => {
    setSelectedResult(telemetryItem);
    setActiveTab('results');
  };

  const handleRunDemoScenario = (scenario) => {
    const id = `demo_${scenario.id}_${Date.now()}`;
    const telemetry = {
      id,
      query: scenario.query,
      answer: scenario.answer,
      action: scenario.action,
      route: scenario.route,
      confidence: scenario.confidence,
      responseTimeSec: scenario.responseTimeSec,
      probabilities: scenario.probabilities,
      sources: scenario.sources,
      modelMode: 'demo',
    };

    setChatError('');
    setMessages((previous) => [
      ...previous,
      { id: `${id}_user`, role: 'user', content: scenario.query },
      {
        id: `${id}_assistant`,
        role: 'assistant',
        content: scenario.answer,
        action: scenario.action,
        route: scenario.route,
        confidence: scenario.confidence,
        responseTimeSec: scenario.responseTimeSec,
        modelMode: 'demo',
        usedDocuments: scenario.sources.length > 0,
        sources: scenario.sources,
        telemetry,
      },
    ]);
    setQueryLogs((previous) => [telemetry, ...previous]);
    setSelectedResult(telemetry);
    setActiveTab('results');
  };

  const handleGoToQueryFromDoc = (doc) => {
    if (doc && doc.filename) {
      setQueryNotice(`Ready to query "${doc.filename}".`);
    }
    setActiveTab('query');
  };

  const handleLoadSampleData = () => {
    const seededDocs = seedSampleMockData(user?.id);
    setDocuments(seededDocs);

    const sampleTelemetry = {
      id: `sample_${Date.now()}`,
      query: 'what is logistic regression ?',
      answer:
        'Logistic Regression and Classification: Despite its name, logistic regression is commonly used for binary classification using the sigmoid function.',
      action: 'ANSWER',
      route: 'Single',
      confidence: 0.96,
      responseTimeSec: 0.5,
      probabilities: { single: 70, multi: 20, fallback: 10 },
      sources: [
        {
          document_id: 'sample_ml_notes',
          filename: 'ML_Notes_Max_30_Pages.pdf',
          page: 28,
          score: 8.168,
          snippet:
            'Logistic Regression and Classification: Despite its name, logistic regression is commonly used for classification.',
        },
        {
          document_id: 'sample_ml_notes',
          filename: 'ML_Notes_Max_30_Pages.pdf',
          page: 3,
          score: 5.735,
          snippet:
            'Linear vs Logistic models: sigmoid maps linear logits to calibrated probabilities.',
        },
      ],
    };

    const sampleRefuse = {
      id: `sample_refuse_${Date.now()}`,
      query: 'When is confidence null?',
      answer: "Sorry, I don't know based on your documents.",
      action: 'REFUSE',
      route: 'Single',
      confidence: 0.18,
      responseTimeSec: 0.7,
      probabilities: { single: 18, multi: 12, fallback: 70 },
      sources: [],
    };

    setQueryLogs([sampleTelemetry, sampleRefuse]);
    setSelectedResult(sampleTelemetry);
    setMessages([
      { id: 'su_1', role: 'user', content: sampleTelemetry.query },
      {
        id: 'sa_1',
        role: 'assistant',
        content: sampleTelemetry.answer,
        action: sampleTelemetry.action,
        route: sampleTelemetry.route,
        confidence: sampleTelemetry.confidence,
        sources: sampleTelemetry.sources,
        usedDocuments: true,
        telemetry: sampleTelemetry,
      },
    ]);
  };

  const handleSignOut = async () => {
    await signOut();
    navigate('/login', { replace: true });
  };

  const meta = TAB_META[activeTab] || TAB_META.dashboard;
  const avatarChar =
    runtimeSettings.avatarLetter ||
    (user?.email ? user.email[0].toUpperCase() : 'U');

  return (
    <div className="workspace-shell">
      <WorkspaceSidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        docCount={documents.length}
        isMockMode={runtimeSettings.useMock}
        userEmail={user?.email}
        onSignOut={handleSignOut}
        isOpenMobile={sidebarOpenMobile}
        onCloseMobile={() => setSidebarOpenMobile(false)}
      />

      <main className="ws-main">
        <header className="ws-topbar">
          <div className="ws-title-wrap">
            <button
              type="button"
              className="btn btn-secondary btn-sm mobile-menu-btn"
              onClick={() => setSidebarOpenMobile(true)}
              aria-label="Open menu"
            >
              <Menu size={16} />
            </button>
            <div>
              <h1 className="ws-page-title">{meta.title}</h1>
              <p className="ws-page-subtitle">{meta.subtitle}</p>
            </div>
          </div>

          <div className="ws-topbar-actions">
            {runtimeSettings.useMock && (
              <button
                type="button"
                className="btn-pill"
                onClick={handleLoadSampleData}
                title="Load sample documents and queries"
              >
                <Database size={13} />
                <span>Sample data</span>
              </button>
            )}

            <button
              type="button"
              className="btn-pill"
              onClick={toggleTheme}
              title="Toggle Light / Dark Mode"
            >
              {theme === 'dark' ? <Sun size={14} /> : <Moon size={14} />}
              <span>{theme === 'dark' ? 'Light Mode' : 'Dark Mode'}</span>
            </button>

            <span className="avatar-circle" title={user?.email || 'User'}>
              {avatarChar}
            </span>
          </div>
        </header>

        <div className="ws-scroll">
          <div className="ws-content">
            {activeTab === 'dashboard' && (
              <OverviewTab
                documents={documents}
                queryLogs={queryLogs}
                latestResult={selectedResult}
                onNavigateTab={setActiveTab}
                onInspectQuery={handleInspectQuery}
                onPreviewChunk={(src) =>
                  setPreviewItem({
                    title: src.filename,
                    subtitle: src.page != null ? `Page ${src.page}` : 'Chunk',
                    body: src.snippet,
                  })
                }
              />
            )}

            {activeTab === 'documents' && (
              <DocumentsTab
                documents={documents}
                loadingDocs={loadingDocs}
                uploading={uploading}
                deletingId={deletingId}
                docError={docError}
                onClearDocError={() => setDocError('')}
                onUploadFiles={handleUploadFiles}
                onAddPastedText={handleAddPastedText}
                onDeleteDocument={handleDeleteDocument}
                onViewDocument={(doc) =>
                  setPreviewItem({
                    title: doc.filename,
                    subtitle: `${(doc.file_type || 'doc').toUpperCase()} · ${
                      doc.chunks ?? 1
                    } chunks`,
                    body: doc.preview || 'No text preview available.',
                  })
                }
                onGoToQuery={handleGoToQueryFromDoc}
              />
            )}

            {activeTab === 'query' && (
              <QueryTab
                documents={documents}
                messages={messages}
                isMockMode={runtimeSettings.useMock}
                demoScenarios={MENTOR_DEMO_SCENARIOS}
                onRunDemoScenario={handleRunDemoScenario}
                sending={sending}
                chatError={chatError}
                notice={queryNotice}
                onDismissNotice={() => setQueryNotice('')}
                onClearChatError={() => setChatError('')}
                onSendQuery={handleSendQuery}
                onNewChat={() => {
                  setMessages([]);
                  setChatError('');
                }}
                latestResult={selectedResult}
                queryLogs={queryLogs}
                onInspectQuery={handleInspectQuery}
                onPreviewChunk={(src) =>
                  setPreviewItem({
                    title: src.filename,
                    subtitle: src.page != null ? `Page ${src.page}` : 'Chunk',
                    body: src.snippet,
                  })
                }
                onNavigateTab={setActiveTab}
              />
            )}

            {activeTab === 'results' && (
              <ResultsTab
                selectedResult={selectedResult}
                queryLogs={queryLogs}
                onNavigateTab={setActiveTab}
                onPreviewChunk={(src) =>
                  setPreviewItem({
                    title: src.filename,
                    subtitle: src.page != null ? `Page ${src.page}` : 'Chunk',
                    body: src.snippet,
                  })
                }
              />
            )}

            {activeTab === 'settings' && (
              <SettingsTab
                accessToken={accessToken}
                onSettingsChanged={(next) => setRuntimeSettings(next)}
                onClearHistory={async () => {
                  try {
                    await clearMessageHistory({ userId: user?.id });
                    setMessages([]);
                    setQueryLogs([]);
                    setSelectedResult(null);
                  } catch (err) {
                    setChatError(err.message || 'Failed to clear history.');
                  }
                }}
                onResetAll={async () => {
                  try {
                    await clearAllUserData({ userId: user?.id, accessToken });
                    setMessages([]);
                    setQueryLogs([]);
                    setSelectedResult(null);
                    loadDocuments();
                  } catch (err) {
                    setDocError(err.message || 'Failed to reset workspace data.');
                  }
                }}
              />
            )}

            {activeTab === 'about' && <AboutTab />}
          </div>
        </div>
      </main>

      {previewItem && (
        <div
          className="modal-backdrop"
          onClick={() => setPreviewItem(null)}
          role="dialog"
          aria-modal="true"
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="panel-header">
              <div>
                <h3 style={{ margin: 0, fontSize: 16 }}>{previewItem.title}</h3>
                <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  {previewItem.subtitle}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setPreviewItem(null)}
              >
                <X size={14} />
              </button>
            </div>
            <div
              style={{
                fontSize: 13.5,
                lineHeight: 1.6,
                whiteSpace: 'pre-wrap',
                color: 'var(--text-secondary)',
              }}
            >
              {previewItem.body}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
