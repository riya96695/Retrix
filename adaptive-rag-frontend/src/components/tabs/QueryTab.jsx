import {
  AlertCircle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  FileText,
  GitBranch,
  Loader2,
  Plus,
  SendHorizontal,
  Upload,
  X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { REFUSAL_DOCS_MESSAGE, REFUSAL_NO_DOCS_MESSAGE } from '../../api';

function getConfidenceBadge(confidence) {
  if (confidence === null || confidence === undefined) return null;
  const pct = Math.round(confidence <= 1 ? confidence * 100 : confidence);
  if (pct >= 75) return { text: `High confidence · ${pct}%`, cls: 'badge-answered' };
  if (pct >= 45) return { text: `Medium confidence · ${pct}%`, cls: 'badge-score' };
  return { text: `Low confidence · ${pct}%`, cls: 'badge-refuse' };
}

function getRouteBadgeClass(route, action) {
  if (action === 'REFUSE') return 'badge badge-refuse';
  if (route === 'Multi-step') return 'badge badge-multi';
  if (route === 'Single') return 'badge badge-single';
  return 'badge badge-nosearch';
}

export default function QueryTab({
  documents,
  messages,
  isMockMode,
  demoScenarios,
  sending,
  chatError,
  notice,
  onDismissNotice,
  onClearChatError,
  onSendQuery,
  onRunDemoScenario,
  onNewChat,
  latestResult,
  queryLogs,
  onInspectQuery,
  onPreviewChunk,
  onNavigateTab,
}) {
  const [input, setInput] = useState('');
  const [openSources, setOpenSources] = useState({});
  const scrollRef = useRef(null);
  const textareaRef = useRef(null);

  const hasDocuments = documents.length > 0;
  const totalChunks = documents.reduce((acc, d) => acc + (d.chunks ?? 1), 0);

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, sending]);

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!input.trim() || sending) return;
    onSendQuery(input.trim());
    setInput('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const starterPrompts = hasDocuments
    ? [
        'What is logistic regression?',
        'Summarize the key points from my uploaded documents.',
        'Compare the main concepts across my files.',
        'What is the weather tomorrow? (tests REFUSE)',
      ]
    : [
        'What is logistic regression?',
        'Explain how Adaptive RAG routing works.',
        'How does Supabase JWT auth protect user documents?',
        'What is my bank balance today? (tests unavailable info refusal)',
      ];

  const activeTelemetry = latestResult || queryLogs[0] || null;

  return (
    <div className="query-layout">
      <section className="panel-card chat-panel">
        <div className="panel-header" style={{ marginBottom: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span
              className={`badge ${
                hasDocuments ? 'badge-single' : 'badge-nosearch'
              }`}
            >
              {hasDocuments
                ? `${documents.length} docs · ${totalChunks} chunks`
                : isMockMode
                  ? 'No docs · Mock Mode'
                  : 'No docs · Direct LLM'}
            </span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigateTab('documents')}
            >
              <Upload size={13} />
              <span>Upload</span>
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={onNewChat}
              disabled={messages.length === 0 || sending}
            >
              <Plus size={13} />
              <span>New chat</span>
            </button>
          </div>
        </div>

        {notice && (
          <div className="alert alert-success" style={{ marginBottom: 12 }}>
            <span>{notice}</span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onDismissNotice}
            >
              <X size={14} />
            </button>
          </div>
        )}

        {isMockMode && demoScenarios?.length > 0 && (
          <section className="panel-card" style={{ marginBottom: 12, padding: 14 }}>
            <div style={{ marginBottom: 10 }}>
              <strong style={{ fontSize: 13.5 }}>Mentor demo · 5 sample questions</strong>
              <div style={{ color: 'var(--text-muted)', fontSize: 11.5, marginTop: 3 }}>
                Simulated answers and metrics for showing the frontend flow. Demo runs are not saved to the database.
              </div>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 8 }}>
              {demoScenarios.map((scenario) => (
                <button
                  key={scenario.id}
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onRunDemoScenario(scenario)}
                  disabled={sending}
                  style={{ minHeight: 42, justifyContent: 'flex-start', textAlign: 'left' }}
                >
                  {scenario.label}
                </button>
              ))}
            </div>
          </section>
        )}

        <div className="chat-messages">
          {messages.length === 0 ? (
            <div style={{ margin: 'auto 0', padding: '16px 4px' }}>
              <h3 style={{ margin: '0 0 6px', fontSize: 18 }}>
                {hasDocuments
                  ? 'Ask about your knowledge base'
                  : 'Ask anything — no PDF upload required'}
              </h3>
              <p
                style={{
                  margin: '0 0 14px',
                  fontSize: 13.5,
                  color: 'var(--text-secondary)',
                }}
              >
                {hasDocuments
                  ? isMockMode
                    ? 'Mock mode retrieves relevant text from your uploaded files. It is not an LLM; unsupported questions trigger REFUSE.'
                    : 'Answers come from your uploaded files with sources, confidence badge, and route label. Missing facts trigger REFUSE.'
                  : isMockMode
                    ? 'Mock mode has no LLM. Turn it off in Settings and start the Retrix backend to ask questions without uploading a document.'
                    : 'Without documents, Retrix sends your question directly to its language model.'}
              </p>

              <div className="prompt-grid">
                {starterPrompts.map((p) => (
                  <button
                    key={p}
                    type="button"
                    className="prompt-btn"
                    onClick={() => onSendQuery(p)}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => {
              if (msg.role === 'user') {
                return (
                  <div key={msg.id} className="msg-user">
                    {msg.content}
                  </div>
                );
              }

              const isRefusal = msg.action === 'REFUSE';
              const hasSources =
                Array.isArray(msg.sources) && msg.sources.length > 0;
              const conf = getConfidenceBadge(msg.confidence);
              const isExpanded = openSources[msg.id] ?? true;

              return (
                <div key={msg.id} className="msg-assistant">
                  {isRefusal ? (
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 8,
                        color: 'var(--red)',
                        fontSize: 13.5,
                      }}
                    >
                      <AlertCircle size={16} />
                      <span>
                        {msg.content ||
                          (msg.usedDocuments
                            ? REFUSAL_DOCS_MESSAGE
                            : REFUSAL_NO_DOCS_MESSAGE)}
                      </span>
                    </div>
                  ) : (
                    <div className="msg-assistant-text">{msg.content}</div>
                  )}

                  {hasSources && !isRefusal && (
                    <div
                      style={{
                        borderTop: '1px solid var(--border-color)',
                        paddingTop: 10,
                      }}
                    >
                      <button
                        type="button"
                        onClick={() =>
                          setOpenSources((prev) => ({
                            ...prev,
                            [msg.id]: !isExpanded,
                          }))
                        }
                        style={{
                          width: '100%',
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          background: 'none',
                          border: 'none',
                          padding: 0,
                          color: 'var(--text-muted)',
                          cursor: 'pointer',
                          fontSize: 12,
                          fontWeight: 600,
                        }}
                      >
                        <span>Sources ({msg.sources.length})</span>
                        {isExpanded ? (
                          <ChevronUp size={14} />
                        ) : (
                          <ChevronDown size={14} />
                        )}
                      </button>

                      {isExpanded && (
                        <div
                          style={{
                            marginTop: 8,
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 6,
                          }}
                        >
                          {msg.sources.map((src, i) => (
                            <div key={i} className="chunk-row">
                              <div style={{ minWidth: 0, fontSize: 12 }}>
                                <div
                                  style={{
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: 6,
                                    fontWeight: 600,
                                  }}
                                >
                                  <FileText size={12} />
                                  <span>{src.filename}</span>
                                  {src.page != null && (
                                    <span style={{ color: 'var(--text-muted)' }}>
                                      p. {src.page}
                                    </span>
                                  )}
                                </div>
                                {src.snippet && (
                                  <div
                                    style={{
                                      color: 'var(--text-secondary)',
                                      marginTop: 3,
                                    }}
                                  >
                                    {src.snippet}
                                  </div>
                                )}
                              </div>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                onClick={() => onPreviewChunk(src)}
                              >
                                View
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="msg-meta">
                    {conf && <span className={`badge ${conf.cls}`}>{conf.text}</span>}
                    {msg.route && (
                      <span className="route-label">Route: {msg.route}</span>
                    )}
                    {msg.modelMode === 'mock' && (
                      <span className="route-label">Mock LLM</span>
                    )}
                    {msg.modelMode === 'demo' && (
                      <span className="route-label">Demo simulation</span>
                    )}
                    {msg.responseTimeSec != null && (
                      <span className="route-label">
                        Response time: {Number(msg.responseTimeSec).toFixed(2)} s
                      </span>
                    )}
                    {msg.telemetry && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => onInspectQuery(msg.telemetry)}
                        style={{ marginLeft: 'auto', fontSize: 11.5 }}
                      >
                        View in Results
                        <ArrowRight size={12} />
                      </button>
                    )}
                  </div>
                </div>
              );
            })
          )}

          {sending && (
            <div
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 8,
                color: 'var(--text-muted)',
                fontSize: 13.5,
              }}
            >
              <Loader2 size={15} className="spin" />
              <span>Routing & generating answer...</span>
            </div>
          )}

          {chatError && (
            <div className="alert alert-error">
              <span>{chatError}</span>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={onClearChatError}
              >
                <X size={14} />
              </button>
            </div>
          )}

          <div ref={scrollRef} />
        </div>

        <form className="composer-bar" onSubmit={handleSubmit}>
          <textarea
            ref={textareaRef}
            rows={1}
            className="composer-textarea"
            placeholder={
              hasDocuments
                ? 'Ask about your knowledge base...'
                : 'Ask a question (direct LLM mode)...'
            }
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              e.target.style.height = 'auto';
              e.target.style.height = `${Math.min(
                e.target.scrollHeight,
                130
              )}px`;
            }}
            onKeyDown={handleKeyDown}
            disabled={sending}
          />
          <button
            type="submit"
            className="btn btn-primary btn-sm"
            disabled={!input.trim() || sending}
          >
            {sending ? (
              <Loader2 size={14} className="spin" />
            ) : (
              <>
                <span>Ask</span>
                <SendHorizontal size={13} />
              </>
            )}
          </button>
        </form>
      </section>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
        <section className="panel-card">
          <div className="panel-header">
            <h3 className="panel-title">
              <GitBranch size={15} />
              Router Decision
            </h3>
            {activeTelemetry && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onInspectQuery(activeTelemetry)}
              >
                Full Results
                <ArrowRight size={12} />
              </button>
            )}
          </div>

          {!activeTelemetry ? (
            <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
              Send a query to see router probabilities and confidence.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="prob-list">
                <div className="prob-row">
                  <span>Single-step</span>
                  <div className="prob-track">
                    <div
                      className="prob-fill cyan"
                      style={{
                        width: `${activeTelemetry.probabilities?.single ?? 0}%`,
                      }}
                    />
                  </div>
                  <span>{activeTelemetry.probabilities?.single == null ? '—' : `${activeTelemetry.probabilities.single}%`}</span>
                </div>
                <div className="prob-row">
                  <span>Multi-step</span>
                  <div className="prob-track">
                    <div
                      className="prob-fill coral"
                      style={{
                        width: `${activeTelemetry.probabilities?.multi ?? 0}%`,
                      }}
                    />
                  </div>
                  <span>{activeTelemetry.probabilities?.multi == null ? '—' : `${activeTelemetry.probabilities.multi}%`}</span>
                </div>
                <div className="prob-row">
                  <span>No search</span>
                  <div className="prob-track">
                    <div
                      className="prob-fill amber"
                      style={{
                        width: `${
                          activeTelemetry.probabilities?.fallback ?? 0
                        }%`,
                      }}
                    />
                  </div>
                  <span>{activeTelemetry.probabilities?.fallback == null ? '—' : `${activeTelemetry.probabilities.fallback}%`}</span>
                </div>
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  paddingTop: 8,
                  borderTop: '1px solid var(--border-color)',
                  fontSize: 12.5,
                }}
              >
                <span style={{ color: 'var(--text-muted)' }}>Route / Status</span>
                <span
                  className={getRouteBadgeClass(
                    activeTelemetry.route,
                    activeTelemetry.action
                  )}
                >
                  {activeTelemetry.action === 'REFUSE'
                    ? 'REFUSE'
                    : activeTelemetry.route}
                </span>
              </div>
            </div>
          )}
        </section>

        <section className="panel-card">
          <div className="panel-header">
            <h3 className="panel-title">Recent Queries</h3>
          </div>
          {queryLogs.length === 0 ? (
            <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
              No queries yet.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {queryLogs.slice(0, 4).map((q) => (
                <button
                  key={q.id}
                  type="button"
                  className="recent-row"
                  onClick={() => onInspectQuery(q)}
                >
                  <span
                    style={{
                      fontSize: 12.5,
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {q.query}
                  </span>
                  <span className={getRouteBadgeClass(q.route, q.action)}>
                    {q.action === 'REFUSE' ? 'REFUSE' : q.route}
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
