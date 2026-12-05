import {
  Activity,
  ArrowRight,
  Clock,
  FileText,
  Gauge,
  MessageSquare,
  Sparkles,
} from 'lucide-react';

function getRouteBadgeClass(route, action) {
  if (action === 'REFUSE') return 'badge badge-refuse';
  if (route === 'Multi-step') return 'badge badge-multi';
  if (route === 'Single') return 'badge badge-single';
  return 'badge badge-nosearch';
}

export default function OverviewTab({
  documents,
  queryLogs,
  latestResult,
  onNavigateTab,
  onInspectQuery,
  onPreviewChunk,
}) {
  const totalQuestions = queryLogs.length;
  const timedQueries = queryLogs.filter((q) => typeof q.responseTimeSec === 'number');
  const avgTime =
    timedQueries.length > 0
      ? (
          timedQueries.reduce((sum, q) => sum + q.responseTimeSec, 0) /
          timedQueries.length
        ).toFixed(2)
      : '—';

  const confidenceEntries = queryLogs.filter(
    (q) => typeof q.confidence === 'number'
  );
  const avgConf =
    confidenceEntries.length > 0
      ? Math.round(
          (confidenceEntries.reduce((sum, q) => sum + q.confidence, 0) /
            confidenceEntries.length) *
            100
        )
      : 0;

  const latest = latestResult || queryLogs[0] || null;
  const latestConfPct =
    latest && typeof latest.confidence === 'number'
      ? Math.round(latest.confidence * 100)
      : null;

  return (
    <>
      <div className="kpi-grid-4">
        <button
          type="button"
          className="kpi-card"
          onClick={() => onNavigateTab('documents')}
          title="Open Documents"
        >
          <span className="kpi-icon purple">
            <FileText size={19} />
          </span>
          <div>
            <div className="kpi-value">{documents.length}</div>
            <div className="kpi-label">Documents</div>
          </div>
        </button>

        <button
          type="button"
          className="kpi-card"
          onClick={() => onNavigateTab('query')}
          title="Open Query Chat"
        >
          <span className="kpi-icon cyan">
            <MessageSquare size={19} />
          </span>
          <div>
            <div className="kpi-value">{totalQuestions}</div>
            <div className="kpi-label">Questions Asked</div>
          </div>
        </button>

        <button
          type="button"
          className="kpi-card"
          onClick={() => onNavigateTab('results')}
          title="Open Results"
        >
          <span className="kpi-icon amber">
            <Clock size={19} />
          </span>
          <div>
            <div className="kpi-value">{avgTime} s</div>
            <div className="kpi-label">Avg. Response Time</div>
          </div>
        </button>

        <button
          type="button"
          className="kpi-card"
          onClick={() => onNavigateTab('results')}
          title="Open Results"
        >
          <span className="kpi-icon green">
            <Gauge size={19} />
          </span>
          <div>
            <div className="kpi-value">
              {confidenceEntries.length > 0 ? `${avgConf}%` : '—'}
            </div>
            <div className="kpi-label">Avg. Confidence</div>
          </div>
        </button>
      </div>

      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">
            <Activity size={16} />
            Latest Query Details
          </h2>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigateTab('query')}
            >
              Ask a Question
            </button>
            {latest && (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => onInspectQuery(latest)}
              >
                Open Results
                <ArrowRight size={13} />
              </button>
            )}
          </div>
        </div>

        {!latest ? (
          <div className="alert alert-info">
            <span>
              No queries run yet. Upload a document in <strong>Documents</strong>{' '}
              or ask directly in <strong>Query</strong> to see live routing,
              confidence, and retrieved chunks here.
            </span>
          </div>
        ) : (
          <div className="grid-3">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 10,
                }}
              >
                <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                  Query:
                </span>
                <span className="badge badge-purple" style={{ maxWidth: 220 }}>
                  <span
                    style={{
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {latest.query}
                  </span>
                </span>
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                }}
              >
                <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                  Router Action:
                </span>
                <span className={getRouteBadgeClass(latest.route, 'ANSWER')}>
                  {latest.route}
                </span>
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                }}
              >
                <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
                  REFUSE Status:
                </span>
                <span
                  className={`badge ${
                    latest.action === 'REFUSE' ? 'badge-refuse' : 'badge-answered'
                  }`}
                >
                  {latest.action === 'REFUSE' ? 'REFUSE' : 'ANSWERED'}
                </span>
              </div>

              <div>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    marginBottom: 6,
                    fontSize: 13,
                  }}
                >
                  <span style={{ color: 'var(--text-muted)' }}>
                    Answer Confidence:
                  </span>
                  <strong>
                    {latestConfPct !== null ? `${latestConfPct}%` : '—'}
                  </strong>
                </div>
                {latestConfPct !== null && (
                  <div className="prob-track">
                    <div
                      className={`prob-fill ${
                        latestConfPct >= 50 ? 'green' : 'coral'
                      }`}
                      style={{ width: `${latestConfPct}%` }}
                    />
                  </div>
                )}
              </div>
            </div>

            <div>
              <div
                style={{
                  fontSize: 13,
                  fontWeight: 600,
                  marginBottom: 12,
                }}
              >
                Router Probabilities
              </div>
              <div className="prob-list">
                <div className="prob-row">
                  <span>Single-step</span>
                  <div className="prob-track">
                    <div
                      className="prob-fill cyan"
                      style={{ width: `${latest.probabilities?.single ?? 0}%` }}
                    />
                  </div>
                  <span>{latest.probabilities?.single == null ? '—' : `${latest.probabilities.single}%`}</span>
                </div>
                <div className="prob-row">
                  <span>Multi-step</span>
                  <div className="prob-track">
                    <div
                      className="prob-fill coral"
                      style={{ width: `${latest.probabilities?.multi ?? 0}%` }}
                    />
                  </div>
                  <span>{latest.probabilities?.multi == null ? '—' : `${latest.probabilities.multi}%`}</span>
                </div>
                <div className="prob-row">
                  <span>No search</span>
                  <div className="prob-track">
                    <div
                      className="prob-fill amber"
                      style={{
                        width: `${latest.probabilities?.fallback ?? 0}%`,
                      }}
                    />
                  </div>
                  <span>{latest.probabilities?.fallback == null ? '—' : `${latest.probabilities.fallback}%`}</span>
                </div>
              </div>
            </div>

            <div>
              <div
                style={{
                  fontSize: 13,
                  fontWeight: 600,
                  marginBottom: 10,
                }}
              >
                Retrieved Chunks ({latest.sources?.length || 0})
              </div>
              {!latest.sources || latest.sources.length === 0 ? (
                <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
                  No retrieved chunks (Direct LLM or Refused).
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {latest.sources.map((src, idx) => (
                    <div key={idx} className="chunk-row">
                      <div style={{ minWidth: 0, fontSize: 12.5 }}>
                        <strong
                          style={{
                            display: 'block',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {idx + 1}. {src.filename}
                        </strong>
                        <span style={{ color: 'var(--text-muted)' }}>
                          {src.page != null ? `Page ${src.page}` : 'Excerpt'}
                        </span>
                      </div>
                      <div style={{ display: 'flex', gap: 6, flexShrink: 0 }}>
                        {src.score != null && (
                          <span className="badge-score">
                            Score: {src.score}
                          </span>
                        )}
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => onPreviewChunk(src)}
                        >
                          View
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </section>

      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">
            <Sparkles size={16} />
            Recent Queries
          </h2>
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Click any query to view in Results
          </span>
        </div>

        {queryLogs.length === 0 ? (
          <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
            Your query history will appear here.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {queryLogs.slice(0, 6).map((item) => (
              <button
                key={item.id}
                type="button"
                className="recent-row"
                onClick={() => onInspectQuery(item)}
              >
                <span style={{ fontSize: 13.5 }}>{item.query}</span>
                <span className={getRouteBadgeClass(item.route, item.action)}>
                  {item.action === 'REFUSE' ? 'REFUSE' : item.route}
                </span>
              </button>
            ))}
          </div>
        )}
      </section>
    </>
  );
}
