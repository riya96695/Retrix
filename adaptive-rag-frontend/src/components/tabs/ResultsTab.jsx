import {
  ArrowLeft,
  CheckCircle2,
  Clock,
  FileText,
  GitBranch,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';

export default function ResultsTab({
  selectedResult,
  queryLogs,
  onNavigateTab,
  onPreviewChunk,
}) {
  const result = selectedResult || queryLogs[0] || null;

  const noSearchCount = queryLogs.filter((q) => q.route === 'No search').length;
  const singleCount = queryLogs.filter((q) => q.route === 'Single').length;
  const multiCount = queryLogs.filter((q) => q.route === 'Multi-step').length;
  const totalSession = Math.max(1, queryLogs.length);

  if (!result) {
    return (
      <section className="panel-card">
        <div className="alert alert-info">
          <span>
            No query results to inspect yet. Ask a question in the{' '}
            <strong>Query</strong> tab first.
          </span>
        </div>
        <div style={{ marginTop: 14 }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onNavigateTab('query')}
          >
            Go to Query
          </button>
        </div>
      </section>
    );
  }

  const confPct =
    typeof result.confidence === 'number'
      ? `${Math.round(result.confidence * 100)}%`
      : 'N/A';

  const isRefused = result.action === 'REFUSE';

  return (
    <>
      <section className="panel-card">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
            marginBottom: 18,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <span
              className={`kpi-icon ${isRefused ? 'red' : 'green'}`}
              style={{ borderRadius: '50%' }}
            >
              {isRefused ? <ShieldAlert size={20} /> : <CheckCircle2 size={20} />}
            </span>
            <div>
              <strong style={{ fontSize: 15.5 }}>
                {isRefused
                  ? 'Query Refused (Insufficient Evidence)'
                  : 'Query Processed Successfully!'}
              </strong>
              <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
                Detailed router breakdown, confidence, and retrieved chunks.
              </div>
            </div>
          </div>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onNavigateTab('query')}
          >
            <ArrowLeft size={13} />
            <span>Back to Query</span>
          </button>
        </div>

        {result.modelMode === 'demo' && (
          <div className="alert alert-info" style={{ marginBottom: 14 }}>
            Mentor demo simulation: the answer, confidence, probability, and response time below are curated sample values, not live model output.
          </div>
        )}

        <div className="kpi-grid-5">
          <div className="kpi-card" style={{ cursor: 'default' }}>
            <span className="kpi-icon purple">
              <GitBranch size={17} />
            </span>
            <div>
              <div className="kpi-label">Router Action</div>
              <div style={{ marginTop: 4 }}>
                <span
                  className={`badge ${
                    isRefused
                      ? 'badge-refuse'
                      : result.route === 'Multi-step'
                        ? 'badge-multi'
                        : result.route === 'Single'
                          ? 'badge-single'
                          : 'badge-nosearch'
                  }`}
                >
                  {result.route}
                </span>
              </div>
            </div>
          </div>

          <div className="kpi-card" style={{ cursor: 'default' }}>
            <span className={`kpi-icon ${isRefused ? 'red' : 'green'}`}>
              <ShieldCheck size={17} />
            </span>
            <div>
              <div className="kpi-label">REFUSE Status</div>
              <div style={{ marginTop: 4 }}>
                <span
                  className={`badge ${
                    isRefused ? 'badge-refuse' : 'badge-answered'
                  }`}
                >
                  {isRefused ? 'REFUSE' : 'ANSWERED'}
                </span>
              </div>
            </div>
          </div>

          <div className="kpi-card" style={{ cursor: 'default' }}>
            <span className="kpi-icon green">
              <CheckCircle2 size={17} />
            </span>
            <div>
              <div className="kpi-label">Answer Confidence</div>
              <div className="kpi-value">{confPct}</div>
            </div>
          </div>

          <div className="kpi-card" style={{ cursor: 'default' }}>
            <span className="kpi-icon amber">
              <Clock size={17} />
            </span>
            <div>
              <div className="kpi-label">Response Time</div>
              <div className="kpi-value">
                {result.responseTimeSec == null
                  ? '—'
                  : `${Number(result.responseTimeSec).toFixed(2)} s`}
              </div>
            </div>
          </div>

          <div className="kpi-card" style={{ cursor: 'default' }}>
            <span className="kpi-icon purple">
              <FileText size={17} />
            </span>
            <div>
              <div className="kpi-label">Retrieved Chunks</div>
              <div className="kpi-value">{result.sources?.length || 0}</div>
            </div>
          </div>
        </div>
      </section>

      <div className="grid-3">
        <section className="panel-card">
          <h3 className="panel-title" style={{ marginBottom: 14 }}>
            Query Details
          </h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Query</div>
              <div style={{ fontSize: 13.5, fontWeight: 500, marginTop: 2 }}>
                {result.query}
              </div>
            </div>
            <div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Generated Response
              </div>
              <div
                style={{
                  fontSize: 13,
                  color: 'var(--text-secondary)',
                  marginTop: 4,
                  whiteSpace: 'pre-wrap',
                }}
              >
                {result.answer}
              </div>
            </div>
          </div>
        </section>

        <section className="panel-card">
          <h3 className="panel-title" style={{ marginBottom: 14 }}>
            Probabilities
          </h3>
          <div className="prob-list">
            <div className="prob-row">
              <span>Single-step</span>
              <div className="prob-track">
                <div
                  className="prob-fill cyan"
                    style={{ width: `${result.probabilities?.single ?? 0}%` }}
                />
              </div>
                <span>{result.probabilities?.single == null ? '—' : `${result.probabilities.single}%`}</span>
            </div>
            <div className="prob-row">
              <span>Multi-step</span>
              <div className="prob-track">
                <div
                  className="prob-fill coral"
                    style={{ width: `${result.probabilities?.multi ?? 0}%` }}
                />
              </div>
                <span>{result.probabilities?.multi == null ? '—' : `${result.probabilities.multi}%`}</span>
            </div>
            <div className="prob-row">
                <span>No search</span>
              <div className="prob-track">
                <div
                  className="prob-fill amber"
                    style={{ width: `${result.probabilities?.fallback ?? 0}%` }}
                />
              </div>
                <span>{result.probabilities?.fallback == null ? '—' : `${result.probabilities.fallback}%`}</span>
            </div>
          </div>
        </section>

        <section className="panel-card">
          <h3 className="panel-title" style={{ marginBottom: 14 }}>
            Retrieved Chunks
          </h3>
          {!result.sources || result.sources.length === 0 ? (
            <div style={{ fontSize: 13, color: 'var(--text-muted)' }}>
              No document chunks were used for this response.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {result.sources.map((src, idx) => (
                <div key={idx} className="chunk-row">
                  <div style={{ minWidth: 0, fontSize: 12.5 }}>
                    <strong style={{ display: 'block' }}>
                      {idx + 1}. {src.filename}
                    </strong>
                    <span style={{ color: 'var(--text-muted)' }}>
                      {src.page != null ? `Page ${src.page}` : 'Snippet'}
                    </span>
                    {src.score != null && (
                      <span
                        className="badge-score"
                        style={{ marginLeft: 8 }}
                      >
                        Score: {src.score}
                      </span>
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
        </section>
      </div>

      <section className="panel-card">
        <div className="panel-header">
          <h3 className="panel-title">Session Route Distribution & Benchmark</h3>
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Live session queries ({queryLogs.length}) vs baseline calibration
          </span>
        </div>

        <div className="grid-2">
          <div className="prob-list">
            <strong style={{ fontSize: 13 }}>Session Label Distribution</strong>
            <div className="prob-row">
              <span>No search</span>
              <div className="prob-track">
                <div
                  className="prob-fill green"
                  style={{
                    width: `${Math.round((noSearchCount / totalSession) * 100)}%`,
                  }}
                />
              </div>
              <span>{noSearchCount}</span>
            </div>
            <div className="prob-row">
              <span>Single</span>
              <div className="prob-track">
                <div
                  className="prob-fill cyan"
                  style={{
                    width: `${Math.round((singleCount / totalSession) * 100)}%`,
                  }}
                />
              </div>
              <span>{singleCount}</span>
            </div>
            <div className="prob-row">
              <span>Multi-step</span>
              <div className="prob-track">
                <div
                  className="prob-fill coral"
                  style={{
                    width: `${Math.round((multiCount / totalSession) * 100)}%`,
                  }}
                />
              </div>
              <span>{multiCount}</span>
            </div>
          </div>

          <div className="prob-list">
            <strong style={{ fontSize: 13 }}>
              Router macro-F1 (Reference Calibration)
            </strong>
            <div className="prob-row">
              <span>Query only</span>
              <div className="prob-track">
                <div className="prob-fill green" style={{ width: '40%' }} />
              </div>
              <span>0.396</span>
            </div>
            <div className="prob-row">
              <span>[Query; answer]</span>
              <div className="prob-track">
                <div className="prob-fill coral" style={{ width: '41%' }} />
              </div>
              <span>0.406</span>
            </div>
            <div className="prob-row">
              <span>LLM conf.</span>
              <div className="prob-track">
                <div className="prob-fill purple" style={{ width: '44%' }} />
              </div>
              <span>0.436</span>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
