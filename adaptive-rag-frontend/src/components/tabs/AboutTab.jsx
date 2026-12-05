import { GitBranch, Info } from 'lucide-react';

export default function AboutTab() {
  return (
    <div className="grid-2">
      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">
            <Info size={16} />
            Pipeline
          </h2>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div>
            <strong style={{ fontSize: 13.5 }}>1. Query gates</strong>
            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Decide before retrieving whether the query needs document search
              or direct LLM answering.
            </div>
          </div>

          <div>
            <strong style={{ fontSize: 13.5 }}>2. Answer confidence score</strong>
            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Estimates answer reliability and grounds responses in retrieved
              document chunks.
            </div>
          </div>

          <div>
            <strong style={{ fontSize: 13.5 }}>3. Threshold calibration</strong>
            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Conformal calibration prevents hallucinations by triggering REFUSE
              when evidence falls short.
            </div>
          </div>

          <div>
            <strong style={{ fontSize: 13.5 }}>4. Reward-trained router</strong>
            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Routes between No search, Single-step, Multi-step retrieval, or
              REFUSE.
            </div>
          </div>
        </div>
      </section>

      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">
            <GitBranch size={16} />
            Routes
          </h2>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <span className="badge badge-nosearch" style={{ minWidth: 112 }}>
              No search
            </span>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              LLM answers alone when no documents are uploaded (or refuses if
              information is unavailable).
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <span className="badge badge-single" style={{ minWidth: 112 }}>
              Single
            </span>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Single-step retrieval from your uploaded documents.
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <span className="badge badge-multi" style={{ minWidth: 112 }}>
              Multi-step
            </span>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Iterative retrieval across multiple sections or documents.
            </span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
            <span className="badge badge-refuse" style={{ minWidth: 112 }}>
              REFUSE
            </span>
            <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              Confidence too low / answer not found — refuses rather than
              hallucinating.
            </span>
          </div>
        </div>
      </section>
    </div>
  );
}
