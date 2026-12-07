import {
  ArrowRight,
  FileText,
  Loader2,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { useRef, useState } from 'react';

export default function DocumentsTab({
  documents,
  loadingDocs,
  uploading,
  deletingId,
  docError,
  onClearDocError,
  onUploadFiles,
  onAddPastedText,
  onDeleteDocument,
  onViewDocument,
  onGoToQuery,
}) {
  const fileInputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [docName, setDocName] = useState('');
  const [pastedText, setPastedText] = useState('');

  const handleFileChange = (e) => {
    const files = Array.from(e.target.files || []);
    if (files.length > 0) {
      onUploadFiles(files);
    }
    e.target.value = '';
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length > 0) {
      onUploadFiles(files);
    }
  };

  const handlePasteSubmit = async (e) => {
    e.preventDefault();
    if (!pastedText.trim()) return;
    const ok = await onAddPastedText(docName, pastedText);
    if (ok) {
      setDocName('');
      setPastedText('');
    }
  };

  return (
    <div className="grid-2">
      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">
            <FileText size={16} />
            Upload files
          </h2>
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Auto-jumps to Query after upload
          </span>
        </div>

        <div
          className={`upload-dropzone ${dragging ? 'dragging' : ''}`}
          role="button"
          tabIndex={0}
          onClick={() => !uploading && fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md,application/pdf,text/plain,text/markdown"
            multiple
            hidden
            onChange={handleFileChange}
          />
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              fontWeight: 600,
              fontSize: 14,
            }}
          >
            {uploading ? (
              <>
                <Loader2 size={18} className="spin" />
                <span>Uploading & indexing...</span>
              </>
            ) : (
              <>
                <Upload size={18} />
                <span>Click to choose files, or drag and drop here</span>
              </>
            )}
          </div>
          <div
            style={{
              marginTop: 6,
              fontSize: 12,
              color: 'var(--text-muted)',
            }}
          >
            Supported formats: PDF (selectable text), TXT, MD
          </div>
        </div>

        {docError && (
          <div className="alert alert-error" style={{ marginTop: 12 }}>
            <span>{docError}</span>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onClearDocError}
            >
              <X size={14} />
            </button>
          </div>
        )}

        <form
          onSubmit={handlePasteSubmit}
          style={{
            marginTop: 20,
            display: 'flex',
            flexDirection: 'column',
            gap: 12,
          }}
        >
          <strong style={{ fontSize: 13.5 }}>Or paste text</strong>

          <div className="input-group">
            <label htmlFor="paste-doc-name" className="input-label">
              Document name
            </label>
            <input
              id="paste-doc-name"
              type="text"
              className="input-field"
              placeholder="e.g. policy.txt"
              value={docName}
              onChange={(e) => setDocName(e.target.value)}
              disabled={uploading}
            />
          </div>

          <div className="input-group">
            <label htmlFor="paste-doc-body" className="input-label">
              Content
            </label>
            <textarea
              id="paste-doc-body"
              className="textarea-field"
              placeholder="Paste text here..."
              value={pastedText}
              onChange={(e) => setPastedText(e.target.value)}
              disabled={uploading}
            />
          </div>

          <div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={uploading || !pastedText.trim()}
            >
              {uploading ? 'Adding...' : 'Add document & Query'}
              <ArrowRight size={14} />
            </button>
          </div>
        </form>
      </section>

      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">
            Indexed documents ({documents.length})
          </h2>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onGoToQuery}
          >
            Go to Query
            <ArrowRight size={13} />
          </button>
        </div>

        {loadingDocs ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Loader2 size={16} className="spin" />
            <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>
              Loading your documents...
            </span>
          </div>
        ) : documents.length === 0 ? (
          <div className="alert alert-info">
            <span>
              No documents uploaded yet. You can still ask general questions in
              the <strong>Query</strong> tab using direct LLM mode.
            </span>
          </div>
        ) : (
          <div>
            <div
              className="doc-table-row"
              style={{
                fontSize: 12,
                fontWeight: 600,
                color: 'var(--text-muted)',
              }}
            >
              <span>Name</span>
              <span>Chunks & Actions</span>
            </div>

            {documents.map((doc) => {
              const isDeleting = deletingId === doc.id;
              return (
                <div key={doc.id} className="doc-table-row">
                  <div style={{ minWidth: 0 }}>
                    <div
                      style={{
                        fontSize: 13.5,
                        fontWeight: 500,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                      title={doc.filename}
                    >
                      {doc.filename}
                    </div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                      {(doc.file_type || 'doc').toUpperCase()} ·{' '}
                      {doc.chunks ?? 1} chunks
                    </div>
                  </div>

                  <div className="doc-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onGoToQuery(doc)}
                      title="Ask a question about this document"
                    >
                      Ask
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onViewDocument(doc)}
                    >
                      View
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      disabled={isDeleting}
                      onClick={() => onDeleteDocument(doc.id)}
                    >
                      {isDeleting ? (
                        <Loader2 size={13} className="spin" />
                      ) : (
                        <Trash2 size={13} />
                      )}
                      <span>Delete</span>
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
