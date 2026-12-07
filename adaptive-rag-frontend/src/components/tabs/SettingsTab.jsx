import { useState } from 'react';
import {
  getRuntimeSettings,
  saveRuntimeSettings,
  testBackendConnection,
} from '../../api';

export default function SettingsTab({
  accessToken,
  onSettingsChanged,
  onClearHistory,
  onResetAll,
}) {
  const initial = getRuntimeSettings();
  const [apiBaseUrl, setApiBaseUrl] = useState(initial.apiBaseUrl);
  const [useMock, setUseMock] = useState(initial.useMock);
  const [chunksPerQuery, setChunksPerQuery] = useState(initial.chunksPerQuery);
  const [avatarLetter, setAvatarLetter] = useState(initial.avatarLetter);
  const [statusMsg, setStatusMsg] = useState('');
  const [testing, setTesting] = useState(false);

  const handleSave = (e) => {
    e.preventDefault();
    const next = {
      apiBaseUrl: apiBaseUrl.trim() || 'http://localhost:8000',
      useMock,
      chunksPerQuery: Math.max(1, Math.min(10, Number(chunksPerQuery) || 3)),
      avatarLetter: avatarLetter.trim().slice(0, 1).toUpperCase(),
    };
    saveRuntimeSettings(next);
    onSettingsChanged(next);
    setStatusMsg('Settings saved.');
  };

  const handleTest = async () => {
    setTesting(true);
    setStatusMsg('');
    try {
      const ok = await testBackendConnection(accessToken);
      setStatusMsg(
        ok
          ? 'Backend connection succeeded (200 OK).'
          : 'Backend responded with an error status.'
      );
    } catch {
      setStatusMsg(
        'Could not reach backend URL. Ensure FastAPI/backend server is running.'
      );
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="grid-2">
      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">Backend</h2>
        </div>

        <form
          onSubmit={handleSave}
          style={{ display: 'flex', flexDirection: 'column', gap: 15 }}
        >
          <div className="input-group">
            <label htmlFor="settings-api-url" className="input-label">
              API base URL
            </label>
            <input
              id="settings-api-url"
              type="text"
              className="input-field"
              value={apiBaseUrl}
              onChange={(e) => setApiBaseUrl(e.target.value)}
            />
          </div>

          <label
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: 13.5,
              cursor: 'pointer',
            }}
          >
            <span>Mock mode (no backend needed)</span>
            <input
              type="checkbox"
              checked={useMock}
              onChange={(e) => setUseMock(e.target.checked)}
              style={{ width: 17, height: 17, accentColor: 'var(--accent-solid)' }}
            />
          </label>

          {useMock && (
            <div className="alert alert-info">
              Mock mode searches uploaded text locally. It does not include a language model. Turn Mock mode off and run the Retrix API for direct LLM answers; selectable-text PDFs can be parsed in the browser, while scanned PDFs need OCR.
            </div>
          )}

          <div className="input-group">
            <label htmlFor="settings-chunks" className="input-label">
              Chunks per query (mock mode)
            </label>
            <input
              id="settings-chunks"
              type="number"
              min={1}
              max={10}
              className="input-field"
              value={chunksPerQuery}
              onChange={(e) => setChunksPerQuery(e.target.value)}
            />
          </div>

          <div className="input-group">
            <label htmlFor="settings-avatar" className="input-label">
              Avatar letter (empty = first letter of your email)
            </label>
            <input
              id="settings-avatar"
              type="text"
              maxLength={1}
              className="input-field"
              value={avatarLetter}
              onChange={(e) => setAvatarLetter(e.target.value)}
            />
          </div>

          {statusMsg && <div className="alert alert-info">{statusMsg}</div>}

          <div style={{ display: 'flex', gap: 10 }}>
            <button type="submit" className="btn btn-primary">
              Save
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleTest}
              disabled={testing}
            >
              {testing ? 'Testing...' : 'Test connection'}
            </button>
          </div>
        </form>
      </section>

      <section className="panel-card">
        <div className="panel-header">
          <h2 className="panel-title">Data</h2>
        </div>

        <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', marginTop: 0 }}>
          Clear your current chat/query history or reset demo workspace data.
        </p>

        <div style={{ display: 'flex', gap: 10, marginTop: 14 }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onClearHistory}
          >
            Clear history
          </button>
          <button
            type="button"
            className="btn btn-danger"
            onClick={onResetAll}
          >
            Reset all
          </button>
        </div>
      </section>
    </div>
  );
}
