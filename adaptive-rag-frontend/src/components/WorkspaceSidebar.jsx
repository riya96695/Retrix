import {
  BarChart3,
  FileText,
  Home,
  Info,
  LogOut,
  MessageSquare,
  Scale,
  Settings,
  X,
} from 'lucide-react';
import { Link } from 'react-router-dom';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: Home },
  { id: 'documents', label: 'Documents', icon: FileText },
  { id: 'query', label: 'Query', icon: MessageSquare },
  { id: 'results', label: 'Results', icon: BarChart3 },
  { id: 'settings', label: 'Settings', icon: Settings },
  { id: 'about', label: 'About', icon: Info },
];

export default function WorkspaceSidebar({
  activeTab,
  onSelectTab,
  docCount,
  isMockMode,
  userEmail,
  onSignOut,
  isOpenMobile,
  onCloseMobile,
}) {
  return (
    <>
      <div
        className={`sidebar-backdrop ${isOpenMobile ? 'open' : ''}`}
        onClick={onCloseMobile}
        aria-hidden="true"
      />
      <aside className={`ws-sidebar ${isOpenMobile ? 'open' : ''}`}>
        <div className="ws-sidebar-top">
          <Link to="/" className="brand">
            <span className="brand-icon" aria-hidden="true">
              <Scale size={16} />
            </span>
            <span>Adaptive RAG</span>
          </Link>
          <button
            type="button"
            className="btn btn-ghost btn-sm sidebar-close-mobile"
            onClick={onCloseMobile}
            aria-label="Close navigation"
          >
            <X size={16} />
          </button>
        </div>

        <nav className="ws-nav" aria-label="Workspace navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`ws-nav-item ${isActive ? 'active' : ''}`}
                onClick={() => {
                  onSelectTab(item.id);
                  onCloseMobile();
                }}
              >
                <span className="ws-nav-left">
                  <Icon size={16} />
                  <span>{item.label}</span>
                </span>
                {item.id === 'documents' && (
                  <span className="ws-nav-count">{docCount}</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="ws-sidebar-footer">
          <div className="ws-sys-status">
            <strong style={{ color: 'var(--text-primary)' }}>RAG System</strong>
            <div className="status-dot-row">
              <span className={`status-dot ${isMockMode ? '' : 'online'}`} />
              <span>{isMockMode ? 'Mock mode' : 'Backend connected'}</span>
            </div>
            <span style={{ color: 'var(--text-muted)' }}>v1.0.0</span>
          </div>

          <div className="ws-user-email" title={userEmail}>
            {userEmail || 'Signed in'}
          </div>

          <button
            type="button"
            className="btn btn-secondary btn-sm btn-full"
            onClick={onSignOut}
          >
            <LogOut size={14} />
            <span>Log out</span>
          </button>
        </div>
      </aside>
    </>
  );
}
