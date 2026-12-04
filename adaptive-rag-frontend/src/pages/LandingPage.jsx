import { ArrowRight, FileCheck2, GitBranch, ShieldCheck } from 'lucide-react';
import { Link } from 'react-router-dom';
import BrandMark from '../components/BrandMark';
import ThemeToggle from '../components/ThemeToggle';
import { useAuth } from '../context/AuthContext';

export default function LandingPage() {
  const { session } = useAuth();

  return (
    <div className="landing-shell">
      <header className="landing-nav">
        <div className="landing-nav-inner">
          <BrandMark to="/" />
          <div className="nav-actions">
            <ThemeToggle />
            {session ? (
              <Link to="/dashboard" className="btn btn-primary">
                Open Dashboard
                <ArrowRight size={15} />
              </Link>
            ) : (
              <>
                <Link to="/login" className="btn btn-ghost">
                  Log in
                </Link>
                <Link to="/signup" className="btn btn-primary">
                  Sign up
                </Link>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="landing-main">
        <section className="hero">
          <div className="hero-eyebrow">Adaptive Retrieval-Augmented Generation</div>
          <h1 className="hero-title">
            Answers grounded in your documents. Honest when they aren&apos;t.
          </h1>
          <p className="hero-subtitle">
            Upload PDF, TXT, or Markdown files into your private workspace. The
            engine dynamically chooses direct LLM chat, single-step lookup, or
            multi-step reasoning—and refuses to guess when evidence is missing.
          </p>
          <div className="hero-cta">
            <Link
              to={session ? '/dashboard' : '/signup'}
              className="btn btn-primary"
            >
              {session ? 'Go to Dashboard' : 'Get started'}
              <ArrowRight size={15} />
            </Link>
            {!session && (
              <Link to="/login" className="btn btn-secondary">
                Log in to your account
              </Link>
            )}
          </div>
        </section>

        <section className="features-grid" aria-label="Core capabilities">
          <article className="feature-card">
            <div className="feature-icon">
              <FileCheck2 size={17} />
            </div>
            <h2 className="feature-title">Private Document Q&amp;A</h2>
            <p className="feature-desc">
              Every file you upload is isolated to your account and answered with
              inline source snippets and confidence scores.
            </p>
          </article>

          <article className="feature-card">
            <div className="feature-icon">
              <ShieldCheck size={17} />
            </div>
            <h2 className="feature-title">Verified Refusal</h2>
            <p className="feature-desc">
              When your uploaded documents don&apos;t contain the answer, the
              engine returns an explicit refusal instead of fabricating details.
            </p>
          </article>

          <article className="feature-card">
            <div className="feature-icon">
              <GitBranch size={17} />
            </div>
            <h2 className="feature-title">Adaptive Routing</h2>
            <p className="feature-desc">
              Transparently inspect whether each answer used No search, Single,
              or Multi-step retrieval directly beneath the response.
            </p>
          </article>
        </section>
      </main>

      <footer className="landing-footer">
        Adaptive RAG Workspace — Private document intelligence
      </footer>
    </div>
  );
}
