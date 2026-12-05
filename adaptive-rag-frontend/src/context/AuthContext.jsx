import { createContext, useContext, useEffect, useState } from 'react';
import { isSupabaseConfigured, supabase } from '../lib/supabase';

const AuthContext = createContext(null);
const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';
const USE_DEMO_AUTH = import.meta.env.VITE_DEMO_AUTH === 'true' || USE_MOCK;
const DEMO_SESSION_KEY = 'adaptive_rag_demo_session';
const DEMO_USERS_KEY = 'adaptive_rag_demo_users';

function readDemoUsers() {
  try {
    return JSON.parse(localStorage.getItem(DEMO_USERS_KEY) || '{}');
  } catch {
    return {};
  }
}

function readDemoSession() {
  try {
    return JSON.parse(localStorage.getItem(DEMO_SESSION_KEY) || 'null');
  } catch {
    return null;
  }
}

function createDemoSession(email) {
  const normalized = email.trim().toLowerCase();
  const id = `demo-${btoa(normalized).replace(/[^a-zA-Z0-9]/g, '').slice(0, 12)}`;
  return {
    access_token: `demo-jwt-${id}`,
    user: {
      id,
      email: normalized,
    },
  };
}

export function AuthProvider({ children }) {
  const [session, setSession] = useState(null);
  const [loading, setLoading] = useState(true);

  const isDemoAuth = !isSupabaseConfigured && USE_DEMO_AUTH;

  useEffect(() => {
    if (isSupabaseConfigured && supabase) {
      let mounted = true;

      supabase.auth
        .getSession()
        .then(({ data }) => {
          if (mounted) {
            setSession(data.session ?? null);
            setLoading(false);
          }
        })
        .catch(() => {
          if (mounted) {
            setSession(null);
            setLoading(false);
          }
        });

      const {
        data: { subscription },
      } = supabase.auth.onAuthStateChange((_event, nextSession) => {
        setSession(nextSession ?? null);
        setLoading(false);
      });

      return () => {
        mounted = false;
        subscription.unsubscribe();
      };
    }

    if (isDemoAuth) {
      setSession(readDemoSession());
    }
    setLoading(false);
  }, [isDemoAuth]);

  const signUp = async (email, password) => {
    if (isSupabaseConfigured && supabase) {
      const { data, error } = await supabase.auth.signUp({
        email: email.trim(),
        password,
      });
      if (error) throw error;
      return {
        session: data.session ?? null,
        requiresConfirmation: !data.session,
      };
    }

    if (isDemoAuth) {
      const normalized = email.trim().toLowerCase();
      const users = readDemoUsers();
      if (users[normalized]) {
        throw new Error('An account with this email already exists in demo mode.');
      }
      users[normalized] = { password };
      localStorage.setItem(DEMO_USERS_KEY, JSON.stringify(users));

      const nextSession = createDemoSession(normalized);
      localStorage.setItem(DEMO_SESSION_KEY, JSON.stringify(nextSession));
      setSession(nextSession);
      return { session: nextSession, requiresConfirmation: false };
    }

    throw new Error(
      'Supabase is not configured. Set VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY in .env.'
    );
  };

  const signIn = async (email, password) => {
    if (isSupabaseConfigured && supabase) {
      const { data, error } = await supabase.auth.signInWithPassword({
        email: email.trim(),
        password,
      });
      if (error) throw error;
      return data.session;
    }

    if (isDemoAuth) {
      const normalized = email.trim().toLowerCase();
      const users = readDemoUsers();
      if (users[normalized] && users[normalized].password !== password) {
        throw new Error('Invalid email or password.');
      }
      if (!users[normalized]) {
        users[normalized] = { password };
        localStorage.setItem(DEMO_USERS_KEY, JSON.stringify(users));
      }
      const nextSession = createDemoSession(normalized);
      localStorage.setItem(DEMO_SESSION_KEY, JSON.stringify(nextSession));
      setSession(nextSession);
      return nextSession;
    }

    throw new Error(
      'Supabase is not configured. Set VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY in .env.'
    );
  };

  const signOut = async () => {
    if (isSupabaseConfigured && supabase) {
      const { error } = await supabase.auth.signOut();
      if (error) throw error;
      setSession(null);
      return;
    }

    if (isDemoAuth) {
      localStorage.removeItem(DEMO_SESSION_KEY);
      setSession(null);
    }
  };

  return (
    <AuthContext.Provider
      value={{
        session,
        user: session?.user ?? null,
        accessToken: session?.access_token ?? null,
        loading,
        isDemoAuth,
        isMockMode: USE_MOCK,
        signUp,
        signIn,
        signOut,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}
