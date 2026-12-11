import { FormEvent, useCallback, useEffect, useState } from 'react';
import type { Session } from '@supabase/supabase-js';
import { adminEmail, apiBase, supabase } from './supabase';
import ConversationAudit from './ConversationAudit';

interface PendingErUser {
  user_id: string;
  email: string;
  status: 'pending';
}

async function verifyAdmin(accessToken: string): Promise<void> {
  const response = await fetch(`${apiBase}/api/me`, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });
  const result = (await response.json()) as { role?: string; detail?: string };
  if (!response.ok) throw new Error(result.detail || 'Unable to verify admin access');
  if (result.role !== 'admin') throw new Error('This account is not authorized for the admin portal');
}

async function authenticatedFetch(path: string, session: Session): Promise<Response> {
  return fetch(`${apiBase}${path}`, {
    headers: { Authorization: `Bearer ${session.access_token}` },
  });
}

export default function AdminApp() {
  const [session, setSession] = useState<Session | null>(null);
  const [authorized, setAuthorized] = useState(false);
  const [checking, setChecking] = useState(Boolean(supabase));
  const [email, setEmail] = useState(adminEmail);
  const [password, setPassword] = useState('');
  const [users, setUsers] = useState<PendingErUser[]>([]);
  const [error, setError] = useState<string | null>(
    supabase ? null : 'Add Supabase URL and publishable/anon key to this deployment.',
  );
  const [notice, setNotice] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [busyUser, setBusyUser] = useState<string | null>(null);
  const [tab, setTab] = useState<'approvals' | 'audit'>('approvals');

  const loadUsers = useCallback(async (activeSession: Session) => {
    const response = await authenticatedFetch('/api/admin/pending-er-users', activeSession);
    const result = (await response.json()) as PendingErUser[] | { detail?: string };
    if (!response.ok) {
      throw new Error(!Array.isArray(result) ? result.detail || 'Unable to load ER access requests' : 'Unable to load ER access requests');
    }
    if (!Array.isArray(result)) throw new Error('Invalid response from admin service');
    setUsers(result);
  }, []);

  const acceptSession = useCallback(async (nextSession: Session | null) => {
    setChecking(true);
    setSession(nextSession);
    setAuthorized(false);
    setError(null);
    setNotice(null);
    if (!nextSession) {
      setUsers([]);
      setChecking(false);
      return;
    }
    try {
      await verifyAdmin(nextSession.access_token);
      setAuthorized(true);
      await loadUsers(nextSession);
    } catch (sessionError) {
      setError(sessionError instanceof Error ? sessionError.message : 'Admin sign-in verification failed');
      setUsers([]);
      await supabase?.auth.signOut();
      setSession(null);
    } finally {
      setChecking(false);
    }
  }, [loadUsers]);

  useEffect(() => {
    if (!supabase) return;
    let active = true;
    const subscription = supabase.auth.onAuthStateChange((_event, nextSession) => {
      window.setTimeout(() => {
        if (active) void acceptSession(nextSession);
      }, 0);
    });
    void supabase.auth.getSession().then(({ data, error: sessionError }) => {
      if (!active) return;
      if (sessionError) {
        setError(sessionError.message);
        setChecking(false);
        return;
      }
      void acceptSession(data.session);
    });
    return () => {
      active = false;
      subscription.data.subscription.unsubscribe();
    };
  }, [acceptSession]);

  const signIn = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!supabase) return;
    setError(null);
    setSubmitting(true);
    try {
      const { data, error: signInError } = await supabase.auth.signInWithPassword({ email, password });
      if (signInError) throw signInError;
      if (!data.session) throw new Error('Sign-in did not return a session');
      await verifyAdmin(data.session.access_token);
      setSession(data.session);
      setAuthorized(true);
      setPassword('');
      await loadUsers(data.session);
    } catch (signInError) {
      await supabase.auth.signOut();
      setSession(null);
      setAuthorized(false);
      setError(signInError instanceof Error ? signInError.message : 'Sign-in failed');
    } finally {
      setSubmitting(false);
    }
  };

  const approve = async (user: PendingErUser) => {
    if (!session) return;
    setBusyUser(user.user_id);
    setError(null);
    setNotice(null);
    try {
      const response = await fetch(`${apiBase}/api/admin/users/${encodeURIComponent(user.user_id)}/approve`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${session.access_token}` },
      });
      const result = (await response.json()) as { user_id?: string; email?: string; detail?: string };
      if (!response.ok) throw new Error(result.detail || 'Unable to approve ER access');
      setUsers((current) => current.filter((entry) => entry.user_id !== user.user_id));
      setNotice(`${result.email || user.email} now has ER portal access.`);
    } catch (approvalError) {
      setError(approvalError instanceof Error ? approvalError.message : 'Unable to approve ER access');
    } finally {
      setBusyUser(null);
    }
  };

  const signOut = async () => {
    if (!supabase) return;
    const { error: signOutError } = await supabase.auth.signOut();
    if (signOutError) {
      setError(signOutError.message);
      return;
    }
    await acceptSession(null);
  };

  if (checking) {
    return <main className="screen"><div className="panel"><p>Checking administrator access…</p></div></main>;
  }

  if (!authorized || !session) {
    return (
      <main className="screen">
        <form className="panel login-panel" onSubmit={(event) => void signIn(event)}>
          <div className="brand-mark">GH</div>
          <p className="eyebrow">GoldenHour Voice · Admin</p>
          <h1>Administrator sign in</h1>
          <p className="muted">Sign in with the designated administrator account to review ER access requests.</p>
          <label>
            Admin email
            <input
              type="email"
              autoComplete="username"
              required
              value={email}
              onChange={(event) => setEmail(event.target.value)}
            />
          </label>
          <label>
            Password
            <input
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(event) => setPassword(event.target.value)}
            />
          </label>
          {error && <p className="message error" role="alert">{error}</p>}
          <button className="primary full" type="submit" disabled={submitting || !supabase}>
            {submitting ? 'Verifying…' : 'Sign in'}
          </button>
          <p className="fine-print">Access is limited by the backend admin allowlist. No sign-up is available here.</p>
        </form>
      </main>
    );
  }

  return (
    <main className="screen">
      <div className="content">
        <header className="topbar">
          <div>
            <p className="eyebrow">GoldenHour Voice</p>
            <h1>{tab === 'approvals' ? 'ER access approvals' : 'Conversation audit'}</h1>
            <p className="muted">Signed in as {adminEmail}</p>
          </div>
          <button className="secondary" type="button" onClick={() => void signOut()}>Sign out</button>
        </header>
        <nav className="tabs" aria-label="Admin sections">
          <button type="button" className={tab === 'approvals' ? 'active' : ''} aria-pressed={tab === 'approvals'} onClick={() => setTab('approvals')}>
            ER approvals
          </button>
          <button type="button" className={tab === 'audit' ? 'active' : ''} aria-pressed={tab === 'audit'} onClick={() => setTab('audit')}>
            Conversation audit
          </button>
        </nav>
        {tab === 'audit' && <ConversationAudit session={session} />}
        {tab === 'approvals' && (
        <section className="panel request-panel">
          <div className="section-title">
            <div>
              <h2>Pending ER users</h2>
              <p className="muted">Approving an account grants access to ER case data and controls.</p>
            </div>
            <button
              className="secondary"
              type="button"
              onClick={() => void loadUsers(session).catch((loadError: Error) => setError(loadError.message))}
            >
              Refresh
            </button>
          </div>
          {error && <p className="message error" role="alert">{error}</p>}
          {notice && <p className="message success" role="status">{notice}</p>}
          {users.length === 0 ? (
            <p className="empty">No ER access requests are pending.</p>
          ) : (
            <ul className="user-list">
              {users.map((user) => (
                <li key={user.user_id}>
                  <div>
                    <strong>{user.email}</strong>
                    <span className="pending-label">Pending approval</span>
                  </div>
                  <button
                    className="approve"
                    type="button"
                    disabled={busyUser !== null}
                    onClick={() => void approve(user)}
                  >
                    {busyUser === user.user_id ? 'Approving…' : 'Approve ER access'}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>
        )}
      </div>
    </main>
  );
}
