import { useCallback, useEffect, useRef, useState } from 'react';
import type { Session } from '@supabase/supabase-js';
import { apiBase } from './supabase';

interface SuggestionCounts {
  active: number;
  used: number;
  dismissed: number;
  superseded: number;
}

interface ConversationSummary {
  case_id: string;
  status: string;
  created_at: string;
  complaint: string | null;
  news2_total: number;
  esi_level: number;
  message_count: number;
  voice_count: number;
  acuity_alerts: number;
  last_message_at: string | null;
  suggestions: SuggestionCounts;
  suggestions_total: number;
  adoption_rate: number | null;
}

interface AuditMessage {
  id: string;
  sender_role: string;
  message_type: string;
  audio_url: string | null;
  duration_sec: number | null;
  raw_transcript: string | null;
  translated_text: string | null;
  detected_language: string | null;
  created_at: string;
  read_at: string | null;
}

interface AuditSuggestion {
  id: string;
  target_role: string;
  suggestion_text: string;
  translated_suggestion: string | null;
  category: string;
  rationale: string;
  priority: string;
  status: string;
  created_at: string;
  provider: string | null;
}

interface AcuityPoint {
  timestamp: string;
  source: string;
  news2_total: number;
  esi_level: number;
  changed_fields: Record<string, unknown>;
}

interface CaseConversation {
  case: { id: string; status: string; created_at: string; complaint: string | null; age: number | null; sex: string | null };
  acuity: { news2_total: number; news2_band: string; esi_level: number; esi_label: string };
  acuity_timeline: AcuityPoint[];
  messages: AuditMessage[];
  suggestions: AuditSuggestion[];
  ai_label: string;
}

const ROLE_LABEL: Record<string, string> = {
  attender: 'Attender',
  emt: 'EMT',
  er_clinician: 'ER clinician',
  ai_assistant: 'AI',
  system: 'System',
};

function fmt(iso: string | null): string {
  if (!iso) return '—';
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

function pct(rate: number | null): string {
  return rate === null ? '—' : `${Math.round(rate * 100)}%`;
}

async function getJson<T>(path: string, session: Session): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, { headers: { Authorization: `Bearer ${session.access_token}` } });
  const body = (await response.json().catch(() => ({}))) as T & { detail?: string };
  if (!response.ok) throw new Error((body as { detail?: string }).detail || `HTTP ${response.status}`);
  return body;
}

function AuditAudio({ path, session }: { path: string; session: Session }) {
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState(false);
  const urlRef = useRef<string | null>(null);
  useEffect(() => () => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
  }, []);
  const load = async () => {
    try {
      const response = await fetch(`${apiBase}${path}`, { headers: { Authorization: `Bearer ${session.access_token}` } });
      if (!response.ok) throw new Error(String(response.status));
      const objectUrl = URL.createObjectURL(await response.blob());
      urlRef.current = objectUrl;
      setUrl(objectUrl);
    } catch {
      setError(true);
    }
  };
  if (error) return <span className="fine-print">Audio unavailable</span>;
  if (!url) {
    return (
      <button className="secondary small" type="button" onClick={() => void load()}>
        Load voice clip
      </button>
    );
  }
  return <audio controls src={url} preload="metadata" />;
}

/** Read-only audit of case conversations: transcripts, translations, acuity changes, and how often
 * AI suggestions were used. Admins cannot send messages or change anything here. */
export default function ConversationAudit({ session }: { session: Session }) {
  const [rows, setRows] = useState<ConversationSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<CaseConversation | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadList = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setRows(await getJson<ConversationSummary[]>('/api/admin/conversations', session));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load conversations');
    } finally {
      setLoading(false);
    }
  }, [session]);

  useEffect(() => {
    void loadList();
  }, [loadList]);

  useEffect(() => {
    if (!selected) {
      setDetail(null);
      return;
    }
    let active = true;
    setDetail(null);
    getJson<CaseConversation>(`/api/admin/cases/${encodeURIComponent(selected)}/conversation`, session)
      .then((d) => active && setDetail(d))
      .catch((err: Error) => active && setError(err.message));
    return () => {
      active = false;
    };
  }, [selected, session]);

  const totals = rows.reduce(
    (acc, r) => {
      acc.used += r.suggestions.used;
      acc.dismissed += r.suggestions.dismissed;
      acc.superseded += r.suggestions.superseded;
      acc.messages += r.message_count;
      acc.alerts += r.acuity_alerts;
      return acc;
    },
    { used: 0, dismissed: 0, superseded: 0, messages: 0, alerts: 0 },
  );
  const actedOn = totals.used + totals.dismissed + totals.superseded;

  return (
    <section className="panel request-panel audit">
      <div className="section-title">
        <div>
          <h2>Conversation &amp; AI suggestion audit</h2>
          <p className="muted">Read-only. Voice transcripts, translations, acuity changes and suggestion adoption per case.</p>
        </div>
        <button className="secondary" type="button" onClick={() => void loadList()} disabled={loading}>
          {loading ? 'Loading…' : 'Refresh'}
        </button>
      </div>

      <div className="stats">
        <div><strong>{rows.length}</strong><span>cases with conversation</span></div>
        <div><strong>{totals.messages}</strong><span>messages</span></div>
        <div><strong>{totals.alerts}</strong><span>acuity alerts</span></div>
        <div><strong>{actedOn ? `${Math.round((totals.used / actedOn) * 100)}%` : '—'}</strong><span>suggestions used</span></div>
      </div>

      {error && <p className="message error" role="alert">{error}</p>}

      {rows.length === 0 && !loading ? (
        <p className="empty">No case conversations yet.</p>
      ) : (
        <div className="table-wrap">
          <table className="audit-table">
            <thead>
              <tr>
                <th>Case</th>
                <th>Complaint</th>
                <th>NEWS2 / ESI</th>
                <th>Msgs (voice)</th>
                <th>Alerts</th>
                <th>Suggestions used / dismissed / superseded</th>
                <th>Adoption</th>
                <th>Last message</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr
                  key={r.case_id}
                  className={selected === r.case_id ? 'selected' : ''}
                  onClick={() => setSelected(r.case_id === selected ? null : r.case_id)}
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') setSelected(r.case_id === selected ? null : r.case_id);
                  }}
                >
                  <td><strong>{r.case_id}</strong>{r.status === 'closed' && <span className="tag">closed</span>}</td>
                  <td>{r.complaint || '—'}</td>
                  <td>{r.news2_total} / ESI {r.esi_level}</td>
                  <td>{r.message_count} ({r.voice_count})</td>
                  <td>{r.acuity_alerts}</td>
                  <td>{r.suggestions.used} / {r.suggestions.dismissed} / {r.suggestions.superseded}</td>
                  <td>{pct(r.adoption_rate)}</td>
                  <td>{fmt(r.last_message_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selected && (
        <div className="audit-detail">
          {!detail ? (
            <p className="muted">Loading {selected}…</p>
          ) : (
            <>
              <h3>
                {detail.case.id} · {detail.case.age ?? '?'}{detail.case.sex ?? ''} · {detail.case.complaint || 'Handover'}
              </h3>
              <p className="muted">
                Now: NEWS2 {detail.acuity.news2_total} ({detail.acuity.news2_band}) · {detail.acuity.esi_label}. Scores come
                from the deterministic NEWS2 / ESI rules, never from the AI.
              </p>

              <h4>Acuity changes</h4>
              <ol className="timeline">
                {detail.acuity_timeline.map((t, i) => {
                  const prev = detail.acuity_timeline[i - 1];
                  const changed = prev && (prev.news2_total !== t.news2_total || prev.esi_level !== t.esi_level);
                  return (
                    <li key={`${t.timestamp}-${i}`} className={changed ? 'changed' : ''}>
                      <span>{fmt(t.timestamp)}</span>
                      <span className="tag">{t.source}</span>
                      <span>NEWS2 {t.news2_total} · ESI {t.esi_level}</span>
                      {changed && <span className="delta">changed</span>}
                    </li>
                  );
                })}
              </ol>

              <h4>Conversation</h4>
              <ul className="transcript">
                {detail.messages.map((m) => (
                  <li key={m.id} className={`role-${m.sender_role}`}>
                    <div className="meta">
                      <strong>{ROLE_LABEL[m.sender_role] || m.sender_role}</strong>
                      <span>{m.message_type}</span>
                      {m.detected_language && <span>{m.detected_language}</span>}
                      <span>{fmt(m.created_at)}</span>
                      <span>{m.read_at ? `read ${fmt(m.read_at)}` : 'unread'}</span>
                    </div>
                    {m.audio_url && <AuditAudio path={m.audio_url} session={session} />}
                    <p>{m.raw_transcript || <em>(no transcript)</em>}</p>
                    {m.translated_text && <p className="translation">Translation: {m.translated_text}</p>}
                  </li>
                ))}
              </ul>

              <h4>AI suggestions <span className="fine-print">({detail.ai_label})</span></h4>
              <div className="table-wrap">
                <table className="audit-table">
                  <thead>
                    <tr><th>Time</th><th>For</th><th>Suggestion</th><th>Category</th><th>Priority</th><th>Status</th><th>Source</th></tr>
                  </thead>
                  <tbody>
                    {detail.suggestions.map((s) => (
                      <tr key={s.id}>
                        <td>{fmt(s.created_at)}</td>
                        <td>{ROLE_LABEL[s.target_role] || s.target_role}</td>
                        <td>
                          {s.suggestion_text}
                          {s.translated_suggestion && <div className="translation">{s.translated_suggestion}</div>}
                          {s.rationale && <div className="fine-print">{s.rationale}</div>}
                        </td>
                        <td>{s.category}</td>
                        <td>{s.priority}</td>
                        <td><span className={`status status-${s.status}`}>{s.status}</span></td>
                        <td>{s.provider || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}
