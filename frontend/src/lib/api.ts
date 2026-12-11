import type { CasePayload, HandoverResponse } from '../types/handover';
import type { AttenderLanguage, CaseMessage, ConversationResponse, SenderRole } from '../types/conversation';
import { getAccessToken } from './supabase';

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || '';

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export function wsUrl(path: string): string {
  const configuredWs = (import.meta.env.VITE_WS_URL as string | undefined)?.replace(/\/$/, '');
  if (configuredWs) return `${configuredWs}${path}`;
  if (API_BASE) {
    return `${API_BASE.replace(/^http/, 'ws')}${path}`;
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}

/**
 * Speech-to-text + extraction can take several seconds, and the backend may try a second provider.
 * The backend's worst case is about 28 s (see backend/app/config.py), so the phone waits 30 s.
 * Local AI (Ollama on CPU, timeout 90 s) needs longer, so the EMT screen raises this once /health
 * reports local_llm. A live binding: callers read the current value at call time.
 */
export const CLOUD_PIPELINE_TIMEOUT_MS = 30000;
export const LOCAL_PIPELINE_TIMEOUT_MS = 120000;
// eslint-disable-next-line import/no-mutable-exports
export let PIPELINE_TIMEOUT_MS = CLOUD_PIPELINE_TIMEOUT_MS;

export function applyPipelineTimeoutFor(health: HealthStatus | null): void {
  PIPELINE_TIMEOUT_MS = health?.local_llm || health?.local_asr ? LOCAL_PIPELINE_TIMEOUT_MS : CLOUD_PIPELINE_TIMEOUT_MS;
}

export class RequestTimeoutError extends Error {
  constructor(message = 'Request timed out') {
    super(message);
    this.name = 'RequestTimeoutError';
  }
}

async function fetchWithTimeout(input: string, init: RequestInit, timeoutMs = 4000): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = new Headers(init.headers);
    const accessToken = await getAccessToken();
    if (accessToken) {
      headers.set('Authorization', `Bearer ${accessToken}`);
    }
    return await fetch(input, { ...init, headers, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new RequestTimeoutError();
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

async function parseJsonOrThrow<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    const text = await resp.text();
    let message = text || `HTTP ${resp.status}`;
    try {
      const parsed = JSON.parse(text) as { detail?: string };
      if (parsed.detail) message = parsed.detail;
    } catch {
      // Keep raw text when response is not JSON
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

export interface HealthStatus {
  status: string;
  groq_configured: boolean;
  gemini_configured: boolean;
  local_asr_fallback: boolean;
  mock_ai_fallback: boolean;
  auth_mode?: 'demo' | 'supabase';
  local_asr?: boolean;
  local_llm?: boolean;
  local_llm_model?: string | null;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const resp = await fetchWithTimeout(apiUrl('/health'), { method: 'GET' }, 4000);
  return parseJsonOrThrow<HealthStatus>(resp);
}

/** True only when the backend answers /health within 4 s: the real test for "go to SMS". */
export async function backendReachable(): Promise<boolean> {
  if (typeof navigator !== 'undefined' && !navigator.onLine) return false;
  try {
    await fetchHealth();
    return true;
  } catch {
    return false;
  }
}

export async function uploadHandover(
  audio: Blob,
  filename: string,
  timeoutMs = PIPELINE_TIMEOUT_MS,
  transcriptHint?: string,
): Promise<HandoverResponse> {
  const form = new FormData();
  form.append('audio', audio, filename);
  if (transcriptHint?.trim()) form.append('transcript_hint', transcriptHint.trim());
  const resp = await fetchWithTimeout(apiUrl('/api/handover'), { method: 'POST', body: form }, timeoutMs);
  return parseJsonOrThrow<HandoverResponse>(resp);
}

export async function uploadFollowupAnswer(
  caseId: string,
  audio: Blob,
  filename: string,
  questionId?: string,
  timeoutMs = PIPELINE_TIMEOUT_MS,
  transcriptHint?: string,
): Promise<HandoverResponse> {
  const form = new FormData();
  form.append('audio', audio, filename);
  if (questionId) form.append('question_id', questionId);
  if (transcriptHint?.trim()) form.append('transcript_hint', transcriptHint.trim());
  const resp = await fetchWithTimeout(
    apiUrl(`/api/handover/${caseId}/answer`),
    { method: 'POST', body: form },
    timeoutMs,
  );
  return parseJsonOrThrow<HandoverResponse>(resp);
}

export async function uploadEnrouteUpdate(
  caseId: string,
  audio: Blob,
  filename: string,
  timeoutMs = PIPELINE_TIMEOUT_MS,
  transcriptHint?: string,
): Promise<HandoverResponse> {
  const form = new FormData();
  form.append('audio', audio, filename);
  if (transcriptHint?.trim()) form.append('transcript_hint', transcriptHint.trim());
  const resp = await fetchWithTimeout(
    apiUrl(`/api/handover/${caseId}/update`),
    { method: 'POST', body: form },
    timeoutMs,
  );
  return parseJsonOrThrow<HandoverResponse>(resp);
}

/** Spoken reply to the vitals read-back: "correct" or the right value */
export async function uploadReadbackReply(
  caseId: string,
  audio: Blob,
  filename: string,
  timeoutMs = PIPELINE_TIMEOUT_MS,
  transcriptHint?: string,
): Promise<HandoverResponse> {
  const form = new FormData();
  form.append('audio', audio, filename);
  if (transcriptHint?.trim()) form.append('transcript_hint', transcriptHint.trim());
  const resp = await fetchWithTimeout(
    apiUrl(`/api/handover/${caseId}/confirm`),
    { method: 'POST', body: form },
    timeoutMs,
  );
  return parseJsonOrThrow<HandoverResponse>(resp);
}

/** One-tap "vitals correct" */
export async function confirmVitalsTap(caseId: string): Promise<HandoverResponse> {
  const resp = await fetchWithTimeout(apiUrl(`/api/cases/${caseId}/confirm-vitals`), { method: 'POST' }, 5000);
  return parseJsonOrThrow<HandoverResponse>(resp);
}

export async function submitTextHandover(payload: {
  transcript: string;
  case_id?: string | null;
  mode?: 'initial' | 'answer' | 'update' | 'confirm';
  question_id?: string | null;
}): Promise<HandoverResponse> {
  const resp = await fetchWithTimeout(
    apiUrl('/api/handover/text'),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    PIPELINE_TIMEOUT_MS,
  );
  return parseJsonOrThrow<HandoverResponse>(resp);
}

export async function patchVitals(
  caseId: string,
  payload: { vitals?: Record<string, unknown>; eta_min?: number | null },
): Promise<HandoverResponse> {
  const resp = await fetchWithTimeout(
    apiUrl(`/api/cases/${caseId}/vitals`),
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    5000,
  );
  return parseJsonOrThrow<HandoverResponse>(resp);
}

export async function fetchCases(): Promise<CasePayload[]> {
  const resp = await fetchWithTimeout(apiUrl('/api/cases'), { method: 'GET' }, 5000);
  return parseJsonOrThrow<CasePayload[]>(resp);
}

export async function fetchCase(caseId: string): Promise<CasePayload> {
  const resp = await fetchWithTimeout(apiUrl(`/api/cases/${caseId}`), { method: 'GET' }, 5000);
  return parseJsonOrThrow<CasePayload>(resp);
}

export interface ErUserProfile {
  user_id: string;
  email: string;
  status: 'pending' | 'approved';
}

export async function fetchPendingErUsers(): Promise<ErUserProfile[]> {
  const resp = await fetchWithTimeout(apiUrl('/api/admin/pending-er-users'), { method: 'GET' }, 5000);
  return parseJsonOrThrow<ErUserProfile[]>(resp);
}

export async function approveErUser(userId: string): Promise<ErUserProfile> {
  const resp = await fetchWithTimeout(
    apiUrl(`/api/admin/users/${encodeURIComponent(userId)}/approve`),
    { method: 'POST' },
    5000,
  );
  return parseJsonOrThrow<ErUserProfile>(resp);
}

export async function toggleChecklistItem(caseId: string, itemId: string, checked: boolean): Promise<CasePayload> {
  const resp = await fetchWithTimeout(
    apiUrl(`/api/cases/${caseId}/checklist`),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ item_id: itemId, checked }),
    },
    5000,
  );
  return parseJsonOrThrow<CasePayload>(resp);
}

export async function markBayReady(caseId: string, bayNumber: string): Promise<CasePayload> {
  const resp = await fetchWithTimeout(
    apiUrl(`/api/cases/${caseId}/bay-ready`),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bay_number: bayNumber }),
    },
    5000,
  );
  return parseJsonOrThrow<CasePayload>(resp);
}

/** ER: remove cases from the board (they are closed and kept for the record, not deleted). */
export async function closeCases(target: string[] | 'all'): Promise<string[]> {
  const body = target === 'all' ? { all: true } : { case_ids: target };
  const resp = await fetchWithTimeout(
    apiUrl('/api/cases/close'),
    { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
    8000,
  );
  return (await parseJsonOrThrow<{ closed: string[] }>(resp)).closed;
}

export async function ingestSmsPacket(packet: string): Promise<HandoverResponse> {
  const resp = await fetchWithTimeout(
    apiUrl('/api/sms/ingest'),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ packet }),
    },
    5000,
  );
  return parseJsonOrThrow<HandoverResponse>(resp);
}

// ---------------------------------------------------------------------------------------------
// Two-way conversation + AI copilot
// ---------------------------------------------------------------------------------------------

export async function fetchConversation(caseId: string): Promise<ConversationResponse> {
  const resp = await fetchWithTimeout(apiUrl(`/api/cases/${encodeURIComponent(caseId)}/messages`), { method: 'GET' }, 8000);
  return parseJsonOrThrow<ConversationResponse>(resp);
}

export async function sendVoiceMessage(
  caseId: string,
  payload: {
    audio?: Blob | null;
    extension?: string;
    transcript?: string;
    senderRole: SenderRole;
    targetLanguage?: AttenderLanguage | null;
    durationSec?: number;
    speechLang?: string;
    /** Suggestion used as the prompt for this reply (counted as adopted) */
    suggestionId?: string;
  },
): Promise<CaseMessage> {
  const form = new FormData();
  if (payload.audio && payload.audio.size > 0) {
    form.append('audio', payload.audio, `clip.${payload.extension || 'webm'}`);
  }
  if (payload.transcript?.trim()) form.append('transcript', payload.transcript.trim());
  form.append('sender_role', payload.senderRole);
  if (payload.targetLanguage) form.append('target_language', payload.targetLanguage);
  if (payload.durationSec !== undefined) form.append('duration_sec', String(Math.round(payload.durationSec * 10) / 10));
  if (payload.speechLang) form.append('speech_lang', payload.speechLang);
  if (payload.suggestionId) form.append('suggestion_id', payload.suggestionId);
  const resp = await fetchWithTimeout(
    apiUrl(`/api/cases/${encodeURIComponent(caseId)}/messages/voice`),
    { method: 'POST', body: form },
    PIPELINE_TIMEOUT_MS,
  );
  return parseJsonOrThrow<CaseMessage>(resp);
}

export async function sendTextMessage(
  caseId: string,
  payload: { text?: string; senderRole: SenderRole; suggestionId?: string; targetLanguage?: AttenderLanguage | null },
): Promise<CaseMessage> {
  const resp = await fetchWithTimeout(
    apiUrl(`/api/cases/${encodeURIComponent(caseId)}/messages/text`),
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: payload.text?.trim() || null,
        sender_role: payload.senderRole,
        suggestion_id: payload.suggestionId ?? null,
        target_language: payload.targetLanguage ?? null,
      }),
    },
    10000,
  );
  return parseJsonOrThrow<CaseMessage>(resp);
}

export async function dismissSuggestion(caseId: string, suggestionId: string): Promise<void> {
  const resp = await fetchWithTimeout(
    apiUrl(`/api/cases/${encodeURIComponent(caseId)}/suggestions/${encodeURIComponent(suggestionId)}/dismiss`),
    { method: 'POST' },
    6000,
  );
  await parseJsonOrThrow<unknown>(resp);
}

// Voice clips need the Authorization header, so they are fetched as blobs (an <audio src> cannot
// send it) and kept as object URLs for the life of the page.
const audioUrlCache = new Map<string, Promise<string>>();

export function fetchMessageAudioUrl(audioPath: string): Promise<string> {
  let pending = audioUrlCache.get(audioPath);
  if (!pending) {
    pending = (async () => {
      const resp = await fetchWithTimeout(apiUrl(audioPath), { method: 'GET' }, 15000);
      if (!resp.ok) throw new Error(`Audio HTTP ${resp.status}`);
      return URL.createObjectURL(await resp.blob());
    })();
    pending.catch(() => audioUrlCache.delete(audioPath));
    audioUrlCache.set(audioPath, pending);
  }
  return pending;
}
