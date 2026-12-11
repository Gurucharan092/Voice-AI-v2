import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent, KeyboardEvent as ReactKeyboardEvent } from 'react';
import {
  AlertTriangle,
  Bot,
  Headphones,
  Languages,
  Loader2,
  Mic,
  Pause,
  Play,
  Send,
  Square,
  Volume2,
  X,
} from 'lucide-react';
import {
  dismissSuggestion,
  fetchConversation,
  fetchMessageAudioUrl,
  sendTextMessage,
  sendVoiceMessage,
} from '../lib/api';
import { detectRecorderFormat, playErChime, speakInLanguage, unlockAudio } from '../lib/audio';
import { useConversationSocket } from '../hooks/useConversationSocket';
import type { CasePayload } from '../types/handover';
import type {
  AcuityUpdate,
  AISuggestion,
  AttenderLanguage,
  CaseMessage,
  ConversationEvent,
  SenderRole,
} from '../types/conversation';
import CopilotBar from './CopilotBar';

type SpeechLang = 'en-IN' | 'ta-IN' | 'hi-IN';

interface SpeechRecLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
  start: () => void;
  stop: () => void;
}

const MAX_CLIP_SEC = 180;
const HOLD_TO_TALK_MS = 600;
const AUTO_PLAY_KEY = 'goldenhour.autoPlayErVoice';
const DEFAULT_AI_LABEL = 'AI Support Suggestion — Clinician Verified Only';

const ROLE_NAME: Record<SenderRole, string> = {
  attender: 'Attender',
  emt: 'EMT',
  er_clinician: 'ER Doctor',
  ai_assistant: 'AI note',
  system: 'System',
};

const LANG_NAME: Record<string, string> = { en: 'English', ta: 'Tamil', hi: 'Hindi', mixed: 'Code-switched' };

function langFamily(lang: SpeechLang): AttenderLanguage {
  return lang === 'ta-IN' ? 'ta' : lang === 'hi-IN' ? 'hi' : 'en';
}

function formatClock(totalSec: number): string {
  const s = Math.max(0, Math.round(totalSec));
  return `${Math.floor(s / 60)}:${(s % 60).toString().padStart(2, '0')}`;
}

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
}

function readAutoPlay(): boolean {
  try {
    return window.localStorage.getItem(AUTO_PLAY_KEY) === '1';
  } catch {
    return false;
  }
}

function writeAutoPlay(on: boolean): void {
  try {
    window.localStorage.setItem(AUTO_PLAY_KEY, on ? '1' : '0');
  } catch {
    // Storage can be unavailable (private mode); the toggle then lasts for this page only.
  }
}

// ---------------------------------------------------------------------------------------------
// Inline audio player for a voice bubble
// ---------------------------------------------------------------------------------------------

function AudioClip({ path, duration }: { path: string; duration: number | null }) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [state, setState] = useState<'idle' | 'loading' | 'playing' | 'paused' | 'error'>('idle');
  const [position, setPosition] = useState(0);

  useEffect(() => () => audioRef.current?.pause(), []);

  const toggle = async () => {
    if (state === 'playing') {
      audioRef.current?.pause();
      setState('paused');
      return;
    }
    try {
      if (!audioRef.current) {
        setState('loading');
        const url = await fetchMessageAudioUrl(path);
        const el = new Audio(url);
        el.ontimeupdate = () => setPosition(el.currentTime);
        el.onended = () => {
          setState('idle');
          setPosition(0);
        };
        el.onerror = () => setState('error');
        audioRef.current = el;
      }
      await audioRef.current.play();
      setState('playing');
    } catch {
      setState('error');
    }
  };

  const total = duration ?? audioRef.current?.duration ?? null;
  return (
    <div className="flex items-center gap-2">
      <button
        type="button"
        onClick={() => void toggle()}
        aria-label={state === 'playing' ? 'Pause voice message' : 'Play voice message'}
        className="w-9 h-9 shrink-0 rounded-full bg-slate-950/60 border border-white/15 grid place-items-center hover:bg-slate-950"
      >
        {state === 'loading' ? (
          <Loader2 className="w-4 h-4 animate-spin" />
        ) : state === 'playing' ? (
          <Pause className="w-4 h-4" />
        ) : (
          <Play className="w-4 h-4 ml-0.5" />
        )}
      </button>
      <div className="flex-1 h-1.5 rounded-full bg-white/15 overflow-hidden min-w-[60px]">
        <div
          className="h-full bg-white/70 transition-all"
          style={{ width: total && Number.isFinite(total) && total > 0 ? `${Math.min(100, (position / total) * 100)}%` : '0%' }}
        />
      </div>
      <span className="text-[11px] tabular-nums opacity-80">
        {state === 'error' ? 'unavailable' : total && Number.isFinite(total) ? formatClock(total) : '--:--'}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
// One message bubble
// ---------------------------------------------------------------------------------------------

function MessageBubble({
  message,
  viewer,
  attenderLang,
}: {
  message: CaseMessage;
  viewer: 'emt' | 'er';
  attenderLang: AttenderLanguage;
}) {
  const fromAttenderSide = message.sender_role === 'attender' || message.sender_role === 'emt';
  const own = viewer === 'emt' ? fromAttenderSide : message.sender_role === 'er_clinician';
  // An attender reading an ER message usually needs the translation: open it by default
  const [showTranslation, setShowTranslation] = useState(viewer === 'emt' && message.sender_role === 'er_clinician');

  if (message.message_type === 'acuity_alert' || message.sender_role === 'system') {
    return (
      <li className="flex justify-center">
        <div className="max-w-[92%] flex items-start gap-2 rounded-xl border border-rose-500/60 bg-rose-500/15 px-3 py-2 text-xs text-rose-100">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <div>
            <p className="font-bold">{message.raw_transcript}</p>
            <p className="text-[10px] opacity-75 mt-0.5">{formatTime(message.created_at)}</p>
          </div>
        </div>
      </li>
    );
  }

  if (message.sender_role === 'ai_assistant') {
    return (
      <li className="flex justify-center">
        <div className="max-w-[92%] rounded-xl border border-violet-500/50 bg-violet-500/10 px-3 py-2 text-xs text-violet-100">
          <p className="flex items-center gap-1 font-bold text-[10px] uppercase tracking-wider text-violet-300">
            <Bot className="w-3.5 h-3.5" /> {DEFAULT_AI_LABEL}
          </p>
          <p className="mt-1">{message.raw_transcript}</p>
        </div>
      </li>
    );
  }

  const bubbleStyle = fromAttenderSide
    ? 'bg-amber-500/15 border-amber-500/40 text-amber-50'
    : 'bg-sky-500/15 border-sky-500/40 text-sky-50';
  const translationLabel = fromAttenderSide ? 'English (clinical)' : `For attender (${LANG_NAME[attenderLang] || attenderLang})`;
  const speakTranslation = () => {
    if (fromAttenderSide) {
      void speakInLanguage(message.translated_text || message.raw_transcript || '', 'en');
    } else {
      const text = message.translated_text || message.raw_transcript || '';
      void speakInLanguage(text, message.translated_text ? attenderLang : 'en', message.raw_transcript || undefined);
    }
  };

  return (
    <li className={`flex ${own ? 'justify-end' : 'justify-start'}`}>
      <div className={`max-w-[85%] rounded-2xl border px-3 py-2 space-y-1.5 ${bubbleStyle} ${own ? 'rounded-br-md' : 'rounded-bl-md'}`}>
        <div className="flex items-center gap-2 text-[10px] font-bold uppercase tracking-wider opacity-80">
          <span>{ROLE_NAME[message.sender_role]}</span>
          {message.message_type === 'voice' && <Mic className="w-3 h-3" />}
          {message.detected_language && message.detected_language !== 'en' && (
            <span className="normal-case font-semibold px-1.5 rounded bg-black/25">{LANG_NAME[message.detected_language]}</span>
          )}
          <span className="ml-auto font-medium normal-case">{formatTime(message.created_at)}</span>
        </div>
        {message.audio_url && <AudioClip path={message.audio_url} duration={message.duration_sec} />}
        {message.raw_transcript ? (
          <p className="text-sm leading-snug whitespace-pre-wrap">{message.raw_transcript}</p>
        ) : (
          message.message_type === 'voice' && <p className="text-xs italic opacity-70">Voice clip (no transcript available)</p>
        )}
        <div className="flex items-center gap-2">
          {message.translated_text && (
            <button
              type="button"
              onClick={() => setShowTranslation((v) => !v)}
              aria-expanded={showTranslation}
              className="inline-flex items-center gap-1 text-[11px] font-semibold opacity-80 hover:opacity-100 underline underline-offset-2"
            >
              <Languages className="w-3 h-3" />
              {showTranslation ? 'Hide translation' : 'Show translation'}
            </button>
          )}
          {(message.raw_transcript || message.translated_text) && (
            <button
              type="button"
              onClick={speakTranslation}
              aria-label="Read aloud"
              title="Read aloud"
              className="ml-auto p-1 rounded opacity-70 hover:opacity-100 hover:bg-black/20"
            >
              <Volume2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
        {showTranslation && message.translated_text && (
          <div className="rounded-lg bg-black/25 px-2 py-1.5">
            <p className="text-[10px] font-bold uppercase tracking-wider opacity-70">{translationLabel}</p>
            <p className="text-sm leading-snug">{message.translated_text}</p>
          </div>
        )}
      </div>
    </li>
  );
}

// ---------------------------------------------------------------------------------------------
// Thread
// ---------------------------------------------------------------------------------------------

export interface VoiceThreadProps {
  caseId: string;
  portal: 'emt' | 'er';
  /** Run browser SpeechRecognition alongside the recording (zero-key demo: the backend has no ASR). */
  browserSpeech?: boolean;
  defaultSpeechLang?: SpeechLang;
  onCaseUpdated?: (updated: CasePayload) => void;
  className?: string;
}

export default function VoiceThread({
  caseId,
  portal,
  browserSpeech = true,
  defaultSpeechLang = 'en-IN',
  onCaseUpdated,
  className = '',
}: VoiceThreadProps) {
  const [messages, setMessages] = useState<CaseMessage[]>([]);
  const [suggestions, setSuggestions] = useState<AISuggestion[]>([]);
  const [aiLabel, setAiLabel] = useState(DEFAULT_AI_LABEL);
  const [attenderLang, setAttenderLang] = useState<AttenderLanguage>('en');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [presence, setPresence] = useState<SenderRole | null>(null);
  const [acuityUpdate, setAcuityUpdate] = useState<AcuityUpdate | null>(null);
  const [busySuggestion, setBusySuggestion] = useState<string | null>(null);
  const [prompt, setPrompt] = useState<AISuggestion | null>(null);
  const [composer, setComposer] = useState('');
  const [sending, setSending] = useState(false);
  const [recording, setRecording] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [liveTranscript, setLiveTranscript] = useState('');
  const [speechLang, setSpeechLang] = useState<SpeechLang>(defaultSpeechLang);
  const [speakerRole, setSpeakerRole] = useState<SenderRole>(portal === 'er' ? 'er_clinician' : 'attender');
  const [autoPlay, setAutoPlay] = useState<boolean>(() => portal === 'emt' && readAutoPlay());

  const listRef = useRef<HTMLUListElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const speechRecRef = useRef<SpeechRecLike | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const transcriptRef = useRef('');
  const startedAtRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const pressRef = useRef<{ at: number; startedHere: boolean } | null>(null);
  const recordingRef = useRef(false);
  const playQueueRef = useRef<Promise<void>>(Promise.resolve());
  const autoPlayRef = useRef(autoPlay);
  const attenderLangRef = useRef(attenderLang);
  const promptRef = useRef<AISuggestion | null>(null);
  const presenceTimerRef = useRef<number | null>(null);
  const onCaseUpdatedRef = useRef(onCaseUpdated);
  const messagesRef = useRef<CaseMessage[]>([]);
  messagesRef.current = messages;
  autoPlayRef.current = autoPlay;
  attenderLangRef.current = attenderLang;
  promptRef.current = prompt;
  onCaseUpdatedRef.current = onCaseUpdated;

  const ownSide = useCallback(
    (role: SenderRole) => (portal === 'er' ? role === 'er_clinician' : role === 'attender' || role === 'emt'),
    [portal],
  );

  const load = useCallback(async () => {
    try {
      const convo = await fetchConversation(caseId);
      setMessages(convo.messages);
      setSuggestions(convo.suggestions);
      setAiLabel(convo.ai_label || DEFAULT_AI_LABEL);
      setAttenderLang(convo.attender_language);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load the conversation');
    } finally {
      setLoading(false);
    }
  }, [caseId]);

  useEffect(() => {
    setLoading(true);
    setMessages([]);
    setSuggestions([]);
    setAcuityUpdate(null);
    setPresence(null);
    setPrompt(null);
    void load();
  }, [load]);

  // Keep the newest message in view
  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages.length]);

  // Auto-hide the acuity banner after 30 s
  useEffect(() => {
    if (!acuityUpdate) return;
    const t = window.setTimeout(() => setAcuityUpdate(null), 30000);
    return () => window.clearTimeout(t);
  }, [acuityUpdate]);

  /** Hands-free: play an incoming ER voice clip, then speak its translation; ER text is spoken. */
  const enqueueAutoPlay = useCallback((m: CaseMessage) => {
    playQueueRef.current = playQueueRef.current.then(async () => {
      try {
        if (m.audio_url) {
          const url = await fetchMessageAudioUrl(m.audio_url);
          await new Promise<void>((resolve) => {
            const el = new Audio(url);
            el.onended = () => resolve();
            el.onerror = () => resolve();
            el.play().catch(() => resolve());
          });
          if (m.translated_text) await speakInLanguage(m.translated_text, attenderLangRef.current, m.raw_transcript || undefined);
        } else if (m.translated_text) {
          await speakInLanguage(m.translated_text, attenderLangRef.current, m.raw_transcript || undefined);
        } else if (m.raw_transcript) {
          await speakInLanguage(m.raw_transcript, 'en');
        }
      } catch {
        // Playback is best effort
      }
    });
  }, []);

  const upsertMessage = useCallback((m: CaseMessage) => {
    setMessages((prev) => {
      const idx = prev.findIndex((x) => x.id === m.id);
      if (idx === -1) return [...prev, m].sort((a, b) => a.created_at.localeCompare(b.created_at));
      const copy = [...prev];
      copy[idx] = m;
      return copy;
    });
  }, []);

  const handleEvent = useCallback(
    (evt: ConversationEvent) => {
      switch (evt.event) {
        case 'message.created': {
          const m = evt.data;
          const isNew = !messagesRef.current.some((x) => x.id === m.id);
          upsertMessage(m);
          setPresence((p) => (p === m.sender_role ? null : p));
          if (m.message_type === 'acuity_alert' && portal === 'er') playErChime(true);
          if (isNew && portal === 'emt' && m.sender_role === 'er_clinician' && autoPlayRef.current) enqueueAutoPlay(m);
          break;
        }
        case 'message.updated':
          upsertMessage(evt.data);
          break;
        case 'suggestions.updated': {
          // Follows the attender's latest language (they may switch from English to Tamil mid-call)
          if (evt.data.attender_language) setAttenderLang(evt.data.attender_language);
          const target = portal === 'er' ? 'er_clinician' : 'attender';
          if (evt.data.target_role === target) {
            setSuggestions(evt.data.suggestions);
            if (evt.data.ai_label) setAiLabel(evt.data.ai_label);
          }
          break;
        }
        case 'case.acuity_updated':
          if (evt.data.acuity_changed) setAcuityUpdate(evt.data);
          if (evt.data.case) onCaseUpdatedRef.current?.(evt.data.case);
          break;
        case 'case.updated':
          if (evt.data.case) onCaseUpdatedRef.current?.(evt.data.case);
          break;
        case 'presence.recording':
          if (ownSide(evt.data.role)) break;
          if (presenceTimerRef.current) window.clearTimeout(presenceTimerRef.current);
          if (evt.data.is_recording) {
            setPresence(evt.data.role);
            // Safety net if the "stopped" event is lost
            presenceTimerRef.current = window.setTimeout(() => setPresence(null), (MAX_CLIP_SEC + 10) * 1000);
          } else {
            setPresence(null);
          }
          break;
        default:
          break;
      }
    },
    [enqueueAutoPlay, ownSide, portal, upsertMessage],
  );

  const { connected, send: sendWs } = useConversationSocket(caseId, handleEvent, load);

  const targetLanguage = useMemo<AttenderLanguage | null>(() => {
    if (portal === 'er') return attenderLang;
    const fam = langFamily(speechLang);
    return fam === 'en' ? null : fam;
  }, [attenderLang, portal, speechLang]);

  // -------------------------------------------------------------------------------------------
  // Sending
  // -------------------------------------------------------------------------------------------

  const sendVoice = useCallback(
    async (blob: Blob | null, extension: string, transcript: string, durationSec: number) => {
      setSending(true);
      setError(null);
      try {
        const msg = await sendVoiceMessage(caseId, {
          audio: blob,
          extension,
          transcript,
          senderRole: speakerRole,
          targetLanguage,
          durationSec,
          speechLang,
          suggestionId: promptRef.current?.id,
        });
        upsertMessage(msg);
        setPrompt(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Voice message failed to send');
      } finally {
        setSending(false);
      }
    },
    [caseId, speakerRole, speechLang, targetLanguage, upsertMessage],
  );

  const sendText = useCallback(
    async (text: string, suggestion?: AISuggestion) => {
      if (!text.trim() && !suggestion) return;
      setSending(true);
      setError(null);
      try {
        const msg = await sendTextMessage(caseId, {
          text: suggestion ? undefined : text,
          senderRole: speakerRole,
          suggestionId: suggestion?.id ?? promptRef.current?.id,
          targetLanguage,
        });
        upsertMessage(msg);
        if (!suggestion) setComposer('');
        setPrompt(null);
        if (suggestion) setSuggestions((prev) => prev.filter((s) => s.id !== suggestion.id));
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Message failed to send');
      } finally {
        setSending(false);
      }
    },
    [caseId, speakerRole, targetLanguage, upsertMessage],
  );

  const handleSendSuggestion = async (s: AISuggestion) => {
    setBusySuggestion(s.id);
    try {
      await sendText('', s);
    } finally {
      setBusySuggestion(null);
    }
  };

  const handleUseAsPrompt = (s: AISuggestion) => {
    setPrompt(s);
    if (portal === 'emt') {
      // Hands-free: read the prompt to the attender in their language
      void unlockAudio();
      void speakInLanguage(s.translated_suggestion || s.suggestion_text, s.translated_suggestion ? attenderLang : 'en', s.suggestion_text);
    }
  };

  const handleDismiss = async (s: AISuggestion) => {
    setBusySuggestion(s.id);
    setSuggestions((prev) => prev.filter((x) => x.id !== s.id));
    if (prompt?.id === s.id) setPrompt(null);
    try {
      await dismissSuggestion(caseId, s.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not dismiss suggestion');
      void load();
    } finally {
      setBusySuggestion(null);
    }
  };

  // -------------------------------------------------------------------------------------------
  // Recording (MediaRecorder + browser SpeechRecognition for the zero-key transcript)
  // -------------------------------------------------------------------------------------------

  const cleanupRecording = useCallback(() => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    try {
      speechRecRef.current?.stop();
    } catch {
      // ignore
    }
    speechRecRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    recorderRef.current = null;
    recordingRef.current = false;
    setRecording(false);
  }, []);

  useEffect(
    () => () => {
      if (recordingRef.current) sendWs({ event: 'presence.recording', data: { is_recording: false } });
      try {
        recorderRef.current?.stop();
      } catch {
        // ignore
      }
      cleanupRecording();
    },
    [cleanupRecording, sendWs],
  );

  const finishRecording = useCallback(
    (blob: Blob | null, extension: string) => {
      const durationSec = (Date.now() - startedAtRef.current) / 1000;
      // Give the recognizer a moment to deliver its final words
      window.setTimeout(() => {
        const transcript = transcriptRef.current.trim();
        cleanupRecording();
        setLiveTranscript('');
        if ((!blob || blob.size === 0) && !transcript) {
          setError("Didn't catch that. Hold the button and speak, or type below.");
          return;
        }
        void sendVoice(blob && blob.size > 0 ? blob : null, extension, transcript, durationSec);
      }, speechRecRef.current ? 450 : 0);
    },
    [cleanupRecording, sendVoice],
  );

  const stopRecording = useCallback(() => {
    if (!recordingRef.current) return;
    recordingRef.current = false;
    sendWs({ event: 'presence.recording', data: { is_recording: false, role: speakerRole } });
    const rec = recorderRef.current;
    if (rec && rec.state === 'recording') {
      rec.stop(); // onstop -> finishRecording
    } else {
      finishRecording(null, 'webm');
    }
  }, [finishRecording, sendWs, speakerRole]);

  const startRecording = useCallback(async () => {
    if (recordingRef.current || sending) return;
    setError(null);
    void unlockAudio();
    chunksRef.current = [];
    transcriptRef.current = '';
    setLiveTranscript('');

    let stream: MediaStream | null = null;
    if (navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined') {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
      } catch {
        stream = null;
      }
    }

    const SpeechCtor = browserSpeech
      ? (window as unknown as { SpeechRecognition?: new () => SpeechRecLike }).SpeechRecognition ||
        (window as unknown as { webkitSpeechRecognition?: new () => SpeechRecLike }).webkitSpeechRecognition
      : undefined;
    if (SpeechCtor) {
      try {
        const rec = new SpeechCtor();
        rec.continuous = true;
        rec.interimResults = true;
        rec.lang = speechLang;
        let committed = '';
        rec.onresult = (ev) => {
          let full = committed;
          for (let i = 0; i < ev.results.length; i++) full += (full ? ' ' : '') + ev.results[i][0].transcript;
          const cleaned = full.replace(/\s+/g, ' ').trim();
          transcriptRef.current = cleaned;
          setLiveTranscript(cleaned);
        };
        rec.onend = () => {
          if (recordingRef.current) {
            committed = transcriptRef.current;
            try {
              rec.start();
            } catch {
              // already stopping
            }
          }
        };
        rec.onerror = () => {
          // Keep recording audio even if the recognizer fails
        };
        rec.start();
        speechRecRef.current = rec;
      } catch {
        speechRecRef.current = null;
      }
    }

    if (!stream && !speechRecRef.current) {
      setError('Microphone unavailable here. Type your message below instead.');
      return;
    }

    const { mimeType, extension } = detectRecorderFormat();
    if (stream) {
      streamRef.current = stream;
      try {
        const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunksRef.current.push(ev.data);
        };
        recorder.onstop = () => {
          const type = recorder.mimeType || mimeType || 'audio/webm';
          finishRecording(new Blob(chunksRef.current, { type }), extension);
        };
        recorder.start(250);
        recorderRef.current = recorder;
      } catch {
        recorderRef.current = null;
      }
    }

    recordingRef.current = true;
    startedAtRef.current = Date.now();
    setElapsed(0);
    setRecording(true);
    sendWs({ event: 'presence.recording', data: { is_recording: true, role: speakerRole } });
    timerRef.current = window.setInterval(() => {
      const sec = (Date.now() - startedAtRef.current) / 1000;
      setElapsed(sec);
      if (sec >= MAX_CLIP_SEC) stopRecording();
    }, 200);
  }, [browserSpeech, finishRecording, sendWs, sending, speakerRole, speechLang, stopRecording]);

  // Tap to start / tap to stop, or press-and-hold (push-to-talk): releasing after a hold stops.
  const onPointerDown = (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    if (recordingRef.current) {
      pressRef.current = null;
      stopRecording();
      return;
    }
    pressRef.current = { at: Date.now(), startedHere: true };
    void startRecording();
  };
  const onPointerUp = () => {
    const press = pressRef.current;
    pressRef.current = null;
    if (press?.startedHere && recordingRef.current && Date.now() - press.at >= HOLD_TO_TALK_MS) stopRecording();
  };
  const onKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === ' ' || e.key === 'Enter') {
      e.preventDefault();
      if (recordingRef.current) stopRecording();
      else void startRecording();
    }
  };

  const toggleAutoPlay = () => {
    const next = !autoPlay;
    setAutoPlay(next);
    writeAutoPlay(next);
    if (next) void unlockAudio();
  };

  const presenceText = presence ? `${presence === 'er_clinician' ? 'ER Doctor' : ROLE_NAME[presence]} is recording…` : null;
  const promptText = prompt
    ? portal === 'emt'
      ? prompt.translated_suggestion || prompt.suggestion_text
      : prompt.suggestion_text
    : null;

  return (
    <section
      className={`rounded-2xl bg-slate-900/90 border border-slate-800 p-3 space-y-3 ${className}`}
      aria-label="Live voice conversation"
    >
      <header className="flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-extrabold uppercase tracking-wider text-sky-300">
          {portal === 'er' ? 'Talk to ambulance' : 'Talk to ER doctor'}
        </h2>
        <span
          className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
            connected ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-400'
          }`}
        >
          {connected ? 'LIVE' : 'Reconnecting'}
        </span>
        {portal === 'emt' && (
          <button
            type="button"
            role="switch"
            aria-checked={autoPlay}
            onClick={toggleAutoPlay}
            className={`ml-auto inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-bold border ${
              autoPlay ? 'bg-emerald-500 text-slate-950 border-emerald-400' : 'bg-slate-950 text-slate-300 border-slate-700'
            }`}
          >
            <Headphones className="w-3.5 h-3.5" /> Auto-Play ER Voice {autoPlay ? 'ON' : 'OFF'}
          </button>
        )}
        {portal === 'er' && attenderLang !== 'en' && (
          <span className="ml-auto text-[11px] font-semibold px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300">
            Attender speaks {LANG_NAME[attenderLang]}: your messages are translated
          </span>
        )}
      </header>

      {presenceText && (
        <p className="flex items-center gap-2 text-xs font-semibold text-rose-300" aria-live="polite">
          <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
          {presenceText}
        </p>
      )}

      <ul
        ref={listRef}
        className="max-h-80 min-h-[120px] overflow-y-auto space-y-2 pr-1"
        aria-live="polite"
        aria-label="Conversation messages"
      >
        {loading && <li className="text-xs text-slate-500">Loading conversation…</li>}
        {!loading && messages.length === 0 && (
          <li className="text-xs text-slate-500 text-center py-6">
            {portal === 'er'
              ? 'No messages yet. Ask the ambulance a question by voice or tap a suggestion.'
              : 'No messages yet. Hold the mic to talk to the ER doctor.'}
          </li>
        )}
        {messages.map((m) => (
          <MessageBubble key={m.id} message={m} viewer={portal} attenderLang={attenderLang} />
        ))}
      </ul>

      <CopilotBar
        viewer={portal}
        aiLabel={aiLabel}
        suggestions={suggestions}
        busyId={busySuggestion}
        acuityUpdate={acuityUpdate}
        onCloseAcuity={() => setAcuityUpdate(null)}
        onSend={(s) => void handleSendSuggestion(s)}
        onUseAsPrompt={handleUseAsPrompt}
        onDismiss={(s) => void handleDismiss(s)}
      />

      {promptText && (
        <div className="flex items-start gap-2 rounded-xl border border-violet-500/50 bg-violet-500/10 px-3 py-2">
          <p className="text-xs text-violet-100 flex-1">
            <span className="font-bold">Prompt:</span> {promptText}
            <span className="block text-[10px] opacity-70">Record your reply, or type it below.</span>
          </p>
          <button type="button" onClick={() => setPrompt(null)} aria-label="Clear prompt" className="p-1 rounded hover:bg-white/10">
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {error && (
        <p role="alert" className="text-xs text-rose-300">
          {error}
        </p>
      )}

      {/* Composer */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          onPointerDown={onPointerDown}
          onPointerUp={onPointerUp}
          onPointerLeave={onPointerUp}
          onKeyDown={onKeyDown}
          onContextMenu={(e) => e.preventDefault()}
          disabled={sending}
          aria-pressed={recording}
          aria-label={recording ? 'Stop recording and send' : 'Record a voice message (tap, or press and hold)'}
          className={`relative w-20 h-20 shrink-0 rounded-full grid place-items-center text-white font-bold shadow-lg touch-none select-none transition ${
            recording ? 'bg-rose-600 ring-4 ring-rose-500/40 animate-pulse' : 'bg-sky-600 hover:bg-sky-500'
          } disabled:opacity-50`}
        >
          {sending ? <Loader2 className="w-8 h-8 animate-spin" /> : recording ? <Square className="w-8 h-8" /> : <Mic className="w-9 h-9" />}
        </button>
        <div className="flex-1 min-w-0 space-y-1.5">
          {recording ? (
            <div aria-live="polite">
              <p className="flex items-center gap-2 text-sm font-bold text-rose-300">
                <span className="w-2.5 h-2.5 rounded-full bg-rose-500 animate-pulse" /> Recording {formatClock(elapsed)}
                <span className="text-[10px] font-medium text-slate-400">tap to send</span>
              </p>
              <p className="text-xs text-slate-300 truncate">{liveTranscript || 'Listening…'}</p>
            </div>
          ) : (
            <form
              className="flex items-center gap-1.5"
              onSubmit={(e) => {
                e.preventDefault();
                void sendText(composer);
              }}
            >
              <input
                value={composer}
                onChange={(e) => setComposer(e.target.value)}
                placeholder={portal === 'er' ? 'Type a question…' : 'Type a message…'}
                maxLength={1000}
                className="flex-1 min-w-0 px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-sm"
                aria-label="Message text"
              />
              <button
                type="submit"
                disabled={sending || !composer.trim()}
                aria-label="Send text message"
                className="p-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 disabled:opacity-40"
              >
                <Send className="w-4 h-4" />
              </button>
            </form>
          )}
          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <label className="flex items-center gap-1 text-slate-400">
              <Languages className="w-3 h-3" />
              <select
                value={speechLang}
                onChange={(e) => setSpeechLang(e.target.value as SpeechLang)}
                disabled={recording}
                className="bg-slate-950 border border-slate-700 rounded px-1 py-0.5 text-slate-200"
                aria-label="Speech language"
              >
                <option value="en-IN">English</option>
                <option value="ta-IN">தமிழ் Tamil</option>
                <option value="hi-IN">हिंदी Hindi</option>
              </select>
            </label>
            {portal === 'emt' && (
              <div className="flex rounded-lg overflow-hidden border border-slate-700" role="group" aria-label="Speaking as">
                {(['attender', 'emt'] as const).map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setSpeakerRole(r)}
                    disabled={recording}
                    aria-pressed={speakerRole === r}
                    className={`px-2 py-0.5 font-bold ${speakerRole === r ? 'bg-amber-500 text-slate-950' : 'bg-slate-950 text-slate-300'}`}
                  >
                    {ROLE_NAME[r]}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
