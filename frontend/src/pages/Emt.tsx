import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Mic,
  MicOff,
  RefreshCw,
  Send,
  Upload,
  Wifi,
  WifiOff,
} from 'lucide-react';
import {
  backendReachable,
  confirmVitalsTap,
  fetchCase,
  fetchHealth,
  type HealthStatus,
  patchVitals,
  PIPELINE_TIMEOUT_MS,
  applyPipelineTimeoutFor,
  RequestTimeoutError,
  submitTextHandover,
  uploadEnrouteUpdate,
  uploadFollowupAnswer,
  uploadHandover,
  uploadReadbackReply,
} from '../lib/api';
import { detectRecorderFormat, speakPrompt, speakText, unlockAudio } from '../lib/audio';
import { buildSmsHref, encodeSmsPacket, erSmsNumberConfigured } from '../lib/sms';
import { useCaseSocket } from '../hooks/useCaseSocket';
import type { AvpuCode, CasePayload, FollowUpPrompt, Readback } from '../types/handover';
import SignOutButton from '../auth/SignOutButton';
import VoiceThread from '../components/VoiceThread';

type RecordIntent = 'initial' | 'answer' | 'update' | 'confirm';
type ConnStatus = 'idle' | 'recording' | 'processing' | 'retrying' | 'offline';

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

// Manual toggle: recording runs until the paramedic taps STOP. The cap only stops a mic that was
// left on by mistake (and keeps uploads well under the 25 MB speech-to-text limit).
const SAFETY_MAX_RECORD_SEC = 300;

function formatElapsed(totalSec: number): string {
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${m}:${s.toString().padStart(2, '0')}`;
}

type SpeechLang = 'en-IN' | 'ta-IN' | 'hi-IN';

export default function EmtPage() {
  const [activeCase, setActiveCase] = useState<CasePayload | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [speechLang, setSpeechLang] = useState<SpeechLang>('en-IN');
  const [status, setStatus] = useState<ConnStatus>('idle');
  const [statusNote, setStatusNote] = useState<string>('Tap to speak your patient handover');
  const [isOnline, setIsOnline] = useState<boolean>(navigator.onLine);
  const [audioLevel, setAudioLevel] = useState<number>(0);
  const [elapsedSec, setElapsedSec] = useState<number>(0);
  const [liveTranscript, setLiveTranscript] = useState<string>('');
  const [manualText, setManualText] = useState<string>('');
  const [pendingFollowup, setPendingFollowup] = useState<FollowUpPrompt | null>(null);
  const [smsPacket, setSmsPacket] = useState<string | null>(null);
  const [bayReadyBanner, setBayReadyBanner] = useState<string | null>(null);
  const [editingChip, setEditingChip] = useState<string | null>(null);
  const [chipDraft, setChipDraft] = useState<string>('');

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const speechRecRef = useRef<SpeechRecLike | null>(null);
  const liveTranscriptRef = useRef<string>('');
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const intentRef = useRef<RecordIntent>('initial');
  const timerRef = useRef<number | null>(null);
  const levelRafRef = useRef<number | null>(null);
  const activeCaseRef = useRef<CasePayload | null>(null);
  const pendingFollowupRef = useRef<FollowUpPrompt | null>(null);
  activeCaseRef.current = activeCase;
  pendingFollowupRef.current = pendingFollowup;

  useEffect(() => {
    void fetchHealth()
      .then((h) => {
        applyPipelineTimeoutFor(h);
        setHealth(h);
      })
      .catch(() => null);
    const onOnline = () => setIsOnline(true);
    const onOffline = () => {
      setIsOnline(false);
      setStatus('offline');
    };
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  const refreshCaseState = useCallback(async () => {
    const current = activeCaseRef.current;
    if (!current) return;
    try {
      const latest = await fetchCase(current.id);
      setActiveCase(latest);
      if (latest.status === 'bay_ready' && latest.bay_number) {
        setBayReadyBanner(latest.bay_number);
      }
    } catch {
      // Ignore transient refresh failure
    }
  }, []);

  const wsConnected = useCaseSocket<{ case_id?: string; bay_number?: string; case?: CasePayload }>(
    activeCase ? `/ws/emt/${activeCase.id}` : null,
    (msg) => {
      if (msg.event === 'bay.ready' && msg.data.bay_number) {
        setBayReadyBanner(msg.data.bay_number);
        if (msg.data.case) setActiveCase(msg.data.case);
        void speakPrompt('bay_ready', 'en', `ER Bay ${msg.data.bay_number} confirmed ready`);
      }
    },
    refreshCaseState,
  );

  const stopTracks = useCallback(() => {
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (levelRafRef.current) {
      window.cancelAnimationFrame(levelRafRef.current);
      levelRafRef.current = null;
    }
    try {
      speechRecRef.current?.stop();
    } catch {
      // Ignore speech recognition stop errors
    }
    speechRecRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setAudioLevel(0);
  }, []);

  const triggerOfflineSms = useCallback((caseObj: CasePayload | null, reason: string) => {
    setStatus('offline');
    setStatusNote(reason);
    const fallbackAtmist = caseObj?.atmist ?? {
      age: null,
      sex: null,
      time_of_onset_min: null,
      mechanism_or_complaint: 'emergency handover',
      injuries_findings: [],
      vitals: {
        sbp: null,
        dbp: null,
        hr: null,
        rr: null,
        spo2: null,
        on_oxygen: null,
        temp_c: null,
        avpu: null,
        gcs: null,
        glucose_mgdl: null,
      },
      treatments: [],
      allergies: null,
      eta_min: null,
      language_detected: 'en',
    };
    const esi = caseObj?.scoring.esi.level ?? 2;
    setSmsPacket(encodeSmsPacket(fallbackAtmist, esi, caseObj?.id));
  }, []);

  /** Read the numbers back, then ask "correct?" in the paramedic's language */
  const speakReadback = useCallback(async (rb: Readback) => {
    await speakText(rb.text);
    await speakPrompt(rb.question_id, rb.language, rb.prompt_text, rb.prompt_text_en);
  }, []);

  const speakFollowup = useCallback(async (f: FollowUpPrompt) => {
    await speakPrompt(f.question_id, f.language, f.prompt_text, f.prompt_text_en);
  }, []);

  const submitAudioBlob = useCallback(
    async (blob: Blob, extension: string, intent: RecordIntent, transcriptHint: string) => {
      const current = activeCaseRef.current;
      const followup = pendingFollowupRef.current;

      if (!navigator.onLine) {
        triggerOfflineSms(current, 'Offline detected: 2G SMS packet prepared');
        return;
      }

      setStatus('processing');
      setStatusNote(intent === 'initial' ? 'Transcribing & extracting ATMIST...' : 'Updating case...');
      setSmsPacket(null);

      try {
        let resp;
        const filename = `handover.${extension}`;
        if (intent === 'confirm' && current) {
          resp = await uploadReadbackReply(current.id, blob, filename, PIPELINE_TIMEOUT_MS, transcriptHint);
        } else if (intent === 'answer' && current) {
          resp = await uploadFollowupAnswer(
            current.id,
            blob,
            filename,
            followup?.question_id,
            PIPELINE_TIMEOUT_MS,
            transcriptHint,
          );
        } else if (intent === 'update' && current) {
          resp = await uploadEnrouteUpdate(current.id, blob, filename, PIPELINE_TIMEOUT_MS, transcriptHint);
        } else {
          resp = await uploadHandover(blob, filename, PIPELINE_TIMEOUT_MS, transcriptHint);
        }

        setActiveCase(resp.case);
        setPendingFollowup(resp.followup);
        setStatus('idle');
        setStatusNote(
          `Synced via ${resp.case.asr_provider || 'ASR'} (${resp.case.latency_ms ?? '-'} ms)`,
        );

        // Voice loop: read the numbers back first; the follow-up question comes after they are confirmed
        const rb = resp.case.readback;
        if (intent === 'confirm') {
          if (resp.ack_text) await speakText(resp.ack_text);
          if (resp.case.vitals_confirmed && resp.followup) void speakFollowup(resp.followup);
        } else if ((intent === 'initial' || intent === 'update') && rb) {
          void speakReadback(rb);
        } else if (resp.followup && intent === 'initial') {
          void speakFollowup(resp.followup);
        }
      } catch (err) {
        if (err instanceof RequestTimeoutError || err instanceof TypeError) {
          // A slow AI provider is not the same as no network: only fall back to SMS when the
          // backend itself cannot be reached.
          setStatus('retrying');
          setStatusNote('Checking connection...');
          if (await backendReachable()) {
            setStatus('idle');
            setStatusNote('Server is slow but reachable. The ER board may already show this case; record again if not.');
            if (current) void refreshCaseState();
          } else {
            triggerOfflineSms(current, 'Backend unreachable: 2G SMS packet ready');
          }
        } else {
          setStatus('idle');
          setStatusNote(err instanceof Error ? err.message : 'Upload failed');
        }
      }
    },
    [triggerOfflineSms, refreshCaseState, speakReadback, speakFollowup],
  );

  const startRecording = useCallback(
    async (intent: RecordIntent) => {
      if (status === 'recording') return;
      await unlockAudio();

      if (!navigator.mediaDevices?.getUserMedia) {
        setStatusNote('Microphone API requires HTTPS. Use "Upload Clip" or text box below.');
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            noiseSuppression: true,
            echoCancellation: true,
            autoGainControl: true,
          },
        });
        streamRef.current = stream;
        intentRef.current = intent;
        chunksRef.current = [];
        liveTranscriptRef.current = '';
        setLiveTranscript('');

        // Only run browser SpeechRecognition when cloud Whisper/Gemini keys are NOT configured
        // Browser speech recognition is off whenever the backend transcribes the audio itself (cloud
        // Whisper or local Whisper). In local-AI mode this also keeps audio on the machine: Chrome's
        // recognizer sends audio to Google.
        const hasCloudAi = Boolean(health?.groq_configured || health?.gemini_configured || health?.local_asr);
        const SpeechCtor = hasCloudAi
          ? undefined
          : (window as unknown as { SpeechRecognition?: new () => SpeechRecLike }).SpeechRecognition ||
            (window as unknown as { webkitSpeechRecognition?: new () => SpeechRecLike }).webkitSpeechRecognition;

        if (SpeechCtor) {
          try {
            const rec = new SpeechCtor();
            rec.continuous = true;
            rec.interimResults = true;
            rec.lang = speechLang;
            let committed = '';
            rec.onresult = (ev) => {
              let full = committed;
              for (let i = 0; i < ev.results.length; i++) {
                full += (full ? ' ' : '') + ev.results[i][0].transcript;
              }
              const cleaned = full.replace(/\s+/g, ' ').trim();
              liveTranscriptRef.current = cleaned;
              setLiveTranscript(cleaned);
            };
            rec.onend = () => {
              if (mediaRecorderRef.current?.state === 'recording') {
                committed = liveTranscriptRef.current;
                try {
                  rec.start();
                } catch {
                  // Ignore if already stopping
                }
              }
            };
            rec.onerror = () => {
              // Ignore browser speech errors when cloud Whisper is primary
            };
            rec.start();
            speechRecRef.current = rec;
          } catch {
            speechRecRef.current = null;
          }
        }

        const { mimeType, extension } = detectRecorderFormat();
        const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
        mediaRecorderRef.current = recorder;

        // Live audio level meter
        const audioCtx = new (window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext)();
        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 256;
        source.connect(analyser);
        const dataArray = new Uint8Array(analyser.frequencyBinCount);
        const updateLevel = () => {
          analyser.getByteTimeDomainData(dataArray);
          let peak = 0;
          for (let i = 0; i < dataArray.length; i++) {
            const amp = Math.abs(dataArray[i] - 128) / 128;
            if (amp > peak) peak = amp;
          }
          setAudioLevel(Math.min(100, Math.round(peak * 180)));
          levelRafRef.current = window.requestAnimationFrame(updateLevel);
        };
        updateLevel();

        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunksRef.current.push(ev.data);
        };

        recorder.onstop = () => {
          const hint = liveTranscriptRef.current;
          stopTracks();
          void audioCtx.close();
          const finalMime = recorder.mimeType || mimeType || 'audio/webm';
          const blob = new Blob(chunksRef.current, { type: finalMime });
          if (blob.size > 0) {
            void submitAudioBlob(blob, extension, intentRef.current, hint);
          } else {
            setStatus('idle');
          }
        };

        recorder.start(250);
        setStatus('recording');
        setElapsedSec(0);
        setStatusNote(
          intent === 'confirm'
            ? 'Say "correct", or the right number (e.g. "pulse 128")... tap STOP when done'
            : intent === 'answer'
            ? 'Listening for follow-up answer... tap STOP when done'
            : intent === 'update'
              ? 'Listening for en-route update... tap STOP when done'
              : 'Listening... speak naturally, then tap STOP',
        );

        timerRef.current = window.setInterval(() => {
          setElapsedSec((prev) => {
            const next = prev + 1;
            if (next >= SAFETY_MAX_RECORD_SEC && recorder.state === 'recording') {
              recorder.stop();
            }
            return next;
          });
        }, 1000);
      } catch {
        setStatus('idle');
        setStatusNote('Microphone permission denied or unavailable.');
      }
    },
    [health, speechLang, status, stopTracks, submitAudioBlob],
  );

  const stopRecording = useCallback(() => {
    const rec = mediaRecorderRef.current;
    if (rec && rec.state === 'recording') {
      rec.stop();
    }
  }, []);

  const handlePrimaryTap = () => {
    if (status === 'recording') {
      stopRecording();
    } else if (status !== 'processing') {
      void startRecording('initial');
    }
  };

  const handleFileUpload = (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const ext = file.name.split('.').pop() || 'webm';
    void submitAudioBlob(file, ext, activeCase ? 'update' : 'initial', '');
    ev.target.value = '';
  };

  const handleTextSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!manualText.trim()) return;
    setStatus('processing');
    try {
      const res = await submitTextHandover({
        transcript: manualText.trim(),
        case_id: null,
        mode: 'initial',
      });
      setActiveCase(res.case);
      setPendingFollowup(res.followup);
      setManualText('');
      if (res.case.readback) void speakReadback(res.case.readback);
      setStatus('idle');
      setStatusNote(`Parsed text handover (${res.case.id})`);
    } catch (err) {
      setStatus('idle');
      setStatusNote(err instanceof Error ? err.message : 'Failed to parse handover');
    }
  };

  const handleConfirmTap = async () => {
    if (!activeCase) return;
    try {
      const res = await confirmVitalsTap(activeCase.id);
      setActiveCase(res.case);
      setPendingFollowup(res.followup);
      setStatusNote('Vitals confirmed');
      if (res.followup) void speakFollowup(res.followup);
    } catch {
      setStatusNote('Could not confirm: check the connection');
    }
  };

  const saveChipEdit = async (field: string) => {
    if (!activeCase) return;
    const parsedNum = Number(chipDraft);
    const vitalsPatch: Record<string, unknown> = {};
    let etaPatch: number | undefined;

    if (field === 'avpu') {
      const code = chipDraft.trim().toUpperCase().slice(0, 1) as AvpuCode;
      if (['A', 'C', 'V', 'P', 'U'].includes(code)) vitalsPatch.avpu = code;
    } else if (field === 'eta_min') {
      if (!Number.isNaN(parsedNum)) etaPatch = parsedNum;
    } else if (!Number.isNaN(parsedNum)) {
      vitalsPatch[field] = parsedNum;
    }

    setEditingChip(null);
    if (!navigator.onLine) {
      const updated = structuredClone(activeCase);
      Object.assign(updated.atmist.vitals, vitalsPatch);
      if (etaPatch !== undefined) updated.atmist.eta_min = etaPatch;
      setActiveCase(updated);
      setSmsPacket(encodeSmsPacket(updated.atmist, updated.scoring.esi.level, updated.id));
      return;
    }

    try {
      const res = await patchVitals(activeCase.id, { vitals: vitalsPatch, eta_min: etaPatch });
      setActiveCase(res.case);
    } catch {
      if (await backendReachable()) {
        setStatusNote('Correction not saved: server error. Try again.');
      } else {
        // Offline: keep the correction on the phone and put it in the SMS packet
        const updated = structuredClone(activeCase);
        Object.assign(updated.atmist.vitals, vitalsPatch);
        if (etaPatch !== undefined) updated.atmist.eta_min = etaPatch;
        setActiveCase(updated);
        triggerOfflineSms(updated, 'Backend unreachable: 2G SMS updated with your correction');
      }
    }
  };

  const v = activeCase?.atmist.vitals;
  const usingLocalAi = Boolean(health && !health.groq_configured && !health.gemini_configured && health.local_asr);
  const usingLocalBrowserMode = health && !health.groq_configured && !health.gemini_configured && !health.local_asr;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col justify-between p-4 max-w-md mx-auto select-none">
      {/* Full-screen Bay Ready Banner */}
      {bayReadyBanner && (
        <div className="fixed inset-0 z-50 bg-emerald-600 text-slate-950 flex flex-col items-center justify-center p-6 text-center animate-pulse">
          <CheckCircle2 className="w-24 h-24 mb-4" />
          <p className="text-xl font-bold uppercase tracking-widest">ER Confirmation</p>
          <h1 className="text-5xl font-black mt-2">BAY {bayReadyBanner} READY</h1>
          <p className="text-lg font-medium mt-3">Proceed directly to Bay {bayReadyBanner}</p>
          <button
            type="button"
            onClick={() => setBayReadyBanner(null)}
            className="mt-8 px-8 py-4 rounded-2xl bg-slate-950 text-emerald-300 text-lg font-bold"
          >
            Acknowledge
          </button>
        </div>
      )}

      {/* Top Status Bar */}
      <header className="flex items-center justify-between gap-2 pb-3 border-b border-slate-800">
        <div>
          <h1 className="text-lg font-bold tracking-tight text-amber-400">GoldenHour EMT</h1>
          <p className="text-xs text-slate-400">
            {activeCase ? `Case ${activeCase.id}` : 'Ready for voice handover'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {activeCase && (
            <span
              className={`px-2 py-1 rounded-full text-xs font-semibold ${
                wsConnected ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-400'
              }`}
            >
              {wsConnected ? 'WS Live' : 'WS Reconnecting'}
            </span>
          )}
          <span
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold ${
              isOnline && status !== 'offline'
                ? 'bg-sky-500/20 text-sky-300'
                : 'bg-rose-500/20 text-rose-300'
            }`}
          >
            {isOnline && status !== 'offline' ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
            {isOnline && status !== 'offline' ? 'Online' : 'Offline 2G'}
          </span>
          <SignOutButton />
        </div>
      </header>

      {usingLocalAi && (
        <div className="mt-3 rounded-xl bg-violet-500/10 border border-violet-500/40 px-3 py-2 text-xs text-violet-200">
          <strong>Local AI Active:</strong> on-device Whisper speech-to-text
          {health?.local_llm ? ` + ${health.local_llm_model ?? 'local LLM'} extraction` : ' + rule-based extraction'}.
          No API keys, and speech is transcribed on this machine. Each handover takes ~15–30 s on a laptop CPU; you can also type below.
        </div>
      )}

      {health && !usingLocalBrowserMode && !usingLocalAi && (
        <div className="mt-3 rounded-xl bg-emerald-500/10 border border-emerald-500/40 px-3 py-2 text-xs text-emerald-200">
          <strong>Cloud AI Active:</strong>{' '}
          {health.groq_configured
            ? 'Groq Whisper (auto Tamil/Hindi/English) + LLM extraction enabled.'
            : 'Gemini Flash multimodal audio + extraction enabled.'}
        </div>
      )}

      {usingLocalBrowserMode && (
        <div className="mt-3 rounded-xl bg-sky-500/10 border border-sky-500/40 px-3 py-2 text-xs text-sky-200 space-y-2">
          <div>
            <strong>API key not set</strong> (<code>GROQ_API_KEY</code> / <code>GEMINI_API_KEY</code>): your browser
            recognises speech and a keyword parser reads the handover. Pick your spoken language below. For AI
            extraction with automatic Tamil/Hindi/English, add a key in <code>.env</code> (see{' '}
            <code>.env.example</code>).
          </div>
          <div className="flex gap-1.5">
            {(
              [
                { code: 'en-IN', label: 'English (IN)' },
                { code: 'ta-IN', label: 'தமிழ் (Tamil)' },
                { code: 'hi-IN', label: 'हिन्दी (Hindi)' },
              ] as const
            ).map((lang) => (
              <button
                key={lang.code}
                type="button"
                onClick={() => setSpeechLang(lang.code)}
                className={`flex-1 py-1.5 px-2 rounded-lg font-bold transition ${
                  speechLang === lang.code
                    ? 'bg-sky-400 text-slate-950'
                    : 'bg-slate-900 text-slate-300 border border-slate-700'
                }`}
              >
                {lang.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Main Voice Capture Area */}
      <main className="flex-1 flex flex-col justify-center gap-3.5 my-3">
        <button
          type="button"
          onClick={handlePrimaryTap}
          disabled={status === 'processing'}
          className={`w-full rounded-3xl p-6 flex flex-col items-center justify-center gap-2.5 transition-all shadow-2xl border-2 ${
            status === 'recording'
              ? 'bg-rose-600/25 border-rose-500 scale-[0.99]'
              : status === 'processing'
                ? 'bg-amber-500/15 border-amber-500/50 opacity-80'
                : 'bg-slate-900 border-slate-700 active:scale-[0.98] hover:border-amber-400'
          }`}
        >
          <div
            className={`w-20 h-20 rounded-full flex items-center justify-center ${
              status === 'recording'
                ? 'bg-rose-500 text-white animate-pulse'
                : 'bg-amber-500 text-slate-950'
            }`}
          >
            {status === 'recording' ? <MicOff className="w-9 h-9" /> : <Mic className="w-9 h-9" />}
          </div>
          <span className="text-2xl font-extrabold tracking-tight">
            {status === 'recording'
              ? `STOP (${formatElapsed(elapsedSec)})`
              : status === 'processing'
                ? 'PROCESSING...'
                : activeCase
                  ? 'NEW HANDOVER'
                  : 'TAP TO SPEAK'}
          </span>
          <span className="text-xs text-slate-300 text-center max-w-xs">{statusNote}</span>

          {/* Live Transcript Preview while speaking */}
          {status === 'recording' && (
            <p className="text-xs text-emerald-300 bg-slate-950/80 px-3 py-1.5 rounded-lg w-full text-center min-h-[28px]">
              {health?.groq_configured || health?.gemini_configured || health?.local_asr
                ? 'Recording audio for Whisper (auto Tamil / Hindi / English)...'
                : liveTranscript || 'Listening for speech...'}
            </p>
          )}

          {/* Audio Level Meter */}
          <div className="w-full max-w-xs h-2 bg-slate-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-emerald-400 transition-all duration-75"
              style={{ width: `${audioLevel}%` }}
            />
          </div>
        </button>

        {/* Vitals read-back: the numbers heard, waiting for "correct" or a correction */}
        {activeCase?.readback && (
          <section className="rounded-2xl bg-emerald-500/10 border-2 border-emerald-400/60 p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-emerald-300">Read-back: is this correct?</span>
              <button
                type="button"
                onClick={() => activeCase.readback && void speakReadback(activeCase.readback)}
                className="text-xs text-emerald-200 underline"
              >
                Repeat
              </button>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {activeCase.readback.items.map((item) => (
                <span
                  key={item.field}
                  className="px-2.5 py-1 rounded-lg bg-slate-950/70 border border-emerald-500/30 text-sm font-bold text-white"
                >
                  <span className="text-emerald-300 font-semibold mr-1">{item.label}</span>
                  {item.value}
                </span>
              ))}
            </div>
            <p className="text-xs text-slate-300">{activeCase.readback.prompt_text}</p>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={status === 'processing'}
                onClick={() => void handleConfirmTap()}
                className="flex-1 py-2.5 rounded-xl bg-emerald-500 text-slate-950 text-sm font-extrabold disabled:opacity-40"
              >
                ✓ Correct
              </button>
              <button
                type="button"
                disabled={status === 'processing'}
                onClick={() => (status === 'recording' ? stopRecording() : void startRecording('confirm'))}
                className="flex-1 py-2.5 rounded-xl bg-slate-800 border border-emerald-500/40 text-emerald-200 text-sm font-bold disabled:opacity-40"
              >
                {status === 'recording' && intentRef.current === 'confirm' ? 'Stop' : 'Say it / correct it'}
              </button>
            </div>
          </section>
        )}

        {/* Follow-up prompt card (non-intrusive, 1 tap to answer or skip); waits until the read-back is answered */}
        {pendingFollowup && activeCase && !activeCase.readback && (
          <section className="rounded-2xl bg-sky-500/15 border border-sky-400/50 p-3.5 space-y-2.5">
            <div className="text-xs font-bold uppercase tracking-wider text-sky-300">
              Suggested Follow-Up ({pendingFollowup.field})
            </div>
            <p className="text-sm font-semibold text-white">{pendingFollowup.prompt_text}</p>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={status === 'processing'}
                onClick={() =>
                  status === 'recording' ? stopRecording() : void startRecording('answer')
                }
                className="flex-1 py-2 rounded-xl bg-sky-500 text-slate-950 text-sm font-bold"
              >
                {status === 'recording' && intentRef.current === 'answer'
                  ? 'Stop Answer'
                  : 'Speak Answer'}
              </button>
              <button
                type="button"
                onClick={() => setPendingFollowup(null)}
                className="px-4 py-2 rounded-xl bg-slate-800 text-slate-300 text-sm font-semibold"
              >
                Skip
              </button>
            </div>
          </section>
        )}

        {/* Secondary Actions: En-route Update + Pre-recorded Clip Upload */}
        <div className="grid grid-cols-2 gap-3">
          <button
            type="button"
            disabled={!activeCase || status === 'processing'}
            onClick={() => (status === 'recording' ? stopRecording() : void startRecording('update'))}
            className="flex items-center justify-center gap-2 py-3 px-4 rounded-2xl bg-sky-500/20 border border-sky-500/40 text-sky-200 font-semibold text-sm disabled:opacity-40"
          >
            <RefreshCw className="w-4 h-4" />
            En-Route Update
          </button>

          <label className="flex items-center justify-center gap-2 py-3 px-4 rounded-2xl bg-slate-900 border border-slate-700 text-slate-200 font-semibold text-sm cursor-pointer">
            <Upload className="w-4 h-4" />
            Upload Clip
            <input type="file" accept="audio/*" className="hidden" onChange={handleFileUpload} />
          </label>
        </div>

        {/* Parsed Output Preview & 1-Tap Vitals Verification Chips */}
        {activeCase && v && (
          <section className="rounded-2xl bg-slate-900/90 border border-slate-800 p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                Heard &amp; Extracted
              </span>
              <span className="text-xs font-bold px-2 py-0.5 rounded bg-rose-500/20 text-rose-300">
                {activeCase.scoring.esi.label} · N2 {activeCase.scoring.news2.total_score}
              </span>
            </div>

            {activeCase.transcript && (
              <p className="text-xs text-slate-300 bg-slate-950/70 rounded-lg px-2.5 py-1.5 border border-slate-800">
                “{activeCase.transcript}”
              </p>
            )}

            <p className="text-sm font-bold text-white capitalize">
              {activeCase.atmist.age ?? '?'}
              {activeCase.atmist.sex ?? ''} · {activeCase.atmist.mechanism_or_complaint || 'Handover'}
            </p>

            <div className="flex flex-wrap gap-1.5">
              {[
                { key: 'sbp', label: `SBP ${v.sbp ?? '--'}`, val: v.sbp ?? '' },
                { key: 'dbp', label: `DBP ${v.dbp ?? '--'}`, val: v.dbp ?? '' },
                { key: 'hr', label: `HR ${v.hr ?? '--'}`, val: v.hr ?? '' },
                { key: 'spo2', label: `SpO2 ${v.spo2 ?? '--'}%`, val: v.spo2 ?? '' },
                { key: 'rr', label: `RR ${v.rr ?? '--'}`, val: v.rr ?? '' },
                { key: 'glucose_mgdl', label: `Sugar ${v.glucose_mgdl ?? '--'}`, val: v.glucose_mgdl ?? '' },
                { key: 'avpu', label: `AVPU ${v.avpu ?? '--'}`, val: v.avpu ?? 'A' },
                { key: 'eta_min', label: `ETA ${activeCase.atmist.eta_min ?? '--'}m`, val: activeCase.atmist.eta_min ?? '' },
              ].map((chip) => (
                <button
                  key={chip.key}
                  type="button"
                  onClick={() => {
                    setEditingChip(chip.key);
                    setChipDraft(String(chip.val));
                  }}
                  className="px-2.5 py-1 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-semibold"
                >
                  {chip.label}
                </button>
              ))}
            </div>

            {editingChip && (
              <div className="flex items-center gap-2 pt-1">
                <input
                  value={chipDraft}
                  onChange={(e) => setChipDraft(e.target.value)}
                  placeholder={editingChip === 'avpu' ? 'A / C / V / P / U' : 'Enter value'}
                  className="flex-1 px-3 py-2 rounded-xl bg-slate-950 border border-amber-500/60 text-sm"
                />
                <button
                  type="button"
                  onClick={() => void saveChipEdit(editingChip)}
                  className="px-4 py-2 rounded-xl bg-amber-500 text-slate-950 text-sm font-bold"
                >
                  Save
                </button>
              </div>
            )}
          </section>
        )}

        {/* Two-way voice conversation with the ER doctor + AI copilot prompts */}
        {activeCase && (
          <VoiceThread
            caseId={activeCase.id}
            portal="emt"
            browserSpeech={!(health?.groq_configured || health?.gemini_configured || health?.local_asr)}
            defaultSpeechLang={speechLang}
            onCaseUpdated={setActiveCase}
          />
        )}

        {/* Quick Text Handover Input */}
        <form onSubmit={(e) => void handleTextSubmit(e)} className="flex gap-2">
          <input
            value={manualText}
            onChange={(e) => setManualText(e.target.value)}
            placeholder="Or type handover (e.g. 60 F stroke BP 180/100 HR 88)..."
            className="flex-1 px-3 py-2 rounded-xl bg-slate-900 border border-slate-800 text-xs text-slate-200 placeholder:text-slate-500"
          />
          <button
            type="submit"
            disabled={!manualText.trim() || status === 'processing'}
            className="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-bold disabled:opacity-40"
          >
            Send
          </button>
        </form>

        {/* 2G SMS Fallback Card */}
        {(smsPacket || !isOnline) && (
          <section className="rounded-2xl bg-amber-500/10 border border-amber-500/50 p-3.5 space-y-2">
            <div className="flex items-center justify-between text-amber-300 text-xs font-bold uppercase">
              <span className="inline-flex items-center gap-1.5">
                <AlertTriangle className="w-4 h-4" /> 2G SMS Fallback (&lt;160 chars)
              </span>
              <span>{(smsPacket ?? '').length}/160</span>
            </div>
            <code className="block text-xs break-all bg-slate-950 p-2 rounded-lg text-amber-200 border border-slate-800">
              {smsPacket ||
                encodeSmsPacket(
                  activeCase?.atmist ?? {
                    age: null,
                    sex: null,
                    time_of_onset_min: null,
                    mechanism_or_complaint: 'handover',
                    injuries_findings: [],
                    vitals: {
                      sbp: null,
                      dbp: null,
                      hr: null,
                      rr: null,
                      spo2: null,
                      on_oxygen: null,
                      temp_c: null,
                      avpu: null,
                      gcs: null,
                      glucose_mgdl: null,
                    },
                    treatments: [],
                    allergies: null,
                    eta_min: null,
                    language_detected: 'en',
                  },
                  activeCase?.scoring.esi.level ?? 2,
                  activeCase?.id,
                )}
            </code>
            <a
              href={buildSmsHref(
                smsPacket ||
                  encodeSmsPacket(
                    activeCase?.atmist ?? {
                      age: null,
                      sex: null,
                      time_of_onset_min: null,
                      mechanism_or_complaint: 'handover',
                      injuries_findings: [],
                      vitals: {
                        sbp: null,
                        dbp: null,
                        hr: null,
                        rr: null,
                        spo2: null,
                        on_oxygen: null,
                        temp_c: null,
                        avpu: null,
                        gcs: null,
                        glucose_mgdl: null,
                      },
                      treatments: [],
                      allergies: null,
                      eta_min: null,
                      language_detected: 'en',
                    },
                    activeCase?.scoring.esi.level ?? 2,
                  activeCase?.id,
                  ),
              )}
              className="w-full inline-flex items-center justify-center gap-2 py-3 rounded-xl bg-amber-500 text-slate-950 font-bold text-sm"
            >
              <Send className="w-4 h-4" /> Open SMS App (1-Tap Send)
            </a>
            {!erSmsNumberConfigured && (
              <p className="text-[11px] text-amber-300/80 text-center">
                No ER number set (VITE_ER_SMS_NUMBER): pick the recipient in the SMS app.
              </p>
            )}
          </section>
        )}
      </main>

      {/* Footer Quick SMS Trigger */}
      <footer className="pt-2 border-t border-slate-900 flex items-center justify-between text-xs text-slate-500">
        <span>HTTPS mic capture ready</span>
        <button
          type="button"
          onClick={() => triggerOfflineSms(activeCase, 'Manual 2G SMS packet preview')}
          className="text-amber-400 underline"
        >
          Generate 2G SMS Packet
        </button>
      </footer>
    </div>
  );
}
