import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { QRCodeSVG } from 'qrcode.react';
import {
  Activity,
  AlertCircle,
  CheckSquare,
  ChevronDown,
  ChevronUp,
  Clock,
  MessageSquare,
  QrCode,
  Radio,
  ShieldCheck,
  Square,
  Trash2,
  Volume2,
  X,
} from 'lucide-react';
import { closeCases, fetchCases, fetchHealth, ingestSmsPacket, markBayReady, toggleChecklistItem } from '../lib/api';
import type { HealthStatus } from '../lib/api';
import { playErChime, unlockAudio } from '../lib/audio';
import { useCaseSocket } from '../hooks/useCaseSocket';
import VoiceThread from '../components/VoiceThread';
import type { CasePayload } from '../types/handover';
import SignOutButton from '../auth/SignOutButton';

const ESI_COLORS: Record<number, string> = {
  1: 'bg-rose-600 text-white border-rose-400',
  2: 'bg-orange-500 text-slate-950 border-orange-300',
  3: 'bg-amber-400 text-slate-950 border-amber-200',
  4: 'bg-emerald-500 text-slate-950 border-emerald-300',
  5: 'bg-slate-600 text-white border-slate-400',
};

function formatEta(etaMin: number | null, createdAt: string, nowMs: number): string {
  if (etaMin === null || etaMin === undefined) return 'ETA --';
  const elapsedMin = Math.floor((nowMs - new Date(createdAt).getTime()) / 60000);
  const rem = Math.max(0, etaMin - Math.max(0, elapsedMin));
  return rem === 0 ? 'ARRIVING' : `${rem}m ETA`;
}

export default function ErPage() {
  const [cases, setCases] = useState<CasePayload[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState<number>(Date.now());
  const [showQr, setShowQr] = useState(false);
  const [showSmsModal, setShowSmsModal] = useState(false);
  const [smsInput, setSmsInput] = useState('GH1|M48|CHEST_PAIN_30M|BP90/60|HR118|SPO94|ASPIRIN|ESI1|ETA7M');
  const [smsError, setSmsError] = useState<string | null>(null);
  const [bayChoice, setBayChoice] = useState('2');
  const [expandedTranscript, setExpandedTranscript] = useState(false);
  const [soundEnabled, setSoundEnabled] = useState(false);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  // Removing handled cases: tick cases in select mode, or clear the whole board (with confirmation)
  const [selectMode, setSelectMode] = useState(false);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());
  const [confirmClearAll, setConfirmClearAll] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [removeError, setRemoveError] = useState<string | null>(null);

  const prevScoresRef = useRef<Record<string, number>>({});

  const loadCases = useCallback(async () => {
    try {
      const list = await fetchCases();
      setCases(list);
      if (list.length > 0 && !selectedId) {
        setSelectedId(list[0].id);
      }
      const scoreMap: Record<string, number> = {};
      list.forEach((c) => {
        scoreMap[c.id] = c.scoring.news2.total_score;
      });
      prevScoresRef.current = scoreMap;
    } catch {
      // Retry on reconnect
    }
  }, [selectedId]);

  // Remove cases from this board (after "Remove selected", "Clear board", or another ER screen did it)
  const dropCases = useCallback((ids: Set<string>) => {
    if (ids.size === 0) return;
    setCases((prev) => prev.filter((c) => !ids.has(c.id)));
    setSelectedId((cur) => (cur && ids.has(cur) ? null : cur));
    setCheckedIds((prev) => new Set([...prev].filter((id) => !ids.has(id))));
  }, []);

  useEffect(() => {
    void fetchHealth().then(setHealth).catch(() => null);
  }, []);

  // No cloud key and no local model: handovers are read by the deterministic keyword parser
  const aiKeyNotSet = Boolean(health && !health.groq_configured && !health.gemini_configured && !health.local_llm);

  useEffect(() => {
    void loadCases();
    const ticker = window.setInterval(() => setNowMs(Date.now()), 15000);
    return () => window.clearInterval(ticker);
  }, [loadCases]);

  const wsConnected = useCaseSocket<CasePayload>(
    '/ws/er',
    (msg) => {
      if (msg.event === 'cases.removed') {
        const removed = new Set((msg.data as unknown as { case_ids: string[] }).case_ids ?? []);
        dropCases(removed);
        return;
      }
      const incoming = msg.data;
      if (!incoming?.id || incoming.status === 'closed') return;

      const prevScore = prevScoresRef.current[incoming.id];
      const nextScore = incoming.scoring.news2.total_score;
      if (msg.event === 'case.created') {
        playErChime(incoming.scoring.esi.level <= 2);
      } else if (prevScore !== undefined && nextScore > prevScore) {
        playErChime(true);
      }
      prevScoresRef.current[incoming.id] = nextScore;

      setCases((prev) => {
        const idx = prev.findIndex((c) => c.id === incoming.id);
        if (idx === -1) return [incoming, ...prev];
        const copy = [...prev];
        copy[idx] = incoming;
        return copy;
      });
      setSelectedId((cur) => cur ?? incoming.id);
    },
    loadCases,
  );

  const toggleChecked = (id: string) => {
    setCheckedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const exitSelectMode = () => {
    setSelectMode(false);
    setCheckedIds(new Set());
    setConfirmClearAll(false);
    setRemoveError(null);
  };

  const handleRemove = async (target: string[] | 'all') => {
    setRemoving(true);
    setRemoveError(null);
    try {
      const closed = await closeCases(target);
      dropCases(new Set(closed));
      exitSelectMode();
    } catch (err) {
      setRemoveError(err instanceof Error ? err.message : 'Could not remove cases');
    } finally {
      setRemoving(false);
    }
  };

  const activeCase = useMemo(
    () => cases.find((c) => c.id === selectedId) ?? cases[0] ?? null,
    [cases, selectedId],
  );

  const emtUrl = `${window.location.origin}/emt`;

  const handleToggleChecklist = async (itemId: string, checked: boolean) => {
    if (!activeCase) return;
    const updated = await toggleChecklistItem(activeCase.id, itemId, checked);
    setCases((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
  };

  const handleBayReady = async () => {
    if (!activeCase) return;
    const updated = await markBayReady(activeCase.id, bayChoice);
    setCases((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
  };

  const handleIngestSms = async (e: React.FormEvent) => {
    e.preventDefault();
    setSmsError(null);
    try {
      const res = await ingestSmsPacket(smsInput);
      setCases((prev) => [res.case, ...prev.filter((c) => c.id !== res.case.id)]);
      setSelectedId(res.case.id);
      setShowSmsModal(false);
    } catch (err) {
      setSmsError(err instanceof Error ? err.message : 'Invalid SMS packet');
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-4 md:p-6">
      {/* Header */}
      <header className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800">
        <div className="flex items-center gap-3">
          <div className="w-11 h-11 rounded-2xl bg-rose-600 flex items-center justify-center">
            <Activity className="w-6 h-6 text-white" />
          </div>
          <div>
            <h1 className="text-2xl font-black tracking-tight">GoldenHour ER Command Board</h1>
            <p className="text-sm text-slate-400">
              Deterministic NEWS2 / ESI Triage · {cases.length} Active Case{cases.length === 1 ? '' : 's'}
            </p>
            <p className="text-[11px] text-slate-500">Hackathon prototype: decision support only, not for clinical use</p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-sm font-bold ${
              wsConnected ? 'bg-emerald-500/20 text-emerald-300' : 'bg-amber-500/20 text-amber-300'
            }`}
          >
            <Radio className="w-4 h-4" />
            {wsConnected ? 'Live WebSocket' : 'Reconnecting'}
          </span>

          <button
            type="button"
            onClick={() => {
              void unlockAudio().then(() => {
                setSoundEnabled(true);
                playErChime(false);
              });
            }}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-sm font-semibold ${
              soundEnabled
                ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                : 'bg-slate-900 border-slate-700 text-slate-200'
            }`}
          >
            <Volume2 className="w-4 h-4" />
            {soundEnabled ? 'Chime On' : 'Enable Chime'}
          </button>

          <button
            type="button"
            onClick={() => setShowSmsModal(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-amber-500/20 border border-amber-500/40 text-amber-200 text-sm font-semibold"
          >
            <MessageSquare className="w-4 h-4" />
            Paste SMS
          </button>

          <button
            type="button"
            onClick={() => setShowQr(true)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-sky-500 text-slate-950 text-sm font-bold"
          >
            <QrCode className="w-4 h-4" />
            Open /emt QR
          </button>
          <SignOutButton />
        </div>
      </header>

      {aiKeyNotSet && (
        <div
          role="status"
          className="mt-4 rounded-2xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-100"
        >
          <strong>AI key not set:</strong> <code>GROQ_API_KEY</code> and <code>GEMINI_API_KEY</code> are empty, so
          handovers are read by the built-in keyword parser: vitals and triage work, but complaint labels are generic
          (e.g. "suspected stroke") and unrecognised complaints show as "Not stated". Add a key in <code>.env</code>{' '}
          (see <code>.env.example</code>) for AI extraction, or run local AI:{' '}
          <code>docker compose -f docker-compose.yml -f docker-compose.local-ai.yml up --build</code>.
        </div>
      )}

      {/* Main Board */}
      {cases.length === 0 ? (
        <div className="mt-16 text-center max-w-md mx-auto space-y-3">
          <p className="text-xl font-bold text-slate-300">Waiting for ambulance handover...</p>
          <p className="text-sm text-slate-500">
            Scan the QR code to open <code className="text-amber-400">/emt</code> on a phone, or click{' '}
            <strong>Paste SMS</strong> to test the 2G fallback decoder.
          </p>
        </div>
      ) : (
        <div className="mt-5 grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Incoming Cases Queue */}
          <aside className="lg:col-span-3 space-y-3">
            {/* Remove handled cases */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-2.5 space-y-2">
              {!selectMode && !confirmClearAll && (
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => setSelectMode(true)}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm font-semibold text-slate-200"
                  >
                    <CheckSquare className="w-4 h-4" />
                    Select
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmClearAll(true)}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-sm font-semibold text-rose-200"
                  >
                    <Trash2 className="w-4 h-4" />
                    Clear board
                  </button>
                </div>
              )}
              {selectMode && (
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={checkedIds.size === 0 || removing}
                    onClick={() => void handleRemove([...checkedIds])}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-xl bg-rose-600 px-3 py-1.5 text-sm font-bold text-white disabled:opacity-40"
                  >
                    <Trash2 className="w-4 h-4" />
                    {removing ? 'Removing…' : `Remove selected (${checkedIds.size})`}
                  </button>
                  <button
                    type="button"
                    onClick={exitSelectMode}
                    aria-label="Cancel selection"
                    className="inline-flex items-center justify-center rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-slate-300"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              )}
              {confirmClearAll && (
                <div className="space-y-2">
                  <p className="text-sm text-rose-100">
                    Remove all {cases.length} case{cases.length === 1 ? '' : 's'} from the board? They stay in the
                    record.
                  </p>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={removing}
                      onClick={() => void handleRemove('all')}
                      className="flex-1 rounded-xl bg-rose-600 px-3 py-1.5 text-sm font-bold text-white disabled:opacity-40"
                    >
                      {removing ? 'Removing…' : 'Yes, clear board'}
                    </button>
                    <button
                      type="button"
                      onClick={exitSelectMode}
                      className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm font-semibold text-slate-200"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}
              {selectMode && <p className="px-1 text-xs text-slate-400">Tick the cases that have been handled.</p>}
              {removeError && (
                <p role="alert" className="px-1 text-xs text-rose-300">
                  {removeError}
                </p>
              )}
            </div>

            {cases.map((c) => {
              const selected = c.id === activeCase?.id;
              const checked = checkedIds.has(c.id);
              return (
                <button
                  key={c.id}
                  type="button"
                  aria-pressed={selectMode ? checked : undefined}
                  onClick={() => (selectMode ? toggleChecked(c.id) : setSelectedId(c.id))}
                  className={`w-full text-left p-4 rounded-2xl border transition-all ${
                    selectMode && checked
                      ? 'bg-rose-500/10 border-rose-400'
                      : selected
                        ? 'bg-slate-900 border-sky-400 shadow-lg shadow-sky-500/10'
                        : 'bg-slate-900/60 border-slate-800 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    {selectMode &&
                      (checked ? (
                        <CheckSquare className="w-5 h-5 shrink-0 text-rose-300" />
                      ) : (
                        <Square className="w-5 h-5 shrink-0 text-slate-500" />
                      ))}
                    <span
                      className={`px-2.5 py-0.5 rounded-lg text-xs font-black border ${
                        ESI_COLORS[c.scoring.esi.level]
                      }`}
                    >
                      ESI {c.scoring.esi.level}
                    </span>
                    <span className="text-xs font-bold text-slate-300 inline-flex items-center gap-1">
                      <Clock className="w-3.5 h-3.5 text-amber-400" />
                      {formatEta(c.atmist.eta_min, c.created_at, nowMs)}
                    </span>
                  </div>
                  <p className="mt-2 text-lg font-extrabold capitalize truncate">
                    {c.atmist.age ?? '?'}
                    {c.atmist.sex ?? ''} · {c.atmist.mechanism_or_complaint || 'Incoming handover'}
                  </p>
                  <div className="mt-1 flex items-center justify-between text-xs text-slate-400">
                    <span>NEWS2: {c.scoring.news2.total_score}</span>
                    <div className="flex gap-1.5">
                      {c.via_sms && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 font-semibold">
                          via SMS
                        </span>
                      )}
                      {c.status === 'bay_ready' && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-semibold">
                          Bay {c.bay_number}
                        </span>
                      )}
                    </div>
                  </div>
                </button>
              );
            })}
          </aside>

          {/* Selected Case Command Card */}
          {activeCase && (
            <section className="lg:col-span-9 space-y-5">
              {/* Top Acuity & Bay Confirmation Banner */}
              <div className="rounded-3xl bg-slate-900 border border-slate-800 p-5 flex flex-wrap items-center justify-between gap-4">
                <div className="flex flex-wrap items-center gap-4">
                  <div
                    className={`px-5 py-3 rounded-2xl border-2 text-center ${
                      ESI_COLORS[activeCase.scoring.esi.level]
                    }`}
                  >
                    <div className="text-xs font-bold uppercase tracking-wider opacity-90">Triage Level</div>
                    <div className="text-3xl font-black">ESI {activeCase.scoring.esi.level}</div>
                  </div>

                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-2xl font-black">
                        NEWS2: {activeCase.scoring.news2.total_score}
                      </span>
                      <span className="px-2.5 py-0.5 rounded-full text-xs font-bold uppercase bg-slate-800 text-slate-200">
                        {activeCase.scoring.news2.risk_band}
                      </span>
                      {activeCase.scoring.news2.is_partial && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-bold bg-amber-500/20 text-amber-300">
                          PARTIAL ({activeCase.scoring.news2.missing_parameters.length} missing)
                        </span>
                      )}
                      {activeCase.via_sms && (
                        <span className="px-2.5 py-0.5 rounded-full text-xs font-bold bg-amber-500 text-slate-950">
                          VIA 2G SMS
                        </span>
                      )}
                    </div>
                    {activeCase.scoring.news2.missing_parameters.length > 0 && (
                      <p className="text-xs text-slate-400 mt-1">
                        Missing: {activeCase.scoring.news2.missing_parameters.join(', ')}
                      </p>
                    )}
                  </div>
                </div>

                {/* Bay Ready Action */}
                <div className="flex items-center gap-2">
                  <select
                    value={bayChoice}
                    onChange={(e) => setBayChoice(e.target.value)}
                    className="px-3 py-2.5 rounded-xl bg-slate-950 border border-slate-700 text-base font-bold"
                  >
                    <option value="1">Bay 1</option>
                    <option value="2">Bay 2</option>
                    <option value="3">Bay 3</option>
                    <option value="Trauma-1">Trauma 1</option>
                    <option value="Resus-1">Resus 1</option>
                  </select>
                  <button
                    type="button"
                    onClick={() => void handleBayReady()}
                    className={`px-5 py-2.5 rounded-xl text-base font-black transition ${
                      activeCase.status === 'bay_ready'
                        ? 'bg-emerald-500 text-slate-950'
                        : 'bg-emerald-600 hover:bg-emerald-500 text-white'
                    }`}
                  >
                    {activeCase.status === 'bay_ready'
                      ? `Bay ${activeCase.bay_number} Confirmed`
                      : `Bay Ready – Bay ${bayChoice}`}
                  </button>
                </div>
              </div>

              {/* ATMIST Fixed-Order Grid + Bay Prep Checklist */}
              <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
                <div className="xl:col-span-2 rounded-3xl bg-slate-900 border border-slate-800 p-5 space-y-4">
                  <div className="flex items-center justify-between">
                    <h2 className="text-lg font-extrabold tracking-wide uppercase text-sky-400">
                      ATMIST Structured Handover
                    </h2>
                    <span className="text-xl font-black text-amber-400">
                      {formatEta(activeCase.atmist.eta_min, activeCase.created_at, nowMs)}
                    </span>
                  </div>

                  {/* Read-back status: has the paramedic confirmed the numbers heard over the siren? */}
                  {activeCase.vitals_confirmed ? (
                    <div className="px-3 py-2 rounded-xl bg-emerald-500/15 border border-emerald-500/40 text-sm font-bold text-emerald-300">
                      ✓ Vitals confirmed by paramedic
                      {activeCase.vitals_confirmed_by === 'correction'
                        ? ' (after a spoken correction)'
                        : activeCase.vitals_confirmed_by === 'tap'
                          ? ' (tap)'
                          : ' (voice)'}
                    </div>
                  ) : activeCase.readback ? (
                    <div className="px-3 py-2 rounded-xl bg-amber-500/15 border border-amber-500/40 text-sm font-bold text-amber-300">
                      ⏳ Waiting for paramedic to confirm read-back: {activeCase.readback.items.map((i) => `${i.label} ${i.value}`).join(' · ')}
                    </div>
                  ) : null}

                  <dl className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-base">
                    <div className="p-3 rounded-2xl bg-slate-950/70 border border-slate-800">
                      <dt className="text-xs font-bold uppercase text-slate-400">A · Age / Sex</dt>
                      <dd className="text-xl font-extrabold mt-0.5">
                        {activeCase.atmist.age ?? '--'} yrs / {activeCase.atmist.sex ?? '--'}
                      </dd>
                    </div>
                    <div className="p-3 rounded-2xl bg-slate-950/70 border border-slate-800">
                      <dt className="text-xs font-bold uppercase text-slate-400">T · Time of Onset</dt>
                      <dd className="text-xl font-extrabold mt-0.5">
                        {activeCase.atmist.time_of_onset_min !== null
                          ? `${activeCase.atmist.time_of_onset_min} min ago`
                          : 'Not stated'}
                      </dd>
                    </div>
                    <div className="p-3 rounded-2xl bg-slate-950/70 border border-slate-800 sm:col-span-2">
                      <dt className="text-xs font-bold uppercase text-slate-400">M · Mechanism / Complaint</dt>
                      <dd className="text-xl font-extrabold capitalize mt-0.5">
                        {activeCase.atmist.mechanism_or_complaint || 'Not stated'}
                      </dd>
                    </div>
                    <div className="p-3 rounded-2xl bg-slate-950/70 border border-slate-800 sm:col-span-2">
                      <dt className="text-xs font-bold uppercase text-slate-400">I · Injuries / Findings</dt>
                      <dd className="text-lg font-bold mt-0.5">
                        {activeCase.atmist.injuries_findings.length > 0
                          ? activeCase.atmist.injuries_findings.join(', ')
                          : 'None recorded'}
                      </dd>
                    </div>
                    <div className="p-3 rounded-2xl bg-slate-950/70 border border-slate-800 sm:col-span-2">
                      <dt className="text-xs font-bold uppercase text-slate-400">S · Signs / Vitals</dt>
                      <dd className="mt-2 grid grid-cols-3 sm:grid-cols-6 gap-2">
                        {[
                          {
                            label: 'BP',
                            val:
                              activeCase.atmist.vitals.sbp !== null
                                ? `${activeCase.atmist.vitals.sbp}/${activeCase.atmist.vitals.dbp ?? '--'}`
                                : '--',
                            alert: (activeCase.atmist.vitals.sbp ?? 999) <= 90,
                          },
                          {
                            label: 'HR',
                            val: activeCase.atmist.vitals.hr ?? '--',
                            alert: (activeCase.atmist.vitals.hr ?? 70) >= 111,
                          },
                          {
                            label: 'SpO2',
                            val: activeCase.atmist.vitals.spo2 !== null ? `${activeCase.atmist.vitals.spo2}%` : '--',
                            alert: (activeCase.atmist.vitals.spo2 ?? 100) <= 93,
                          },
                          { label: 'RR', val: activeCase.atmist.vitals.rr ?? '--', alert: false },
                          { label: 'AVPU', val: activeCase.atmist.vitals.avpu ?? '--', alert: false },
                          {
                            label: 'Sugar',
                            val: activeCase.atmist.vitals.glucose_mgdl ?? '--',
                            alert: false,
                          },
                        ].map((tile) => (
                          <div
                            key={tile.label}
                            className={`p-2 rounded-xl border text-center ${
                              tile.alert
                                ? 'bg-rose-500/20 border-rose-500/60 text-rose-200'
                                : 'bg-slate-900 border-slate-800'
                            }`}
                          >
                            <div className="text-[11px] font-bold text-slate-400">{tile.label}</div>
                            <div className="text-lg font-black">{tile.val}</div>
                          </div>
                        ))}
                      </dd>
                    </div>
                    <div className="p-3 rounded-2xl bg-slate-950/70 border border-slate-800 sm:col-span-2">
                      <dt className="text-xs font-bold uppercase text-slate-400">T · Treatments & Allergies</dt>
                      <dd className="text-base font-bold mt-0.5 flex flex-wrap gap-3">
                        <span>
                          Rx:{' '}
                          {activeCase.atmist.treatments.length > 0
                            ? activeCase.atmist.treatments.join(', ')
                            : 'None'}
                        </span>
                        <span className="text-slate-400">|</span>
                        <span>
                          Allergies:{' '}
                          {activeCase.atmist.allergies ? activeCase.atmist.allergies.join(', ') : 'Unknown'}
                        </span>
                      </dd>
                    </div>
                  </dl>

                  {activeCase.flags.length > 0 && (
                    <div className="p-3 rounded-xl bg-amber-500/15 border border-amber-500/40 text-amber-200 text-sm flex items-start gap-2">
                      <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
                      <div>
                        <strong>Please Confirm:</strong>{' '}
                        {activeCase.flags.map((f) => `${f.field} (${f.reason})`).join('; ')}
                      </div>
                    </div>
                  )}

                  {/* Collapsed Original Transcript */}
                  <div className="border-t border-slate-800 pt-3">
                    <button
                      type="button"
                      onClick={() => setExpandedTranscript((v) => !v)}
                      className="flex items-center gap-2 text-xs font-bold uppercase text-slate-400 hover:text-slate-200"
                    >
                      {expandedTranscript ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                      Original Transcript ({activeCase.atmist.language_detected || 'auto'})
                    </button>
                    {expandedTranscript && (
                      <p className="mt-2 text-sm text-slate-300 bg-slate-950 p-3 rounded-xl border border-slate-800">
                        {activeCase.transcript || 'No transcript stored'}
                      </p>
                    )}
                  </div>
                </div>

                {/* Bay-Prep Checklist & Deterministic Rule Trace */}
                <div className="space-y-5">
                  <div className="rounded-3xl bg-slate-900 border border-slate-800 p-5 space-y-3">
                    <h2 className="text-lg font-extrabold uppercase tracking-wide text-emerald-400">
                      Bay-Prep Checklist
                    </h2>
                    <div className="space-y-2">
                      {activeCase.scoring.esi.bay_prep.map((item) => (
                        <button
                          key={item.id}
                          type="button"
                          onClick={() => void handleToggleChecklist(item.id, !item.checked)}
                          className={`w-full text-left p-3 rounded-2xl border flex items-start gap-3 transition ${
                            item.checked
                              ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-200 line-through opacity-75'
                              : 'bg-slate-950/70 border-slate-800 hover:border-slate-700'
                          }`}
                        >
                          {item.checked ? (
                            <CheckSquare className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
                          ) : (
                            <Square className="w-5 h-5 text-slate-400 shrink-0 mt-0.5" />
                          )}
                          <div>
                            <div className="font-bold text-sm">{item.label}</div>
                            <div className="text-xs text-slate-400">{item.reason}</div>
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Deterministic Rule Trace */}
                  <div className="rounded-3xl bg-slate-900 border border-slate-800 p-5 space-y-2.5">
                    <h2 className="text-sm font-extrabold uppercase tracking-wider text-sky-300 flex items-center gap-1.5">
                      <ShieldCheck className="w-4 h-4" /> Deterministic Rule Trace
                    </h2>
                    <ul className="space-y-1.5 text-xs text-slate-300">
                      {activeCase.scoring.esi.rule_trace.map((r, i) => (
                        <li key={i} className="p-2 rounded-lg bg-slate-950 border border-slate-800 font-mono">
                          {r}
                        </li>
                      ))}
                      {activeCase.scoring.news2.parameter_scores
                        .filter((p) => (p.score ?? 0) > 0)
                        .map((p) => (
                          <li
                            key={p.parameter}
                            className="p-2 rounded-lg bg-slate-950 border border-slate-800 font-mono text-amber-300"
                          >
                            NEWS2: {p.rule}
                          </li>
                        ))}
                    </ul>
                  </div>
                </div>
              </div>

              {/* Two-way voice conversation with the ambulance + AI copilot questions */}
              <VoiceThread
                key={activeCase.id}
                caseId={activeCase.id}
                portal="er"
                browserSpeech={!(health?.groq_configured || health?.gemini_configured || health?.local_asr)}
                onCaseUpdated={(updated) =>
                  setCases((prev) => prev.map((c) => (c.id === updated.id ? updated : c)))
                }
              />

              {/* Vitals Timeline */}
              <div className="rounded-3xl bg-slate-900 border border-slate-800 p-5">
                <h2 className="text-lg font-extrabold uppercase tracking-wide text-slate-300 mb-3">
                  Vitals & En-Route Timeline
                </h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="text-xs uppercase text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2 pr-3">Time</th>
                        <th className="py-2 pr-3">Source</th>
                        <th className="py-2 pr-3">BP</th>
                        <th className="py-2 pr-3">HR</th>
                        <th className="py-2 pr-3">SpO2</th>
                        <th className="py-2 pr-3">ESI / NEWS2</th>
                        <th className="py-2">Changes / Treatments</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/80">
                      {activeCase.timeline.map((row, idx) => (
                        <tr key={idx} className="font-medium">
                          <td className="py-2.5 pr-3 text-slate-400">
                            {new Date(row.timestamp).toLocaleTimeString([], {
                              hour: '2-digit',
                              minute: '2-digit',
                              second: '2-digit',
                            })}
                          </td>
                          <td className="py-2.5 pr-3 uppercase text-xs font-bold text-sky-300">{row.source}</td>
                          <td
                            className={`py-2.5 pr-3 ${
                              'vitals.sbp' in row.changed_fields ? 'text-rose-400 font-black' : ''
                            }`}
                          >
                            {row.vitals_snapshot.sbp !== null
                              ? `${row.vitals_snapshot.sbp}/${row.vitals_snapshot.dbp ?? '--'}`
                              : '--'}
                          </td>
                          <td
                            className={`py-2.5 pr-3 ${
                              'vitals.hr' in row.changed_fields ? 'text-amber-300 font-black' : ''
                            }`}
                          >
                            {row.vitals_snapshot.hr ?? '--'}
                          </td>
                          <td
                            className={`py-2.5 pr-3 ${
                              'vitals.spo2' in row.changed_fields ? 'text-amber-300 font-black' : ''
                            }`}
                          >
                            {row.vitals_snapshot.spo2 !== null ? `${row.vitals_snapshot.spo2}%` : '--'}
                          </td>
                          <td className="py-2.5 pr-3 font-bold">
                            ESI {row.esi_level} / N2 {row.news2_total}
                          </td>
                          <td className="py-2.5 text-xs text-slate-300">
                            {row.treatments_added.length > 0
                              ? `+ ${row.treatments_added.join(', ')}`
                              : Object.keys(row.changed_fields).join(', ')}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          )}
        </div>
      )}

      {/* QR Modal */}
      {showQr && (
        <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-3xl p-6 max-w-sm w-full text-center space-y-4">
            <h3 className="text-xl font-bold">Open EMT Phone View</h3>
            <div className="bg-white p-4 rounded-2xl inline-block">
              <QRCodeSVG value={emtUrl} size={200} />
            </div>
            <p className="text-xs text-slate-400 break-all">{emtUrl}</p>
            <button
              type="button"
              onClick={() => setShowQr(false)}
              className="w-full py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 font-bold"
            >
              Close
            </button>
          </div>
        </div>
      )}

      {/* Paste SMS Modal */}
      {showSmsModal && (
        <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4">
          <form
            onSubmit={(e) => void handleIngestSms(e)}
            className="bg-slate-900 border border-slate-700 rounded-3xl p-6 max-w-lg w-full space-y-4"
          >
            <h3 className="text-xl font-bold">Ingest 2G SMS Packet</h3>
            <textarea
              rows={3}
              value={smsInput}
              onChange={(e) => setSmsInput(e.target.value)}
              className="w-full p-3 rounded-xl bg-slate-950 border border-slate-700 font-mono text-sm"
            />
            {smsError && <p className="text-sm text-rose-400">{smsError}</p>}
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowSmsModal(false)}
                className="px-4 py-2 rounded-xl bg-slate-800 font-semibold"
              >
                Cancel
              </button>
              <button type="submit" className="px-5 py-2 rounded-xl bg-amber-500 text-slate-950 font-bold">
                Decode & Add Case
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
