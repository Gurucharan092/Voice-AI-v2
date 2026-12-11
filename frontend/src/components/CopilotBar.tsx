import { AlertTriangle, Mic, Send, Sparkles, TrendingDown, TrendingUp, X } from 'lucide-react';
import type { AcuityUpdate, AISuggestion } from '../types/conversation';

const CATEGORY_STYLE: Record<AISuggestion['category'], string> = {
  red_flag: 'border-rose-500/60 bg-rose-500/10',
  missing_atmist: 'border-sky-500/50 bg-sky-500/10',
  clarification: 'border-violet-500/50 bg-violet-500/10',
  reassurance: 'border-emerald-500/50 bg-emerald-500/10',
};

const CATEGORY_LABEL: Record<AISuggestion['category'], string> = {
  red_flag: 'Red flag',
  missing_atmist: 'Missing ATMIST',
  clarification: 'Clarify',
  reassurance: 'Reassure',
};

interface AcuityBannerProps {
  update: AcuityUpdate;
  onClose: () => void;
}

/** Non-intrusive banner shown when a voice turn changes NEWS2 or ESI (deterministic scorers). */
export function AcuityBanner({ update, onClose }: AcuityBannerProps) {
  const { previous, current, worsened } = update;
  const parts: string[] = [];
  if (previous.news2_total !== current.news2_total) parts.push(`NEWS2 ${previous.news2_total} → ${current.news2_total}`);
  if (previous.esi_level !== current.esi_level) parts.push(`ESI ${previous.esi_level} → ${current.esi_level}`);
  return (
    <div
      role="status"
      aria-live="polite"
      className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs ${
        worsened ? 'border-rose-500/70 bg-rose-500/15 text-rose-100' : 'border-amber-500/50 bg-amber-500/10 text-amber-100'
      }`}
    >
      {worsened ? <TrendingUp className="w-4 h-4 shrink-0" /> : <TrendingDown className="w-4 h-4 shrink-0" />}
      <span className="font-bold">{worsened ? 'Acuity worsened' : 'Acuity changed'}:</span>
      <span className="font-semibold">{parts.join(' · ')}</span>
      <span className="hidden sm:inline text-[10px] opacity-75">({current.news2_band}, deterministic NEWS2 / ESI)</span>
      <button type="button" onClick={onClose} aria-label="Dismiss acuity banner" className="ml-auto p-1 rounded hover:bg-white/10">
        <X className="w-3.5 h-3.5" />
      </button>
    </div>
  );
}

interface CopilotBarProps {
  viewer: 'emt' | 'er';
  aiLabel: string;
  suggestions: AISuggestion[];
  busyId: string | null;
  acuityUpdate: AcuityUpdate | null;
  onCloseAcuity: () => void;
  onSend: (s: AISuggestion) => void;
  onUseAsPrompt: (s: AISuggestion) => void;
  onDismiss: (s: AISuggestion) => void;
}

/** Live role-specific AI suggestion chips, docked above the composer. */
export default function CopilotBar({
  viewer,
  aiLabel,
  suggestions,
  busyId,
  acuityUpdate,
  onCloseAcuity,
  onSend,
  onUseAsPrompt,
  onDismiss,
}: CopilotBarProps) {
  return (
    <div className="space-y-2">
      {acuityUpdate && <AcuityBanner update={acuityUpdate} onClose={onCloseAcuity} />}
      <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-violet-300">
        <Sparkles className="w-3.5 h-3.5" />
        <span>{viewer === 'er' ? 'Copilot: questions to ask' : 'Copilot: what to share next'}</span>
        <span className="ml-auto normal-case tracking-normal font-semibold text-[10px] text-amber-300/90 flex items-center gap-1">
          <AlertTriangle className="w-3 h-3" />
          {aiLabel}
        </span>
      </div>
      {suggestions.length === 0 ? (
        <p className="text-xs text-slate-500">No suggestions right now.</p>
      ) : (
        <ul className="flex gap-2 overflow-x-auto pb-1 snap-x" aria-label="AI suggestions">
          {suggestions.map((s) => {
            // The attender sees their own language first; the ER sees English plus what the attender will hear
            const primary = viewer === 'emt' ? s.translated_suggestion || s.suggestion_text : s.suggestion_text;
            const secondary = viewer === 'emt' ? (s.translated_suggestion ? s.suggestion_text : null) : s.translated_suggestion;
            const busy = busyId === s.id;
            return (
              <li
                key={s.id}
                className={`snap-start shrink-0 w-64 rounded-xl border p-2.5 flex flex-col gap-1.5 ${CATEGORY_STYLE[s.category]}`}
              >
                <div className="flex items-start gap-1.5">
                  <span
                    className={`text-[10px] font-bold uppercase px-1.5 py-0.5 rounded ${
                      s.priority === 'high' ? 'bg-rose-500 text-white' : 'bg-slate-800 text-slate-300'
                    }`}
                  >
                    {s.priority === 'high' ? 'High' : CATEGORY_LABEL[s.category]}
                  </span>
                  {s.priority === 'high' && (
                    <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                      {CATEGORY_LABEL[s.category]}
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() => onDismiss(s)}
                    disabled={busy}
                    aria-label="Dismiss suggestion"
                    title="Dismiss"
                    className="ml-auto -mt-0.5 -mr-0.5 p-1 rounded text-slate-400 hover:text-white hover:bg-white/10"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
                <p className="text-sm font-semibold leading-snug text-white">{primary}</p>
                {secondary && (
                  <p className="text-[11px] text-slate-300 leading-snug">
                    {viewer === 'er' ? 'Attender hears: ' : ''}
                    {secondary}
                  </p>
                )}
                {s.rationale && viewer === 'er' && <p className="text-[10px] text-slate-400 italic">{s.rationale}</p>}
                <div className="mt-auto flex gap-1.5 pt-1">
                  <button
                    type="button"
                    onClick={() => onSend(s)}
                    disabled={busy}
                    className="flex-1 inline-flex items-center justify-center gap-1 rounded-lg bg-violet-600 hover:bg-violet-500 disabled:opacity-50 px-2 py-1.5 text-xs font-bold text-white"
                  >
                    <Send className="w-3.5 h-3.5" /> Send
                  </button>
                  <button
                    type="button"
                    onClick={() => onUseAsPrompt(s)}
                    disabled={busy}
                    className="flex-1 inline-flex items-center justify-center gap-1 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 px-2 py-1.5 text-xs font-bold text-slate-100"
                  >
                    <Mic className="w-3.5 h-3.5" /> Use as prompt
                  </button>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
