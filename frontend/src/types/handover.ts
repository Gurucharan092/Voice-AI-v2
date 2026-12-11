export type AvpuCode = 'A' | 'C' | 'V' | 'P' | 'U';

export interface Vitals {
  sbp: number | null;
  dbp: number | null;
  hr: number | null;
  rr: number | null;
  spo2: number | null;
  on_oxygen: boolean | null;
  temp_c: number | null;
  avpu: AvpuCode | null;
  gcs: number | null;
  glucose_mgdl: number | null;
}

export interface ATMIST {
  age: number | null;
  sex: 'M' | 'F' | 'O' | null;
  time_of_onset_min: number | null;
  mechanism_or_complaint: string | null;
  injuries_findings: string[];
  vitals: Vitals;
  treatments: string[];
  allergies: string[] | null;
  eta_min: number | null;
  language_detected: string | null;
}

export interface ParameterScore {
  parameter: string;
  value: unknown;
  score: number | null;
  band: string;
  rule: string;
}

export interface NEWS2Result {
  total_score: number;
  risk_band: 'low' | 'low-medium' | 'medium' | 'high';
  is_partial: boolean;
  missing_parameters: string[];
  parameter_scores: ParameterScore[];
  any_single_three: boolean;
}

export interface BayPrepItem {
  id: string;
  label: string;
  reason: string;
  checked: boolean;
}

export interface ESIResult {
  level: 1 | 2 | 3 | 4 | 5;
  label: string;
  rule_trace: string[];
  bay_prep: BayPrepItem[];
}

export interface ScoringSummary {
  news2: NEWS2Result;
  esi: ESIResult;
}

export interface FollowUpPrompt {
  question_id: string;
  field: string;
  language: 'ta' | 'hi' | 'en';
  prompt_text: string;
  /** English version, spoken when the device has no Tamil / Hindi voice */
  prompt_text_en?: string;
}

export interface TimelineEntry {
  timestamp: string;
  source: 'initial' | 'answer' | 'update' | 'chip' | 'sms' | 'confirm' | 'conversation';
  transcript: string | null;
  changed_fields: Record<string, unknown>;
  vitals_snapshot: Vitals;
  treatments_added: string[];
  news2_total: number;
  esi_level: number;
}

export interface ExtractionFlag {
  field: string;
  raw_value: unknown;
  reason: string;
}

export interface ReadbackItem {
  field: string;
  label: string;
  value: string;
}

/** Numbers read back to the paramedic, waiting for "correct" or a correction */
export interface Readback {
  text: string;
  items: ReadbackItem[];
  question_id: string;
  language: 'ta' | 'hi' | 'en';
  prompt_text: string;
  prompt_text_en: string;
}

export interface CasePayload {
  id: string;
  status: 'incoming' | 'bay_ready' | 'arrived' | 'closed';
  bay_number: string | null;
  via_sms: boolean;
  created_at: string;
  updated_at: string;
  atmist: ATMIST;
  scoring: ScoringSummary;
  followup: FollowUpPrompt | null;
  flags: ExtractionFlag[];
  transcript: string | null;
  asr_provider: string | null;
  llm_provider: string | null;
  timeline: TimelineEntry[];
  latency_ms: number | null;
  readback?: Readback | null;
  vitals_confirmed?: boolean;
  vitals_confirmed_by?: 'voice' | 'tap' | 'correction' | null;
}

export interface HandoverResponse {
  case: CasePayload;
  followup: FollowUpPrompt | null;
  /** Sentence the phone speaks after a read-back reply */
  ack_text?: string | null;
}

export interface WSMessage<T = unknown> {
  event: 'case.created' | 'case.updated' | 'vitals.appended' | 'bay.ready' | 'cases.removed';
  data: T;
}

