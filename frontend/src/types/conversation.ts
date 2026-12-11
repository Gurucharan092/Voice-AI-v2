import type { CasePayload } from './handover';

export type SenderRole = 'attender' | 'emt' | 'er_clinician' | 'ai_assistant' | 'system';
export type MessageType = 'voice' | 'text' | 'acuity_alert';
export type ConversationLanguage = 'en' | 'ta' | 'hi' | 'mixed';
export type AttenderLanguage = 'en' | 'ta' | 'hi';
export type SuggestionTarget = 'er_clinician' | 'attender';
export type SuggestionCategory = 'missing_atmist' | 'red_flag' | 'clarification' | 'reassurance';

export interface CaseMessage {
  id: string;
  case_id: string;
  sender_role: SenderRole;
  message_type: MessageType;
  audio_url: string | null;
  audio_mime_type: string | null;
  duration_sec: number | null;
  raw_transcript: string | null;
  translated_text: string | null;
  detected_language: ConversationLanguage | null;
  created_at: string;
  read_at: string | null;
  meta: Record<string, unknown>;
}

export interface AISuggestion {
  id: string;
  case_id: string;
  target_role: SuggestionTarget;
  suggestion_text: string;
  translated_suggestion: string | null;
  category: SuggestionCategory;
  rationale: string;
  priority: 'high' | 'normal';
  status: 'active' | 'used' | 'dismissed' | 'superseded';
  created_at: string;
  provider: string | null;
  label: string;
}

export interface AcuitySnapshot {
  news2_total: number;
  news2_band: string;
  news2_partial: boolean;
  esi_level: number;
  esi_label: string;
}

export interface ConversationResponse {
  case_id: string;
  viewer_role: string;
  ai_label: string;
  attender_language: AttenderLanguage;
  acuity: AcuitySnapshot;
  messages: CaseMessage[];
  suggestions: AISuggestion[];
}

export interface AcuityUpdate {
  case_id: string;
  message_id: string;
  changed_fields: Record<string, unknown>;
  previous: { news2_total: number; esi_level: number };
  current: AcuitySnapshot;
  acuity_changed: boolean;
  worsened: boolean;
  case: CasePayload;
}

export type ConversationEvent =
  | { event: 'message.created' | 'message.updated'; data: CaseMessage }
  | {
      event: 'suggestions.updated';
      data: {
        case_id: string;
        target_role: SuggestionTarget;
        ai_label: string;
        provider: string | null;
        attender_language?: AttenderLanguage | null;
        suggestions: AISuggestion[];
      };
    }
  | { event: 'case.acuity_updated' | 'case.updated'; data: AcuityUpdate }
  | { event: 'presence.recording'; data: { case_id: string; role: SenderRole; is_recording: boolean } };
