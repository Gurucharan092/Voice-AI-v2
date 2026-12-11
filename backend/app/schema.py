"""Frozen ATMIST, scoring, case, timeline, and WebSocket event schemas."""

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Vitals(BaseModel):
    sbp: Optional[int] = None
    dbp: Optional[int] = None
    hr: Optional[int] = None
    rr: Optional[int] = None
    spo2: Optional[int] = None
    on_oxygen: Optional[bool] = None
    temp_c: Optional[float] = None
    avpu: Optional[Literal["A", "C", "V", "P", "U"]] = None
    gcs: Optional[int] = None
    glucose_mgdl: Optional[int] = None


class ATMIST(BaseModel):
    age: Optional[int] = None
    sex: Optional[Literal["M", "F", "O"]] = None
    time_of_onset_min: Optional[int] = None
    mechanism_or_complaint: Optional[str] = None
    injuries_findings: list[str] = Field(default_factory=list)
    vitals: Vitals = Field(default_factory=Vitals)
    treatments: list[str] = Field(default_factory=list)
    allergies: Optional[list[str]] = None
    eta_min: Optional[int] = None
    language_detected: Optional[str] = None


class ParameterScore(BaseModel):
    parameter: str
    value: Any = None
    score: Optional[int] = None
    band: str
    rule: str


class NEWS2Result(BaseModel):
    total_score: int
    risk_band: Literal["low", "low-medium", "medium", "high"]
    is_partial: bool
    missing_parameters: list[str] = Field(default_factory=list)
    parameter_scores: list[ParameterScore] = Field(default_factory=list)
    any_single_three: bool = False


class BayPrepItem(BaseModel):
    id: str
    label: str
    reason: str
    checked: bool = False


class ESIResult(BaseModel):
    level: Literal[1, 2, 3, 4, 5]
    label: str
    rule_trace: list[str] = Field(default_factory=list)
    bay_prep: list[BayPrepItem] = Field(default_factory=list)


class ScoringSummary(BaseModel):
    news2: NEWS2Result
    esi: ESIResult


class FollowUpPrompt(BaseModel):
    question_id: str
    field: str
    language: Literal["ta", "hi", "en"] = "en"
    prompt_text: str
    # English version, spoken when the device has no Tamil / Hindi voice installed
    prompt_text_en: str = ""


class ReadbackItem(BaseModel):
    field: str
    label: str
    value: str


class Readback(BaseModel):
    """Numbers read back to the paramedic for a yes / correction."""
    text: str  # spoken in English: vitals are said in English in every language mix
    items: list[ReadbackItem] = Field(default_factory=list)
    question_id: str = "confirm_vitals"
    language: Literal["ta", "hi", "en"] = "en"
    prompt_text: str = ""
    prompt_text_en: str = ""


class TimelineEntry(BaseModel):
    timestamp: str = Field(default_factory=utc_now_iso)
    source: Literal["initial", "answer", "update", "chip", "sms", "confirm", "conversation"] = "initial"
    transcript: Optional[str] = None
    changed_fields: dict[str, Any] = Field(default_factory=dict)
    vitals_snapshot: Vitals = Field(default_factory=Vitals)
    treatments_added: list[str] = Field(default_factory=list)
    news2_total: int
    esi_level: int


class ExtractionFlag(BaseModel):
    field: str
    raw_value: Any = None
    reason: str


class CasePayload(BaseModel):
    id: str
    # "closed": removed from the ER board by the ER team; kept in the database for the record
    status: Literal["incoming", "bay_ready", "arrived", "closed"] = "incoming"
    bay_number: Optional[str] = None
    via_sms: bool = False
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    atmist: ATMIST
    scoring: ScoringSummary
    followup: Optional[FollowUpPrompt] = None
    flags: list[ExtractionFlag] = Field(default_factory=list)
    transcript: Optional[str] = None
    asr_provider: Optional[str] = None
    llm_provider: Optional[str] = None
    timeline: list[TimelineEntry] = Field(default_factory=list)
    latency_ms: Optional[int] = None
    # Read-back: pending until the paramedic says "correct", taps confirm, or corrects a value
    readback: Optional[Readback] = None
    vitals_confirmed: bool = False
    vitals_confirmed_by: Optional[Literal["voice", "tap", "correction"]] = None


class HandoverResponse(BaseModel):
    case: CasePayload
    followup: Optional[FollowUpPrompt] = None
    # Short sentence the phone speaks after a read-back reply ("Corrected: pulse 128.")
    ack_text: Optional[str] = None


class ConfirmVitalsRequest(BaseModel):
    method: Literal["tap"] = "tap"


class BayReadyRequest(BaseModel):
    bay_number: str = Field(min_length=1, max_length=20)


class SMSIngestRequest(BaseModel):
    packet: str = Field(min_length=5, max_length=200)


class VitalsPatchRequest(BaseModel):
    vitals: dict[str, Any] = Field(default_factory=dict)
    eta_min: Optional[int] = None
    allergies: Optional[list[str]] = None
    time_of_onset_min: Optional[int] = None


class ChecklistToggleRequest(BaseModel):
    item_id: str
    checked: bool



# ---------------------------------------------------------------------------------------------
# Two-way conversation (attender / EMT <-> ER clinician) and the AI copilot
# ---------------------------------------------------------------------------------------------

AI_SUGGESTION_LABEL = "AI Support Suggestion — Clinician Verified Only"

SenderRole = Literal["attender", "emt", "er_clinician", "ai_assistant", "system"]
MessageType = Literal["voice", "text", "acuity_alert"]
ConversationLanguage = Literal["en", "ta", "hi", "mixed"]
SuggestionTarget = Literal["er_clinician", "attender"]
SuggestionCategory = Literal["missing_atmist", "red_flag", "clarification", "reassurance"]
# "superseded": replaced by a newer suggestion batch without the user acting on it (kept for audit)
SuggestionStatus = Literal["active", "used", "dismissed", "superseded"]


class CaseMessage(BaseModel):
    """One turn of the case conversation. audio_path stays on the server: clients get audio_url."""
    id: str
    case_id: str
    sender_role: SenderRole
    message_type: MessageType
    audio_url: Optional[str] = None
    audio_mime_type: Optional[str] = None
    duration_sec: Optional[float] = None
    raw_transcript: Optional[str] = None
    translated_text: Optional[str] = None
    detected_language: Optional[ConversationLanguage] = None
    created_at: str
    read_at: Optional[str] = None
    # acuity_alert messages: {"news2_from", "news2_to", "esi_from", "esi_to"}
    meta: dict[str, Any] = Field(default_factory=dict)


class AISuggestion(BaseModel):
    id: str
    case_id: str
    target_role: SuggestionTarget
    suggestion_text: str
    translated_suggestion: Optional[str] = None
    category: SuggestionCategory
    rationale: str = ""
    priority: Literal["high", "normal"] = "normal"
    status: SuggestionStatus = "active"
    created_at: str
    provider: Optional[str] = None
    label: str = AI_SUGGESTION_LABEL


class AcuitySnapshot(BaseModel):
    news2_total: int
    news2_band: str
    news2_partial: bool
    esi_level: int
    esi_label: str


class ConversationResponse(BaseModel):
    case_id: str
    viewer_role: str
    ai_label: str = AI_SUGGESTION_LABEL
    attender_language: Literal["en", "ta", "hi"] = "en"
    acuity: AcuitySnapshot
    messages: list[CaseMessage] = Field(default_factory=list)
    suggestions: list[AISuggestion] = Field(default_factory=list)


class TextMessageRequest(BaseModel):
    text: Optional[str] = Field(default=None, max_length=1000)
    sender_role: Optional[Literal["attender", "emt", "er_clinician"]] = None
    suggestion_id: Optional[str] = None
    target_language: Optional[Literal["en", "ta", "hi"]] = None
