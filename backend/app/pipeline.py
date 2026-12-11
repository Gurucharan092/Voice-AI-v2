"""6-step clinical handover pipeline orchestrating ASR, extraction, scoring, follow-up, and storage."""

import time
import uuid
from typing import Any, Optional

from app.asr import transcribe_audio
from app.db import get_case, log_audit, save_case
from app.extract import extract_atmist
from app.followup import pick_followup
from app.schema import (
    ATMIST,
    CasePayload,
    ScoringSummary,
    TimelineEntry,
    Vitals,
    VitalsPatchRequest,
    utc_now_iso,
)
from app.scoring.esi import compute_esi
from app.scoring.news2 import compute_news2
from app.readback import build_readback, changed_readback_fields, classify_reply
from app.sms import decode_sms_packet, extract_case_ref


def _score_case(atmist: ATMIST, existing_checked: dict[str, bool] | None = None) -> ScoringSummary:
    news2 = compute_news2(atmist.vitals)
    esi = compute_esi(atmist, news2, existing_checked=existing_checked)
    return ScoringSummary(news2=news2, esi=esi)


def _merge_atmist(
    base: ATMIST,
    patch: ATMIST,
    preserve_identity_and_complaint: bool = False,
    allow_identity_correction: bool = False,
) -> tuple[ATMIST, dict[str, Any], list[str]]:
    """Merge non-null fields from patch into base without erasing previously captured values.
    allow_identity_correction lets a read-back correction ("age 52") overwrite age and sex."""
    changed: dict[str, Any] = {}
    merged = base.model_copy(deep=True)

    fields_to_merge = ["time_of_onset_min", "eta_min"]
    if not preserve_identity_and_complaint:
        fields_to_merge = ["age", "sex", "mechanism_or_complaint", "language_detected", *fields_to_merge]
    elif allow_identity_correction:
        fields_to_merge = ["age", "sex", *fields_to_merge]
    else:
        fields_to_merge.append("language_detected")
        for f in ("age", "sex", "mechanism_or_complaint"):
            if getattr(merged, f) is None and getattr(patch, f) is not None:
                fields_to_merge.append(f)

    for field in fields_to_merge:
        new_val = getattr(patch, field)
        if new_val is not None and new_val != getattr(merged, field):
            setattr(merged, field, new_val)
            changed[field] = new_val

    if patch.allergies is not None:
        merged.allergies = patch.allergies
        changed["allergies"] = patch.allergies

    for item in patch.injuries_findings:
        if item not in merged.injuries_findings:
            merged.injuries_findings.append(item)

    treatments_added: list[str] = []
    for tx in patch.treatments:
        if tx not in merged.treatments:
            merged.treatments.append(tx)
            treatments_added.append(tx)
    if treatments_added:
        changed["treatments"] = treatments_added

    for v_field in Vitals.model_fields:
        new_v = getattr(patch.vitals, v_field)
        if new_v is not None and new_v != getattr(merged.vitals, v_field):
            setattr(merged.vitals, v_field, new_v)
            changed[f"vitals.{v_field}"] = new_v

    return merged, changed, treatments_added


async def process_new_handover(
    audio_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    transcript_hint: Optional[str] = None,
) -> CasePayload:
    started = time.perf_counter()
    asr_res = await transcribe_audio(
        audio_bytes,
        filename=filename,
        content_type=content_type,
        transcript_hint=transcript_hint,
    )
    return await _create_case_from_transcript(
        transcript=asr_res.transcript,
        asr_provider=asr_res.provider,
        started=started,
    )


class EmptyHandoverError(ValueError):
    """Nothing clinical was heard: no complaint and no vital sign. No case is created."""


def _is_empty_handover(atmist: ATMIST) -> bool:
    has_vital = any(getattr(atmist.vitals, f) is not None for f in Vitals.model_fields)
    return not atmist.mechanism_or_complaint and not has_vital and not atmist.injuries_findings


async def _create_case_from_transcript(
    transcript: str,
    asr_provider: str,
    started: float,
) -> CasePayload:
    ext = await extract_atmist(transcript)
    if _is_empty_handover(ext.atmist):
        # A blank or garbled recording used to create an "? · Incoming handover" card on the ER board
        log_audit(case_id="-", event_type="handover.rejected_empty", created_at=utc_now_iso(),
                  transcript=transcript, provider=f"{asr_provider} | {ext.provider}")
        raise EmptyHandoverError(
            "Didn't catch a handover. Please say it again: age, complaint and vitals."
        )

    scoring = _score_case(ext.atmist)
    followup = pick_followup(ext.atmist)
    now = utc_now_iso()
    case_id = f"GH-{uuid.uuid4().hex[:6].upper()}"

    timeline_entry = TimelineEntry(
        timestamp=now,
        source="initial",
        transcript=transcript,
        changed_fields={"initial": True},
        vitals_snapshot=ext.atmist.vitals.model_copy(deep=True),
        treatments_added=list(ext.atmist.treatments),
        news2_total=scoring.news2.total_score,
        esi_level=scoring.esi.level,
    )

    latency_ms = int((time.perf_counter() - started) * 1000)
    case = CasePayload(
        id=case_id,
        created_at=now,
        updated_at=now,
        atmist=ext.atmist,
        scoring=scoring,
        followup=followup,
        flags=ext.flags,
        transcript=transcript,
        asr_provider=asr_provider,
        llm_provider=ext.provider,
        timeline=[timeline_entry],
        latency_ms=latency_ms,
        readback=build_readback(ext.atmist),
    )

    save_case(case)
    log_audit(
        case_id=case.id,
        event_type="handover.initial",
        created_at=now,
        transcript=transcript,
        raw_llm_output=ext.raw_llm_output,
        validated_obj=ext.atmist.model_dump(),
        provider=f"{asr_provider} | {ext.provider}",
    )
    return case


async def process_followup_answer(
    case_id: str,
    audio_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    question_id: Optional[str] = None,
    transcript_hint: Optional[str] = None,
) -> CasePayload:
    existing = get_case(case_id)
    if not existing:
        raise KeyError(case_id)

    effective_qid = question_id or (existing.followup.question_id if existing.followup else None)
    asr_res = await transcribe_audio(
        audio_bytes,
        filename=filename,
        content_type=content_type,
        transcript_hint=transcript_hint,
    )
    return await _apply_answer_transcript(existing, asr_res.transcript, asr_res.provider, effective_qid)


async def _apply_answer_transcript(
    existing: CasePayload,
    transcript: str,
    asr_provider: str,
    effective_qid: Optional[str],
    source: str = "answer",
) -> CasePayload:
    ext = await extract_atmist(transcript, question_id=effective_qid)

    merged_atmist, changed, treatments_added = _merge_atmist(
        existing.atmist,
        ext.atmist,
        preserve_identity_and_complaint=True,
        allow_identity_correction=effective_qid == "confirm_vitals",
    )
    checked_map = {item.id: item.checked for item in existing.scoring.esi.bay_prep}
    scoring = _score_case(merged_atmist, existing_checked=checked_map)
    followup = pick_followup(merged_atmist)
    now = utc_now_iso()

    existing.atmist = merged_atmist
    existing.scoring = scoring
    existing.followup = followup
    existing.updated_at = now
    existing.flags.extend(ext.flags)
    existing.timeline.append(
        TimelineEntry(
            timestamp=now,
            source=source,  # type: ignore[arg-type]
            transcript=transcript,
            changed_fields=changed,
            vitals_snapshot=merged_atmist.vitals.model_copy(deep=True),
            treatments_added=treatments_added,
            news2_total=scoring.news2.total_score,
            esi_level=scoring.esi.level,
        )
    )

    save_case(existing)
    log_audit(
        case_id=existing.id,
        event_type=f"handover.{source}",
        created_at=now,
        transcript=transcript,
        raw_llm_output=ext.raw_llm_output,
        validated_obj=ext.atmist.model_dump(),
        provider=f"{asr_provider} | {ext.provider}",
    )
    return existing


async def process_enroute_update(
    case_id: str,
    audio_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    transcript_hint: Optional[str] = None,
) -> CasePayload:
    existing = get_case(case_id)
    if not existing:
        raise KeyError(case_id)

    asr_res = await transcribe_audio(
        audio_bytes,
        filename=filename,
        content_type=content_type,
        transcript_hint=transcript_hint,
    )
    return await _apply_update_transcript(existing, asr_res.transcript, asr_res.provider)


async def _apply_update_transcript(
    existing: CasePayload,
    transcript: str,
    asr_provider: str,
) -> CasePayload:
    ext = await extract_atmist(transcript, is_update=True)

    merged_atmist, changed, treatments_added = _merge_atmist(
        existing.atmist,
        ext.atmist,
        preserve_identity_and_complaint=True,
    )
    checked_map = {item.id: item.checked for item in existing.scoring.esi.bay_prep}
    scoring = _score_case(merged_atmist, existing_checked=checked_map)
    now = utc_now_iso()

    existing.atmist = merged_atmist
    existing.scoring = scoring
    existing.updated_at = now
    existing.flags.extend(ext.flags)
    update_fields = changed_readback_fields(changed)
    if update_fields:
        existing.readback = build_readback(merged_atmist, only=update_fields, prefix="Heard update")
        if existing.readback:
            existing.vitals_confirmed = False
            existing.vitals_confirmed_by = None
    existing.timeline.append(
        TimelineEntry(
            timestamp=now,
            source="update",
            transcript=transcript,
            changed_fields=changed,
            vitals_snapshot=merged_atmist.vitals.model_copy(deep=True),
            treatments_added=treatments_added,
            news2_total=scoring.news2.total_score,
            esi_level=scoring.esi.level,
        )
    )

    save_case(existing)
    log_audit(
        case_id=existing.id,
        event_type="handover.update",
        created_at=now,
        transcript=transcript,
        raw_llm_output=ext.raw_llm_output,
        validated_obj=ext.atmist.model_dump(),
        provider=f"{asr_provider} | {ext.provider}",
    )
    return existing


async def process_text_handover(
    transcript: str,
    case_id: Optional[str] = None,
    mode: str = "initial",
    question_id: Optional[str] = None,
) -> CasePayload:
    started = time.perf_counter()
    if mode == "initial" or not case_id:
        return await _create_case_from_transcript(transcript, "text-input", started)
    existing = get_case(case_id)
    if not existing:
        raise KeyError(case_id)
    if mode == "answer":
        effective_qid = question_id or (existing.followup.question_id if existing.followup else None)
        return await _apply_answer_transcript(existing, transcript, "text-input", effective_qid)
    if mode == "confirm":
        case, _ack = await apply_readback_reply(existing, transcript, "text-input")
        return case
    return await _apply_update_transcript(existing, transcript, "text-input")


def apply_vitals_patch(case_id: str, patch: VitalsPatchRequest) -> CasePayload:
    existing = get_case(case_id)
    if not existing:
        raise KeyError(case_id)

    changed: dict[str, Any] = {}
    for k, val in patch.vitals.items():
        if k in Vitals.model_fields:
            setattr(existing.atmist.vitals, k, val)
            changed[f"vitals.{k}"] = val

    if patch.eta_min is not None:
        existing.atmist.eta_min = patch.eta_min
        changed["eta_min"] = patch.eta_min
    if patch.allergies is not None:
        existing.atmist.allergies = patch.allergies
        changed["allergies"] = patch.allergies
    if patch.time_of_onset_min is not None:
        existing.atmist.time_of_onset_min = patch.time_of_onset_min
        changed["time_of_onset_min"] = patch.time_of_onset_min

    checked_map = {item.id: item.checked for item in existing.scoring.esi.bay_prep}
    existing.scoring = _score_case(existing.atmist, existing_checked=checked_map)
    existing.followup = pick_followup(existing.atmist)
    # The paramedic typed the value themselves: that answers any pending read-back
    existing.readback = None
    existing.vitals_confirmed = True
    existing.vitals_confirmed_by = "tap"
    now = utc_now_iso()
    existing.updated_at = now
    existing.timeline.append(
        TimelineEntry(
            timestamp=now,
            source="chip",
            changed_fields=changed,
            vitals_snapshot=existing.atmist.vitals.model_copy(deep=True),
            news2_total=existing.scoring.news2.total_score,
            esi_level=existing.scoring.esi.level,
        )
    )
    save_case(existing)
    return existing


def ingest_sms_packet(packet: str) -> tuple[CasePayload, bool]:
    """Decode a 2G packet. Returns (case, created): updates the existing case when the packet carries its ID."""
    atmist, _claimed_esi = decode_sms_packet(packet)
    now = utc_now_iso()

    existing_id = extract_case_ref(packet)
    existing = get_case(existing_id) if existing_id else None
    if existing:
        merged, changed, treatments_added = _merge_atmist(
            existing.atmist, atmist, preserve_identity_and_complaint=True
        )
        checked_map = {item.id: item.checked for item in existing.scoring.esi.bay_prep}
        scoring = _score_case(merged, existing_checked=checked_map)
        existing.atmist = merged
        existing.scoring = scoring
        existing.via_sms = True
        existing.updated_at = now
        existing.timeline.append(
            TimelineEntry(
                timestamp=now,
                source="sms",
                transcript=packet,
                changed_fields=changed or {"via_sms": True},
                vitals_snapshot=merged.vitals.model_copy(deep=True),
                treatments_added=treatments_added,
                news2_total=scoring.news2.total_score,
                esi_level=scoring.esi.level,
            )
        )
        save_case(existing)
        log_audit(
            case_id=existing.id,
            event_type="sms.update",
            created_at=now,
            transcript=packet,
            validated_obj=atmist.model_dump(),
            provider="sms-decoder",
        )
        return existing, False

    scoring = _score_case(atmist)
    case_id = f"GH-{uuid.uuid4().hex[:6].upper()}"

    case = CasePayload(
        id=case_id,
        via_sms=True,
        created_at=now,
        updated_at=now,
        atmist=atmist,
        scoring=scoring,
        followup=None,
        transcript=f"[2G SMS PACKET] {packet}",
        asr_provider="sms-2g",
        llm_provider="sms-decoder",
        timeline=[
            TimelineEntry(
                timestamp=now,
                source="sms",
                transcript=packet,
                changed_fields={"via_sms": True},
                vitals_snapshot=atmist.vitals.model_copy(deep=True),
                treatments_added=list(atmist.treatments),
                news2_total=scoring.news2.total_score,
                esi_level=scoring.esi.level,
            )
        ],
    )
    save_case(case)
    log_audit(
        case_id=case.id,
        event_type="sms.ingest",
        created_at=now,
        transcript=packet,
        validated_obj=atmist.model_dump(),
        provider="sms-decoder",
    )
    return case, True


# ---------------------------------------------------------------------------------------------
# Read-back confirmation
# ---------------------------------------------------------------------------------------------

def _confirm_entry(case: CasePayload, transcript: Optional[str], now: str, how: str) -> TimelineEntry:
    return TimelineEntry(
        timestamp=now,
        source="confirm",
        transcript=transcript,
        changed_fields={"vitals_confirmed": how},
        vitals_snapshot=case.atmist.vitals.model_copy(deep=True),
        news2_total=case.scoring.news2.total_score,
        esi_level=case.scoring.esi.level,
    )


async def apply_readback_reply(
    existing: CasePayload, transcript: str, asr_provider: str
) -> tuple[CasePayload, str]:
    """Handle the paramedic's reply to a read-back. Returns (case, sentence for the phone to speak).
    A plain yes costs no AI call: it is matched against a fixed word list."""
    kind = classify_reply(transcript)
    now = utc_now_iso()

    if kind == "confirm":
        existing.readback = None
        existing.vitals_confirmed = True
        existing.vitals_confirmed_by = "voice"
        existing.updated_at = now
        existing.timeline.append(_confirm_entry(existing, transcript, now, "voice"))
        save_case(existing)
        log_audit(case_id=existing.id, event_type="readback.confirm", created_at=now,
                  transcript=transcript, provider=asr_provider)
        return existing, "Vitals confirmed."

    if kind == "correction":
        before = existing.atmist.model_copy(deep=True)
        case = await _apply_answer_transcript(existing, transcript, asr_provider, "confirm_vitals", source="confirm")
        changed = case.timeline[-1].changed_fields if case.timeline else {}
        fields = changed_readback_fields(changed)
        ack_rb = build_readback(case.atmist, only=fields, prefix="Corrected") if fields else None
        if not fields:
            # Nothing usable was extracted: keep the read-back open and ask again
            case.atmist = before
            save_case(case)
            return case, "Sorry, I did not catch that. Say the right value, for example: pulse 128, or: responds to voice."
        case.readback = None
        case.vitals_confirmed = True
        case.vitals_confirmed_by = "correction"
        save_case(case)
        return case, ack_rb.text if ack_rb else "Correction saved."

    if kind == "deny":
        return existing, "Please say the right number, for example: pulse 128."
    return existing, "Sorry, say correct, or say the right number."


async def process_readback_reply(
    case_id: str,
    audio_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    transcript_hint: Optional[str] = None,
) -> tuple[CasePayload, str]:
    existing = get_case(case_id)
    if not existing:
        raise KeyError(case_id)
    asr_res = await transcribe_audio(
        audio_bytes, filename=filename, content_type=content_type, transcript_hint=transcript_hint
    )
    return await apply_readback_reply(existing, asr_res.transcript, asr_res.provider)


def confirm_vitals_tap(case_id: str) -> CasePayload:
    existing = get_case(case_id)
    if not existing:
        raise KeyError(case_id)
    now = utc_now_iso()
    existing.readback = None
    existing.vitals_confirmed = True
    existing.vitals_confirmed_by = "tap"
    existing.updated_at = now
    existing.timeline.append(_confirm_entry(existing, None, now, "tap"))
    save_case(existing)
    log_audit(case_id=existing.id, event_type="readback.tap", created_at=now, provider="tap")
    return existing


# ---------------------------------------------------------------------------------------------
# Two-way conversation: incremental ATMIST merge + deterministic re-scoring per voice / text turn
# ---------------------------------------------------------------------------------------------

class MergeResult:
    """Outcome of merging one conversation turn into the case's ATMIST record."""

    def __init__(self, atmist: ATMIST, changed: dict[str, Any], treatments_added: list[str],
                 provider: Optional[str], raw_llm_output: Optional[str], extracted: Optional[ATMIST]) -> None:
        self.atmist = atmist
        self.changed = changed
        self.treatments_added = treatments_added
        self.provider = provider
        self.raw_llm_output = raw_llm_output
        self.extracted = extracted


async def merge_atmist_update(existing_atmist: ATMIST, new_turn_text: str) -> MergeResult:
    """Merge only what a new attender / EMT turn states into the case's ATMIST.

    Extraction runs in update mode (unmentioned fields come back null) and _merge_atmist copies only
    non-null values, so earlier confirmed fields are never wiped. Identity and complaint are filled
    only when still empty. If no extractor answers (no keys and MOCK_AI_FALLBACK off), the record is
    returned unchanged: a conversation message must never fail because extraction did.
    """
    text = (new_turn_text or "").strip()
    if not text:
        return MergeResult(existing_atmist.model_copy(deep=True), {}, [], None, None, None)
    try:
        ext = await extract_atmist(text, is_update=True)
    except Exception:
        return MergeResult(existing_atmist.model_copy(deep=True), {}, [], "unavailable", None, None)
    merged, changed, treatments_added = _merge_atmist(
        existing_atmist, ext.atmist, preserve_identity_and_complaint=True
    )
    return MergeResult(merged, changed, treatments_added, ext.provider, ext.raw_llm_output, ext.atmist)


def acuity_worsened(prev_news2: int, prev_esi: int, new_news2: int, new_esi: int) -> bool:
    """Escalation rule for conversation turns: NEWS2 up by >= 2, or ESI moves to a more urgent
    level (lower number)."""
    return (new_news2 - prev_news2) >= 2 or new_esi < prev_esi


class ConversationTurnResult:
    def __init__(self, case: CasePayload, changed: dict[str, Any], prev_news2: int, prev_esi: int) -> None:
        self.case = case
        self.changed = changed
        self.prev_news2 = prev_news2
        self.prev_esi = prev_esi

    @property
    def new_news2(self) -> int:
        return self.case.scoring.news2.total_score

    @property
    def new_esi(self) -> int:
        return self.case.scoring.esi.level

    @property
    def acuity_changed(self) -> bool:
        return self.new_news2 != self.prev_news2 or self.new_esi != self.prev_esi

    @property
    def worsened(self) -> bool:
        return acuity_worsened(self.prev_news2, self.prev_esi, self.new_news2, self.new_esi)


async def process_conversation_turn(case_id: str, transcript: str) -> ConversationTurnResult:
    """Apply one attender / EMT conversation turn: merge new facts, re-run compute_news2 and
    compute_esi (deterministic, the only acuity authority) and record a timeline entry if anything
    changed. Raises KeyError for an unknown case."""
    existing = get_case(case_id)
    if not existing:
        raise KeyError(case_id)
    prev_news2 = existing.scoring.news2.total_score
    prev_esi = existing.scoring.esi.level

    result = await merge_atmist_update(existing.atmist, transcript)
    if not result.changed:
        return ConversationTurnResult(existing, {}, prev_news2, prev_esi)

    checked_map = {item.id: item.checked for item in existing.scoring.esi.bay_prep}
    scoring = _score_case(result.atmist, existing_checked=checked_map)
    now = utc_now_iso()
    existing.atmist = result.atmist
    existing.scoring = scoring
    existing.followup = pick_followup(result.atmist)
    existing.updated_at = now
    # New numbers heard in conversation are read back to the ambulance like any en-route update
    update_fields = changed_readback_fields(result.changed)
    if update_fields:
        readback = build_readback(result.atmist, only=update_fields, prefix="Heard update")
        if readback:
            existing.readback = readback
            existing.vitals_confirmed = False
            existing.vitals_confirmed_by = None
    existing.timeline.append(
        TimelineEntry(
            timestamp=now,
            source="conversation",
            transcript=transcript,
            changed_fields=result.changed,
            vitals_snapshot=result.atmist.vitals.model_copy(deep=True),
            treatments_added=result.treatments_added,
            news2_total=scoring.news2.total_score,
            esi_level=scoring.esi.level,
        )
    )
    save_case(existing)
    log_audit(
        case_id=existing.id,
        event_type="conversation.merge",
        created_at=now,
        transcript=transcript,
        raw_llm_output=result.raw_llm_output,
        validated_obj=result.extracted.model_dump() if result.extracted else None,
        provider=result.provider,
    )
    return ConversationTurnResult(existing, result.changed, prev_news2, prev_esi)
