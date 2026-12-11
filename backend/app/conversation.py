"""Two-way attender / EMT <-> ER clinician conversation: audio storage, per-case WebSocket hub,
and the live turn pipeline (incremental ATMIST merge -> deterministic re-score -> acuity alert ->
role-aware copilot suggestions)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from fastapi import HTTPException, WebSocket

from app.config import get_settings
from app.copilot import (
    ATTENDER_SIDE,
    attender_language,
    detect_language,
    drafts_to_rows,
    generate_suggestions,
    llm_available,
    offline_clinical_normalization,
    translate_known_er_text,
    translate_turn,
)
from app.db import (
    CaseMessageRow,
    add_message,
    get_case,
    list_messages,
    list_suggestions,
    replace_active_suggestions,
    update_message_translation,
)
from app.pipeline import process_conversation_turn
from app.schema import AISuggestion, AI_SUGGESTION_LABEL, AcuitySnapshot, CaseMessage, CasePayload, utc_now_iso

log = logging.getLogger("goldenhour.conversation")

# Portal role (from the sign-in token) -> conversation roles it may speak as
PORTAL_SENDER_ROLES: dict[str, tuple[str, ...]] = {
    "emt": ("attender", "emt"),
    "er": ("er_clinician",),
}
# Portal role -> which suggestions it sees
PORTAL_SUGGESTION_TARGET: dict[str, str] = {"emt": "attender", "er": "er_clinician"}
DEFAULT_SENDER_ROLE = {"emt": "attender", "er": "er_clinician"}

ALLOWED_AUDIO_TYPES: dict[str, str] = {
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    # Some browsers label an audio-only MediaRecorder clip as video/webm or video/mp4
    "video/webm": ".webm",
    "video/mp4": ".m4a",
}
_EXT_TO_TYPE = {".webm": "audio/webm", ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".mp4": "audio/mp4",
                ".aac": "audio/aac", ".mp3": "audio/mpeg", ".wav": "audio/wav"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# ---------------------------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------------------------

def resolve_sender_role(portal_role: str, requested: Optional[str]) -> str:
    allowed = PORTAL_SENDER_ROLES.get(portal_role)
    if not allowed:
        raise HTTPException(status_code=403, detail="Only the EMT / attender or ER portal can send messages")
    if not requested:
        return DEFAULT_SENDER_ROLE[portal_role]
    if requested not in allowed:
        raise HTTPException(status_code=403, detail=f"The {portal_role.upper()} portal cannot send as {requested}")
    return requested


def require_case(case_id: str) -> CasePayload:
    if not _SAFE_ID.match(case_id or ""):
        raise HTTPException(status_code=404, detail="Case not found")
    case = get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    return case


def acuity_snapshot(case: CasePayload) -> AcuitySnapshot:
    return AcuitySnapshot(
        news2_total=case.scoring.news2.total_score,
        news2_band=case.scoring.news2.risk_band,
        news2_partial=case.scoring.news2.is_partial,
        esi_level=case.scoring.esi.level,
        esi_label=case.scoring.esi.label,
    )


# ---------------------------------------------------------------------------------------------
# Audio storage
# ---------------------------------------------------------------------------------------------

def normalise_audio_type(content_type: Optional[str], filename: Optional[str]) -> tuple[str, str]:
    """Return (mime type, file extension) for an allowed audio upload, else raise 415."""
    base = (content_type or "").split(";", 1)[0].strip().lower()
    if base in ALLOWED_AUDIO_TYPES:
        ext = ALLOWED_AUDIO_TYPES[base]
        mime = _EXT_TO_TYPE.get(ext, base) if base.startswith("video/") else base
        return mime, ext
    if base in ("", "application/octet-stream") and filename and "." in filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower()
        if ext in _EXT_TO_TYPE:
            return _EXT_TO_TYPE[ext], (".m4a" if ext == ".mp4" else ext)
    raise HTTPException(status_code=415, detail=f"Unsupported audio type: {base or 'unknown'}")


def media_root() -> Path:
    return Path(get_settings().media_dir).expanduser().resolve()


def store_audio(case_id: str, message_id: str, data: bytes, ext: str) -> str:
    """Write the clip to <media_dir>/<case_id>/<message_id><ext>. Returns the stored path."""
    if not (_SAFE_ID.match(case_id) and _SAFE_ID.match(message_id)):
        raise HTTPException(status_code=400, detail="Invalid id")
    root = media_root()
    folder = (root / case_id).resolve()
    if root not in folder.parents:
        raise HTTPException(status_code=400, detail="Invalid case id")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{message_id}{ext}"
    path.write_bytes(data)
    return str(path)


def resolve_audio_path(stored: str) -> Optional[Path]:
    """Stored path, only if it still lies inside the media directory."""
    try:
        path = Path(stored).resolve()
    except (OSError, RuntimeError):
        return None
    root = media_root()
    if root not in path.parents or not path.is_file():
        return None
    return path


# ---------------------------------------------------------------------------------------------
# Per-case WebSocket hub
# ---------------------------------------------------------------------------------------------

class CaseConversationHub:
    """Clients watching one case's conversation. Value = portal role (emt / er / admin)."""

    def __init__(self) -> None:
        self.clients: dict[str, dict[WebSocket, str]] = {}
        self.recording: dict[WebSocket, str] = {}

    async def connect(self, case_id: str, ws: WebSocket, portal_role: str) -> None:
        await ws.accept(subprotocol="bearer")
        self.clients.setdefault(case_id, {})[ws] = portal_role

    def disconnect(self, case_id: str, ws: WebSocket) -> Optional[str]:
        """Remove ws. Returns the conversation role it was recording as, if it was mid-recording."""
        clients = self.clients.get(case_id)
        if clients:
            clients.pop(ws, None)
            if not clients:
                self.clients.pop(case_id, None)
        return self.recording.pop(ws, None)

    def client_count(self, case_id: str) -> int:
        return len(self.clients.get(case_id, {}))

    async def broadcast(
        self,
        case_id: str,
        event: str,
        data: Any,
        portal_roles: Optional[set[str]] = None,
        exclude: Optional[WebSocket] = None,
    ) -> None:
        message = {"event": event, "data": data}
        stale: list[WebSocket] = []
        for ws, role in list(self.clients.get(case_id, {}).items()):
            if ws is exclude or (portal_roles is not None and role not in portal_roles):
                continue
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(case_id, ws)

    async def broadcast_suggestions(self, case_id: str, target_role: str, suggestions: list[AISuggestion],
                                    provider: Optional[str] = None, attender_lang: Optional[str] = None) -> None:
        portal = "emt" if target_role == "attender" else "er"
        await self.broadcast(
            case_id,
            "suggestions.updated",
            {
                "case_id": case_id,
                "target_role": target_role,
                "ai_label": AI_SUGGESTION_LABEL,
                "provider": provider,
                "attender_language": attender_lang,
                "suggestions": [s.model_dump() for s in suggestions],
            },
            portal_roles={portal, "admin"},
        )


conversation_hub = CaseConversationHub()

# One turn at a time per case, so two quick messages cannot race on the case record
_case_locks: dict[str, asyncio.Lock] = {}


def _lock_for(case_id: str) -> asyncio.Lock:
    lock = _case_locks.get(case_id)
    if lock is None:
        lock = asyncio.Lock()
        _case_locks[case_id] = lock
    return lock


# ---------------------------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------------------------

async def create_message(
    case: CasePayload,
    sender_role: str,
    message_type: str,
    transcript: Optional[str],
    *,
    message_id: Optional[str] = None,
    audio_path: Optional[str] = None,
    audio_mime_type: Optional[str] = None,
    duration_sec: Optional[float] = None,
    target_language: Optional[str] = None,
    translated_override: Optional[str] = None,
    language_hint: Optional[str] = None,
    meta: Optional[dict[str, Any]] = None,
) -> CaseMessage:
    """Persist one message (with an instant offline translation where possible) and broadcast
    message.created to everyone watching the case."""
    text = (transcript or "").strip() or None
    detected = detect_language(text, language_hint) if text else None
    translated = translated_override
    if translated is None and text:
        if sender_role in ATTENDER_SIDE:
            translated = offline_clinical_normalization(text)
        elif sender_role == "er_clinician":
            lang = attender_language(case, list_messages(case.id), target_language)
            translated = translate_known_er_text(text, lang)

    row = CaseMessageRow(
        id=message_id or new_message_id(),
        case_id=case.id,
        sender_role=sender_role,
        message_type=message_type,
        audio_path=audio_path,
        audio_mime_type=audio_mime_type,
        duration_sec=duration_sec,
        raw_transcript=text,
        translated_text=translated,
        detected_language=detected,
        created_at=utc_now_iso(),
        meta_json=json.dumps(meta, ensure_ascii=False) if meta else None,
    )
    message = add_message(row)
    await conversation_hub.broadcast(case.id, "message.created", message.model_dump())
    return message


def new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------------------------
# Copilot suggestions
# ---------------------------------------------------------------------------------------------

def _excluded_texts(case_id: str) -> set[str]:
    """Suggestions already sent or dismissed are not offered again."""
    out: set[str] = set()
    for s in list_suggestions(case_id):
        if s.status in ("used", "dismissed"):
            out.add(s.suggestion_text)
    return out


async def refresh_suggestions(case_id: str, preferred_language: Optional[str] = None) -> dict[str, list[AISuggestion]]:
    case = get_case(case_id)
    if not case:
        return {}
    messages = list_messages(case_id)
    lang = attender_language(case, messages, preferred_language)
    result = await generate_suggestions(case, messages, lang, _excluded_texts(case_id))
    saved = {
        "er_clinician": replace_active_suggestions(
            case_id, "er_clinician", drafts_to_rows(case_id, "er_clinician", result.er_clinician, result.provider)
        ),
        "attender": replace_active_suggestions(
            case_id, "attender", drafts_to_rows(case_id, "attender", result.attender, result.provider)
        ),
    }
    for target, suggestions in saved.items():
        await conversation_hub.broadcast_suggestions(case_id, target, suggestions, result.provider, lang)
    return saved


# ---------------------------------------------------------------------------------------------
# Live turn pipeline (runs after the HTTP response; TestClient runs it before returning)
# ---------------------------------------------------------------------------------------------

CaseUpdatedCallback = Callable[[CasePayload], Awaitable[None]]


def _alert_text(prev_news2: int, new_news2: int, prev_esi: int, new_esi: int, band: str) -> str:
    parts = []
    if new_news2 != prev_news2:
        parts.append(f"NEWS2 {prev_news2} → {new_news2} ({band})")
    if new_esi != prev_esi:
        parts.append(f"ESI {prev_esi} → {new_esi}")
    return "Acuity escalated: " + "; ".join(parts) + ". Scores computed by deterministic NEWS2 / ESI rules."


async def run_turn_pipeline(
    case_id: str,
    message: CaseMessage,
    target_language: Optional[str] = None,
    on_case_updated: Optional[CaseUpdatedCallback] = None,
) -> None:
    """After a new attender / EMT or ER message: translate (LLM if configured), merge ATMIST and
    re-score (attender side only), raise an acuity alert on escalation, then refresh suggestions."""
    try:
        async with _lock_for(case_id):
            await _translate_with_llm(case_id, message, target_language)

            if message.sender_role in ATTENDER_SIDE and message.raw_transcript:
                # Use the English normalisation when there is one: the extractor reads it best
                text = message.raw_transcript
                if message.translated_text and message.detected_language in ("ta", "hi", "mixed"):
                    text = f"{message.raw_transcript}\n{message.translated_text}"
                turn = await process_conversation_turn(case_id, text)
                if turn.changed:
                    case = turn.case
                    payload = {
                        "case_id": case_id,
                        "message_id": message.id,
                        "changed_fields": turn.changed,
                        "previous": {"news2_total": turn.prev_news2, "esi_level": turn.prev_esi},
                        "current": acuity_snapshot(case).model_dump(),
                        "acuity_changed": turn.acuity_changed,
                        "worsened": turn.worsened,
                        "case": case.model_dump(),
                    }
                    await conversation_hub.broadcast(
                        case_id, "case.acuity_updated" if turn.acuity_changed else "case.updated", payload
                    )
                    if on_case_updated:
                        await on_case_updated(case)
                    if turn.worsened:
                        latest = get_case(case_id) or case
                        await create_message(
                            latest,
                            "system",
                            "acuity_alert",
                            _alert_text(turn.prev_news2, turn.new_news2, turn.prev_esi, turn.new_esi,
                                        latest.scoring.news2.risk_band),
                            meta={
                                "news2_from": turn.prev_news2, "news2_to": turn.new_news2,
                                "esi_from": turn.prev_esi, "esi_to": turn.new_esi,
                                "trigger_message_id": message.id,
                            },
                        )

            await refresh_suggestions(case_id, target_language)
    except Exception:  # never let a background turn crash the server
        log.exception("conversation turn pipeline failed for case %s", case_id)


async def _translate_with_llm(case_id: str, message: CaseMessage, target_language: Optional[str]) -> None:
    if not message.raw_transcript or not llm_available():
        return
    if message.sender_role in ATTENDER_SIDE:
        if message.detected_language == "en":
            return
        target = "en"
    elif message.sender_role == "er_clinician":
        case = get_case(case_id)
        target = attender_language(case, list_messages(case_id), target_language)
        if target == "en" or message.translated_text:
            return
    else:
        return
    translated = await translate_turn(message.raw_transcript, target)  # type: ignore[arg-type]
    if not translated:
        return
    text, detected = translated
    if message.sender_role == "er_clinician":
        detected = message.detected_language or "en"  # the ER's own language does not change
    updated = update_message_translation(message.id, text, detected)
    if updated:
        message.translated_text = updated.translated_text
        message.detected_language = updated.detected_language
        await conversation_hub.broadcast(case_id, "message.updated", updated.model_dump())
