"""FastAPI application entry point, REST routes, and WebSocket hub."""

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, Optional
from uuid import UUID
import re

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import httpx
from pydantic import BaseModel, Field

from app import sms_gateway
from app.asr import ASRError, local_asr_available, transcribe_audio
from app.config import get_settings
from app import conversation as convo
from app.copilot import attender_language, llm_available
from app.db import (
    UserProfile,
    conversation_stats,
    get_case,
    get_engine,
    get_message_row,
    get_suggestion,
    init_db,
    list_cases,
    list_messages,
    list_suggestions,
    log_audit,
    mark_messages_read,
    save_case,
    set_suggestion_status,
)
from app.extract import ExtractionError, warm_up_local_llm
from app.pipeline import (
    EmptyHandoverError,
    apply_vitals_patch,
    confirm_vitals_tap,
    process_readback_reply,
    ingest_sms_packet,
    process_enroute_update,
    process_followup_answer,
    process_new_handover,
    process_text_handover,
)
from app.schema import (
    AI_SUGGESTION_LABEL,
    BayReadyRequest,
    CaseMessage,
    CasePayload,
    ConversationResponse,
    TextMessageRequest,
    ChecklistToggleRequest,
    HandoverResponse,
    SMSIngestRequest,
    VitalsPatchRequest,
    utc_now_iso,
)
from sqlmodel import Session, select


class ConnectionHub:
    """Manages live WebSocket clients for the ER board and individual EMT phones."""

    def __init__(self) -> None:
        self.er_clients: set[WebSocket] = set()
        self.emt_clients: dict[str, set[WebSocket]] = {}

    async def connect_er(self, ws: WebSocket) -> None:
        await ws.accept(subprotocol="bearer")
        self.er_clients.add(ws)

    def disconnect_er(self, ws: WebSocket) -> None:
        self.er_clients.discard(ws)

    async def connect_emt(self, case_id: str, ws: WebSocket) -> None:
        await ws.accept(subprotocol="bearer")
        self.emt_clients.setdefault(case_id, set()).add(ws)

    def disconnect_emt(self, case_id: str, ws: WebSocket) -> None:
        clients = self.emt_clients.get(case_id)
        if clients:
            clients.discard(ws)
            if not clients:
                self.emt_clients.pop(case_id, None)

    async def broadcast_er(self, event: str, payload: dict[str, Any]) -> None:
        message = {"event": event, "data": payload}
        stale: list[WebSocket] = []
        for ws in list(self.er_clients):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect_er(ws)

    async def send_emt(self, case_id: str, event: str, payload: dict[str, Any]) -> None:
        message = {"event": event, "data": payload}
        stale: list[WebSocket] = []
        for ws in list(self.emt_clients.get(case_id, set())):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect_emt(case_id, ws)


hub = ConnectionHub()


async def _warm_up_local_ai() -> None:
    """Load the local Whisper and Ollama models in the background, so the server answers /health
    straight away and the first handover does not pay the model-loading time."""
    s = get_settings()
    if local_asr_available() and (not s.groq_api_key or s.groq_api_key.startswith("gsk_your_")):
        try:
            from app.asr import _get_local_whisper_model
            await asyncio.to_thread(_get_local_whisper_model, s.local_whisper_model)
        except Exception:
            pass
    await warm_up_local_llm()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    warm_up = asyncio.create_task(_warm_up_local_ai())
    yield
    warm_up.cancel()


settings = get_settings()
app = FastAPI(title="GoldenHour Voice API", version="0.1.0", lifespan=lifespan)

def cors_options(s: Any = None) -> dict[str, Any]:
    """CORS settings. Never pairs allow_origins=["*"] with allow_credentials=True."""
    s = s or get_settings()
    origins = s.cors_origin_list
    return {
        "allow_origins": origins,
        "allow_credentials": s.cors_allow_credentials,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }


app.add_middleware(CORSMiddleware, **cors_options(settings))


# Fixed tokens the frontend sends in demo mode. Accepted only while demo_auth_enabled is true
# (by default: only when Supabase is not configured), and never grant the admin role.
DEMO_TOKENS = {"demo-emt": "emt", "demo-er": "er"}


async def _authenticate_token(token: str) -> str:
    """Validate a Supabase access token and return the assigned portal role."""
    settings = get_settings()
    if settings.demo_auth_enabled and token in DEMO_TOKENS:
        return DEMO_TOKENS[token]
    if not settings.supabase_configured:
        raise HTTPException(status_code=503, detail="Supabase authentication is not configured")

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(
                f"{settings.supabase_url.rstrip('/')}/auth/v1/user",
                headers={
                    "apikey": settings.supabase_anon_key,
                    "Authorization": f"Bearer {token}",
                },
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="Unable to verify sign-in with Supabase") from exc

    if response.status_code in (401, 403):
        raise HTTPException(status_code=401, detail="Sign-in is expired or invalid")
    if response.is_error:
        raise HTTPException(status_code=503, detail="Supabase sign-in verification failed")

    try:
        user_data = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="Invalid response from Supabase sign-in verification") from exc
    email = user_data.get("email") if isinstance(user_data, dict) else None
    confirmed_at = user_data.get("email_confirmed_at") if isinstance(user_data, dict) else None
    if isinstance(email, str) and email.strip().lower() in settings.admin_email_list:
        if not confirmed_at:
            raise HTTPException(status_code=403, detail="Admin email must be confirmed")
        return "admin"

    user_id = user_data.get("id") if isinstance(user_data, dict) else None
    try:
        auth_user_id = UUID(user_id)
    except (TypeError, ValueError, AttributeError) as exc:
        raise HTTPException(status_code=403, detail="This account has no valid user profile") from exc

    with Session(get_engine()) as session:
        profile = session.get(UserProfile, auth_user_id)
    if not profile:
        raise HTTPException(status_code=403, detail="This account has no portal profile")
    if profile.portal_role not in ("emt", "er"):
        raise HTTPException(status_code=403, detail="This account has an invalid portal role")
    if profile.status != "approved":
        raise HTTPException(status_code=403, detail="ER access is pending administrator approval")
    return profile.portal_role


# Conversation routes are open to both portals; each endpoint checks the caller's role itself.
_CONVERSATION_PATH = re.compile(r"^/api/cases/[^/]+/(?:messages|suggestions)(?:/|$)")


def _required_portal(path: str, method: str) -> Optional[str]:
    if path.startswith("/api/admin/"):
        return "admin"
    if _CONVERSATION_PATH.match(path):
        return None
    if path == "/api/me" or (method == "GET" and path.startswith("/api/cases/")):
        return None
    if method == "GET" and path == "/api/cases":
        return "er"
    if path == "/api/sms/ingest" or path.endswith("/checklist") or path.endswith("/bay-ready"):
        return "er"
    if path == "/api/cases/close":
        return "er"
    return "emt"


@app.middleware("http")
async def require_signed_in_portal(request: Request, call_next):
    path = request.url.path
    if (
        request.method == "OPTIONS"
        or not path.startswith("/api/")
        or path.startswith("/api/sms/webhook")
    ):
        return await call_next(request)

    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return JSONResponse({"detail": "Sign-in required"}, status_code=401)

    try:
        role = await _authenticate_token(token.strip())
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    required_role = _required_portal(path, request.method)
    if required_role and role != required_role:
        return JSONResponse({"detail": f"{required_role.upper()} portal access required"}, status_code=403)
    request.state.portal_role = role
    return await call_next(request)


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "groq_configured": bool(s.groq_api_key and not s.groq_api_key.startswith("gsk_your_")),
        "gemini_configured": bool(s.gemini_api_key and not s.gemini_api_key.startswith("AIza_your_")),
        "local_asr_fallback": s.enable_local_asr_fallback,
        "mock_ai_fallback": s.mock_ai_fallback,
        "auth_mode": "demo" if s.demo_auth_enabled else "supabase",
        "local_asr": local_asr_available(),
        "local_llm": s.local_llm_configured,
        "local_llm_model": s.ollama_model if s.local_llm_configured else None,
    }


@app.get("/api/me")
def current_user(request: Request) -> dict[str, str]:
    return {"role": request.state.portal_role}


@app.get("/api/admin/pending-er-users")
def list_pending_er_users() -> list[dict[str, str]]:
    with Session(get_engine()) as session:
        profiles = session.exec(
            select(UserProfile)
            .where(UserProfile.portal_role == "er", UserProfile.status == "pending")
            .order_by(UserProfile.email)
        ).all()
    return [
        {"user_id": str(profile.user_id), "email": profile.email, "status": profile.status}
        for profile in profiles
    ]


@app.post("/api/admin/users/{user_id}/approve")
def approve_er_user(user_id: UUID) -> dict[str, str]:
    with Session(get_engine()) as session:
        profile = session.get(UserProfile, user_id)
        if not profile:
            raise HTTPException(status_code=404, detail="User profile not found")
        if profile.portal_role != "er":
            raise HTTPException(status_code=400, detail="Only ER users can be approved here")
        if profile.status != "pending":
            raise HTTPException(status_code=409, detail="ER user is not pending approval")
        profile.status = "approved"
        session.add(profile)
        session.commit()
        session.refresh(profile)
    return {"user_id": str(profile.user_id), "email": profile.email, "status": profile.status}


@app.get("/api/cases", response_model=list[CasePayload])
def get_cases() -> list[CasePayload]:
    return list_cases()


@app.get("/api/cases/{case_id}", response_model=CasePayload)
def get_case_by_id(case_id: str) -> CasePayload:
    case = get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    return case


class TextHandoverRequest(BaseModel):
    transcript: str = Field(min_length=2)
    case_id: Optional[str] = None
    mode: str = "initial"
    question_id: Optional[str] = None


@app.post("/api/handover/text", response_model=HandoverResponse)
async def create_text_handover(body: TextHandoverRequest) -> HandoverResponse:
    try:
        case = await process_text_handover(
            transcript=body.transcript,
            case_id=body.case_id,
            mode=body.mode,
            question_id=body.question_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc
    except EmptyHandoverError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ExtractionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    event_name = "case.created" if body.mode == "initial" or not body.case_id else (
        "vitals.appended" if body.mode == "update" else "case.updated"
    )
    await hub.broadcast_er(event_name, case.model_dump())
    return HandoverResponse(case=case, followup=case.followup)


@app.post("/api/handover", response_model=HandoverResponse)
async def create_handover(
    audio: UploadFile = File(...),
    transcript_hint: Optional[str] = Form(default=None),
) -> HandoverResponse:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    try:
        case = await process_new_handover(
            audio_bytes,
            audio.filename,
            audio.content_type,
            transcript_hint=transcript_hint,
        )
    except EmptyHandoverError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ASRError, ExtractionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    await hub.broadcast_er("case.created", case.model_dump())
    return HandoverResponse(case=case, followup=case.followup)


@app.post("/api/handover/{case_id}/answer", response_model=HandoverResponse)
async def answer_followup(
    case_id: str,
    audio: UploadFile = File(...),
    question_id: Optional[str] = Form(default=None),
    transcript_hint: Optional[str] = Form(default=None),
) -> HandoverResponse:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    try:
        case = await process_followup_answer(
            case_id=case_id,
            audio_bytes=audio_bytes,
            filename=audio.filename,
            content_type=audio.content_type,
            question_id=question_id,
            transcript_hint=transcript_hint,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc
    except (ASRError, ExtractionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    await hub.broadcast_er("case.updated", case.model_dump())
    return HandoverResponse(case=case, followup=case.followup)


@app.post("/api/handover/{case_id}/confirm", response_model=HandoverResponse)
async def confirm_readback_by_voice(
    case_id: str,
    audio: UploadFile = File(...),
    transcript_hint: Optional[str] = Form(default=None),
) -> HandoverResponse:
    """Paramedic's spoken reply to the vitals read-back: 'correct' or the right value."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    try:
        case, ack = await process_readback_reply(
            case_id=case_id,
            audio_bytes=audio_bytes,
            filename=audio.filename,
            content_type=audio.content_type,
            transcript_hint=transcript_hint,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc
    except (ASRError, ExtractionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    await hub.broadcast_er("case.updated", case.model_dump())
    return HandoverResponse(case=case, followup=case.followup, ack_text=ack)


@app.post("/api/cases/{case_id}/confirm-vitals", response_model=HandoverResponse)
async def confirm_readback_by_tap(case_id: str) -> HandoverResponse:
    try:
        case = confirm_vitals_tap(case_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc
    await hub.broadcast_er("case.updated", case.model_dump())
    return HandoverResponse(case=case, followup=case.followup, ack_text="Vitals confirmed.")


@app.post("/api/handover/{case_id}/update", response_model=HandoverResponse)
async def update_handover(
    case_id: str,
    audio: UploadFile = File(...),
    transcript_hint: Optional[str] = Form(default=None),
) -> HandoverResponse:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    try:
        case = await process_enroute_update(
            case_id=case_id,
            audio_bytes=audio_bytes,
            filename=audio.filename,
            content_type=audio.content_type,
            transcript_hint=transcript_hint,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc
    except (ASRError, ExtractionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    await hub.broadcast_er("vitals.appended", case.model_dump())
    return HandoverResponse(case=case, followup=case.followup)


@app.patch("/api/cases/{case_id}/vitals", response_model=HandoverResponse)
async def patch_vitals(case_id: str, body: VitalsPatchRequest) -> HandoverResponse:
    try:
        case = apply_vitals_patch(case_id, body)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Case not found") from exc

    await hub.broadcast_er("case.updated", case.model_dump())
    return HandoverResponse(case=case, followup=case.followup)


@app.post("/api/cases/{case_id}/checklist", response_model=CasePayload)
async def toggle_checklist(case_id: str, body: ChecklistToggleRequest) -> CasePayload:
    case = get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    for item in case.scoring.esi.bay_prep:
        if item.id == body.item_id:
            item.checked = body.checked
    case.updated_at = utc_now_iso()
    save_case(case)
    await hub.broadcast_er("case.updated", case.model_dump())
    return case


class CloseCasesRequest(BaseModel):
    case_ids: list[str] = Field(default_factory=list)
    all: bool = False


@app.post("/api/cases/close")
async def close_cases(body: CloseCasesRequest) -> dict[str, list[str]]:
    """ER removes handled cases from the board. Cases are closed, not deleted: they stay in the
    database with an audit entry, and every open ER board drops them live."""
    targets = [c.id for c in list_cases()] if body.all else body.case_ids
    closed: list[str] = []
    now = utc_now_iso()
    for case_id in dict.fromkeys(targets):
        case = get_case(case_id)
        if not case or case.status == "closed":
            continue
        case.status = "closed"
        case.updated_at = now
        save_case(case)
        log_audit(case_id=case.id, event_type="case.closed", created_at=now, provider="er-board")
        closed.append(case.id)
    if closed:
        await hub.broadcast_er("cases.removed", {"case_ids": closed})
    return {"closed": closed}


@app.post("/api/cases/{case_id}/bay-ready", response_model=CasePayload)
async def mark_bay_ready(case_id: str, body: BayReadyRequest) -> CasePayload:
    case = get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    case.status = "bay_ready"
    case.bay_number = body.bay_number
    case.updated_at = utc_now_iso()
    save_case(case)

    payload = {"case_id": case.id, "bay_number": case.bay_number, "case": case.model_dump()}
    await hub.send_emt(case.id, "bay.ready", payload)
    await hub.broadcast_er("case.updated", case.model_dump())
    return case


@app.post("/api/sms/ingest", response_model=HandoverResponse)
async def sms_ingest(body: SMSIngestRequest) -> HandoverResponse:
    try:
        case, created = ingest_sms_packet(body.packet)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await hub.broadcast_er("case.created" if created else "case.updated", case.model_dump())
    return HandoverResponse(case=case, followup=None)


def _check_sms_token(request: Request) -> None:
    expected = get_settings().sms_webhook_token
    if not expected:
        raise HTTPException(status_code=503, detail="SMS webhook is off: set SMS_WEBHOOK_TOKEN in backend/.env")
    given = request.query_params.get("token") or request.headers.get("x-webhook-token")
    if not sms_gateway.token_ok(given, expected):
        raise HTTPException(status_code=401, detail="Wrong or missing token")


@app.get("/api/sms/webhook")
async def sms_webhook_check(request: Request) -> dict[str, Any]:
    """Lets the gateway phone test its URL and token without creating a case."""
    _check_sms_token(request)
    return {"ok": True, "message": "GoldenHour SMS webhook is reachable"}


@app.post("/api/sms/webhook")
async def sms_webhook(request: Request) -> dict[str, Any]:
    """SMS forwarded by the ER's Android gateway phone. Always answers 200 for a valid token, so the
    forwarder app does not retry ordinary SMS forever; only GH1 packets become cases."""
    _check_sms_token(request)
    texts, sender = sms_gateway.parse_body(await request.body(), request.headers.get("content-type", ""))
    packet = sms_gateway.find_packet(texts)
    if not packet:
        return {"ok": True, "ignored": True, "reason": "not a GoldenHour packet"}
    if sms_gateway.is_duplicate(packet):
        return {"ok": True, "ignored": True, "reason": "duplicate (already received)"}
    try:
        case, created = ingest_sms_packet(packet)
    except ValueError as exc:
        return {"ok": True, "ignored": True, "reason": f"unreadable packet: {exc}"}

    await hub.broadcast_er("case.created" if created else "case.updated", case.model_dump())
    return {"ok": True, "case_id": case.id, "created": created, "from": sms_gateway.mask_sender(sender)}


# ---------------------------------------------------------------------------------------------
# Two-way conversation + AI copilot
# ---------------------------------------------------------------------------------------------

async def _notify_er_board(case: CasePayload) -> None:
    await hub.broadcast_er("case.updated", case.model_dump())


def _portal_role(request: Request) -> str:
    return getattr(request.state, "portal_role", "")


def _viewer_suggestions(case_id: str, portal_role: str):
    if portal_role == "admin":
        return list_suggestions(case_id, status="active")
    target = convo.PORTAL_SUGGESTION_TARGET.get(portal_role)
    return list_suggestions(case_id, target_role=target, status="active") if target else []


def _use_suggestion(case_id: str, suggestion_id: str, portal: str):
    """Validate that the caller's side owns the suggestion and mark it used (adopted)."""
    suggestion = get_suggestion(case_id, suggestion_id)
    if not suggestion:
        raise HTTPException(status_code=404, detail="Suggestion not found")
    if suggestion.target_role != convo.PORTAL_SUGGESTION_TARGET.get(portal):
        raise HTTPException(status_code=403, detail="This suggestion belongs to the other side")
    if suggestion.status == "dismissed":
        raise HTTPException(status_code=409, detail="Suggestion was dismissed")
    set_suggestion_status(case_id, suggestion.id, "used")
    return suggestion


@app.get("/api/cases/{case_id}/messages", response_model=ConversationResponse)
async def get_conversation(case_id: str, request: Request, background: BackgroundTasks) -> ConversationResponse:
    """Ordered conversation history plus the caller's active AI suggestions."""
    case = convo.require_case(case_id)
    role = _portal_role(request)
    if role in convo.PORTAL_SENDER_ROLES:
        mark_messages_read(case_id, set(convo.PORTAL_SENDER_ROLES[role]), utc_now_iso())
    messages = list_messages(case_id)
    if not list_suggestions(case_id):
        # First look at this case: seed the copilot. Rule-based is instant; an LLM runs after the reply.
        if llm_available():
            background.add_task(convo.refresh_suggestions, case_id)
        else:
            await convo.refresh_suggestions(case_id)
    return ConversationResponse(
        case_id=case_id,
        viewer_role=role,
        attender_language=attender_language(case, messages),
        acuity=convo.acuity_snapshot(case),
        messages=messages,
        suggestions=_viewer_suggestions(case_id, role),
    )


@app.post("/api/cases/{case_id}/messages/voice", response_model=CaseMessage)
async def post_voice_message(
    case_id: str,
    request: Request,
    background: BackgroundTasks,
    audio: Optional[UploadFile] = File(default=None),
    transcript: Optional[str] = Form(default=None),
    sender_role: Optional[str] = Form(default=None),
    target_language: Optional[str] = Form(default=None),
    duration_sec: Optional[float] = Form(default=None),
    speech_lang: Optional[str] = Form(default=None),
    suggestion_id: Optional[str] = Form(default=None),
) -> CaseMessage:
    """Voice turn. Audio is stored and transcribed (Groq -> Gemini -> local Whisper -> the browser's
    own transcript). With no audio, the browser SpeechRecognition transcript alone is accepted
    (zero-key demo). If nothing can transcribe the clip it is still delivered as playable audio."""
    case = convo.require_case(case_id)
    role = convo.resolve_sender_role(_portal_role(request), sender_role)
    if target_language not in (None, "", "en", "ta", "hi"):
        raise HTTPException(status_code=422, detail="target_language must be en, ta or hi")
    target_language = target_language or None
    if duration_sec is not None and not (0 <= duration_sec <= 600):
        raise HTTPException(status_code=422, detail="duration_sec must be between 0 and 600")
    hint = (transcript or "").strip()[:2000] or None

    message_id = convo.new_message_id()
    audio_path: Optional[str] = None
    mime: Optional[str] = None
    text = hint
    asr_provider = "browser-speech-recognition" if hint else None
    if audio is not None:
        mime, ext = convo.normalise_audio_type(audio.content_type, audio.filename)
        limit = get_settings().max_audio_bytes
        data = await audio.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(status_code=413, detail=f"Voice clip is larger than {limit // (1024 * 1024)} MB")
        if not data:
            raise HTTPException(status_code=400, detail="Empty audio upload")
        audio_path = convo.store_audio(case_id, message_id, data, ext)
        try:
            asr = await transcribe_audio(data, filename=f"clip{ext}", content_type=mime, transcript_hint=hint)
            text, asr_provider = asr.transcript, asr.provider
        except ASRError:
            text, asr_provider = hint, None  # audio still plays on the other side
    elif not hint:
        raise HTTPException(status_code=422, detail="Send an audio clip or a transcript")
    if suggestion_id:  # reply recorded with a suggestion as its prompt: counts as adopted
        _use_suggestion(case_id, suggestion_id, _portal_role(request))

    message = await convo.create_message(
        case, role, "voice", text,
        message_id=message_id, audio_path=audio_path, audio_mime_type=mime,
        duration_sec=round(duration_sec, 1) if duration_sec is not None else None,
        target_language=target_language, language_hint=speech_lang,
    )
    log_audit(case_id=case_id, event_type=f"conversation.voice.{role}", created_at=message.created_at,
              transcript=text, provider=asr_provider)
    background.add_task(convo.run_turn_pipeline, case_id, message, target_language, _notify_er_board)
    return message


@app.post("/api/cases/{case_id}/messages/text", response_model=CaseMessage)
async def post_text_message(
    case_id: str, body: TextMessageRequest, request: Request, background: BackgroundTasks
) -> CaseMessage:
    """Typed message, or a tapped AI suggestion (suggestion_id marks it "used")."""
    case = convo.require_case(case_id)
    portal = _portal_role(request)
    role = convo.resolve_sender_role(portal, body.sender_role)
    text = (body.text or "").strip()
    translated: Optional[str] = None
    if body.suggestion_id:
        suggestion = _use_suggestion(case_id, body.suggestion_id, portal)
        if not text:
            if role == "er_clinician":
                text, translated = suggestion.suggestion_text, suggestion.translated_suggestion
            else:  # the attender says it in their own language; English kept as the translation
                text = suggestion.translated_suggestion or suggestion.suggestion_text
                translated = suggestion.suggestion_text if suggestion.translated_suggestion else None
    if not text:
        raise HTTPException(status_code=422, detail="Message text is empty")

    message = await convo.create_message(
        case, role, "text", text, target_language=body.target_language, translated_override=translated,
    )
    log_audit(case_id=case_id, event_type=f"conversation.text.{role}", created_at=message.created_at,
              transcript=text, provider=f"suggestion:{body.suggestion_id}" if body.suggestion_id else "typed")
    background.add_task(convo.run_turn_pipeline, case_id, message, body.target_language, _notify_er_board)
    return message


@app.post("/api/cases/{case_id}/suggestions/{suggestion_id}/dismiss")
async def dismiss_suggestion(case_id: str, suggestion_id: str, request: Request,
                             background: BackgroundTasks) -> dict[str, Any]:
    convo.require_case(case_id)
    portal = _portal_role(request)
    target = convo.PORTAL_SUGGESTION_TARGET.get(portal)
    if not target:
        raise HTTPException(status_code=403, detail="Only the EMT / attender or ER portal can dismiss suggestions")
    suggestion = get_suggestion(case_id, suggestion_id)
    if not suggestion:
        raise HTTPException(status_code=404, detail="Suggestion not found")
    if suggestion.target_role != target:
        raise HTTPException(status_code=403, detail="This suggestion belongs to the other side")
    updated = set_suggestion_status(case_id, suggestion_id, "dismissed")
    remaining = list_suggestions(case_id, target_role=target, status="active")
    await convo.conversation_hub.broadcast_suggestions(case_id, target, remaining)
    background.add_task(convo.refresh_suggestions, case_id)  # refill the dock without the dismissed one
    return {"suggestion": updated.model_dump() if updated else None, "label": AI_SUGGESTION_LABEL}


@app.get("/api/cases/{case_id}/messages/{message_id}/audio")
def get_message_audio(case_id: str, message_id: str) -> FileResponse:
    row = get_message_row(case_id, message_id)
    if not row or not row.audio_path:
        raise HTTPException(status_code=404, detail="Audio not found")
    path = convo.resolve_audio_path(row.audio_path)
    if not path:
        raise HTTPException(status_code=404, detail="Audio file is missing")
    return FileResponse(
        path,
        media_type=row.audio_mime_type or "audio/webm",
        headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"},
    )


@app.get("/api/admin/conversations")
def admin_conversations() -> list[dict[str, Any]]:
    """Read-only audit list: every case with conversation activity and suggestion adoption."""
    return conversation_stats()


@app.get("/api/admin/cases/{case_id}/conversation")
def admin_case_conversation(case_id: str) -> dict[str, Any]:
    case = convo.require_case(case_id)
    return {
        "case": {
            "id": case.id,
            "status": case.status,
            "created_at": case.created_at,
            "complaint": case.atmist.mechanism_or_complaint,
            "age": case.atmist.age,
            "sex": case.atmist.sex,
        },
        "acuity": convo.acuity_snapshot(case).model_dump(),
        "acuity_timeline": [
            {"timestamp": t.timestamp, "source": t.source, "news2_total": t.news2_total,
             "esi_level": t.esi_level, "changed_fields": t.changed_fields}
            for t in case.timeline
        ],
        "messages": [m.model_dump() for m in list_messages(case_id)],
        "suggestions": [s.model_dump() for s in list_suggestions(case_id)],
        "ai_label": AI_SUGGESTION_LABEL,
    }


@app.websocket("/ws/cases/{case_id}")
async def ws_case_conversation(websocket: WebSocket, case_id: str) -> None:
    """Live conversation channel for one case (both portals; admin read-only).
    Server events: message.created, message.updated, suggestions.updated, case.acuity_updated,
    case.updated, presence.recording. Client event: {"event": "presence.recording",
    "data": {"is_recording": bool, "role"?: "attender" | "emt"}}."""
    token = next((p for p in websocket.scope.get("subprotocols", []) if p != "bearer"), "")
    try:
        role = await _authenticate_token(token)
    except HTTPException as exc:
        await websocket.close(code=4401 if exc.status_code == 401 else 4403)
        return
    if role not in ("emt", "er", "admin") or not get_case(case_id):
        await websocket.close(code=4403 if role not in ("emt", "er", "admin") else 4404)
        return
    hub_ = convo.conversation_hub
    await hub_.connect(case_id, websocket, role)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(msg, dict) or msg.get("event") != "presence.recording" or role == "admin":
                continue
            data = msg.get("data") if isinstance(msg.get("data"), dict) else {}
            requested = data.get("role")
            speaker = requested if requested in convo.PORTAL_SENDER_ROLES[role] else convo.DEFAULT_SENDER_ROLE[role]
            is_recording = bool(data.get("is_recording"))
            if is_recording:
                hub_.recording[websocket] = speaker
            else:
                hub_.recording.pop(websocket, None)
            await hub_.broadcast(
                case_id, "presence.recording",
                {"case_id": case_id, "role": speaker, "is_recording": is_recording},
                exclude=websocket,
            )
    except WebSocketDisconnect:
        pass
    finally:
        was_recording = hub_.disconnect(case_id, websocket)
        if was_recording:
            await hub_.broadcast(case_id, "presence.recording",
                                 {"case_id": case_id, "role": was_recording, "is_recording": False})


@app.websocket("/ws/er")
async def ws_er(websocket: WebSocket) -> None:
    token = next((p for p in websocket.scope.get("subprotocols", []) if p != "bearer"), "")
    try:
        role = await _authenticate_token(token)
    except HTTPException as exc:
        await websocket.close(code=4401 if exc.status_code == 401 else 4403)
        return
    if role != "er":
        await websocket.close(code=4403)
        return
    await hub.connect_er(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        hub.disconnect_er(websocket)


@app.websocket("/ws/emt/{case_id}")
async def ws_emt(websocket: WebSocket, case_id: str) -> None:
    token = next((p for p in websocket.scope.get("subprotocols", []) if p != "bearer"), "")
    try:
        role = await _authenticate_token(token)
    except HTTPException as exc:
        await websocket.close(code=4401 if exc.status_code == 401 else 4403)
        return
    if role != "emt":
        await websocket.close(code=4403)
        return
    await hub.connect_emt(case_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        hub.disconnect_emt(case_id, websocket)
