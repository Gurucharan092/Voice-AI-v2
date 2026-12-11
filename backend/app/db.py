"""SQLModel persistence layer for cases and audit logs."""

import json
from typing import Optional
from uuid import UUID
from sqlmodel import Field, Session, SQLModel, create_engine, select
from sqlalchemy import event

from app.config import get_settings
from app.schema import AISuggestion, CaseMessage, CasePayload


class CaseRow(SQLModel, table=True):
    __tablename__ = "cases"

    id: str = Field(primary_key=True)
    status: str = Field(default="incoming", index=True)
    via_sms: bool = Field(default=False)
    created_at: str = Field(index=True)
    updated_at: str
    payload_json: str


class AuditRow(SQLModel, table=True):
    __tablename__ = "audit_logs"

    id: Optional[int] = Field(default=None, primary_key=True)
    case_id: str = Field(index=True)
    event_type: str
    created_at: str
    transcript: Optional[str] = None
    raw_llm_json: Optional[str] = None
    validated_json: Optional[str] = None
    provider: Optional[str] = None


class CaseMessageRow(SQLModel, table=True):
    """Conversation turn between the attender / EMT and the ER clinician (plus system alerts)."""
    __tablename__ = "case_messages"

    id: str = Field(primary_key=True)
    case_id: str = Field(index=True)
    sender_role: str  # attender | emt | er_clinician | ai_assistant | system
    message_type: str  # voice | text | acuity_alert
    audio_path: Optional[str] = None
    audio_mime_type: Optional[str] = None
    duration_sec: Optional[float] = None
    raw_transcript: Optional[str] = None
    translated_text: Optional[str] = None
    detected_language: Optional[str] = None  # en | ta | hi | mixed
    created_at: str = Field(index=True)
    read_at: Optional[str] = None
    meta_json: Optional[str] = None


class AISuggestionRow(SQLModel, table=True):
    """Copilot suggestion for one side of the conversation. Never a diagnosis or a dose."""
    __tablename__ = "ai_suggestions"

    id: str = Field(primary_key=True)
    case_id: str = Field(index=True)
    target_role: str  # er_clinician | attender
    suggestion_text: str
    translated_suggestion: Optional[str] = None
    category: str  # missing_atmist | red_flag | clarification | reassurance
    rationale: str = ""
    priority: str = "normal"  # high | normal
    status: str = Field(default="active", index=True)  # active | used | dismissed | superseded
    created_at: str = Field(index=True)
    provider: Optional[str] = None


class UserProfile(SQLModel, table=True):
    __tablename__ = "user_profiles"

    user_id: UUID = Field(primary_key=True)
    email: str
    portal_role: str
    status: str


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        url = settings.database_url
        # Render and Heroku hand out postgres://; SQLAlchemy only accepts postgresql://
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://"):]
        # SQLAlchemy 2.1 made psycopg (v3) the default driver for postgresql://, but requirements.txt
        # installs psycopg2-binary, so name the installed driver explicitly.
        if url.startswith("postgresql://"):
            url = "postgresql+psycopg2://" + url[len("postgresql://"):]
        connect_args = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        _engine = create_engine(
            url,
            connect_args=connect_args,
            pool_pre_ping=not url.startswith("sqlite"),  # survive Supabase closing idle connections
        )
        if settings.database_url.startswith("sqlite"):
            @event.listens_for(_engine, "connect")
            def _set_sqlite_pragma(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.close()
    return _engine


def init_db() -> None:
    engine = get_engine()
    SQLModel.metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.exec_driver_sql("ALTER TABLE cases ENABLE ROW LEVEL SECURITY")
            connection.exec_driver_sql("ALTER TABLE audit_logs ENABLE ROW LEVEL SECURITY")
            connection.exec_driver_sql("ALTER TABLE user_profiles ENABLE ROW LEVEL SECURITY")
            connection.exec_driver_sql("ALTER TABLE case_messages ENABLE ROW LEVEL SECURITY")
            connection.exec_driver_sql("ALTER TABLE ai_suggestions ENABLE ROW LEVEL SECURITY")


def save_case(case: CasePayload) -> None:
    engine = get_engine()
    payload_str = case.model_dump_json()
    with Session(engine) as session:
        existing = session.get(CaseRow, case.id)
        if existing:
            existing.status = case.status
            existing.via_sms = case.via_sms
            existing.updated_at = case.updated_at
            existing.payload_json = payload_str
            session.add(existing)
        else:
            session.add(
                CaseRow(
                    id=case.id,
                    status=case.status,
                    via_sms=case.via_sms,
                    created_at=case.created_at,
                    updated_at=case.updated_at,
                    payload_json=payload_str,
                )
            )
        session.commit()


def get_case(case_id: str) -> Optional[CasePayload]:
    engine = get_engine()
    with Session(engine) as session:
        row = session.get(CaseRow, case_id)
        if not row:
            return None
        return CasePayload.model_validate_json(row.payload_json)


def list_cases(include_closed: bool = False) -> list[CasePayload]:
    """Cases for the ER board, newest first. Closed cases are hidden unless include_closed."""
    engine = get_engine()
    with Session(engine) as session:
        query = select(CaseRow).order_by(CaseRow.created_at.desc())
        if not include_closed:
            query = query.where(CaseRow.status != "closed")
        rows = session.exec(query).all()
        return [CasePayload.model_validate_json(r.payload_json) for r in rows]


def log_audit(
    case_id: str,
    event_type: str,
    created_at: str,
    transcript: Optional[str] = None,
    raw_llm_output: Optional[str] = None,
    validated_obj: Optional[dict] = None,
    provider: Optional[str] = None,
) -> None:
    engine = get_engine()
    with Session(engine) as session:
        session.add(
            AuditRow(
                case_id=case_id,
                event_type=event_type,
                created_at=created_at,
                transcript=transcript,
                raw_llm_json=raw_llm_output,
                validated_json=json.dumps(validated_obj) if validated_obj is not None else None,
                provider=provider,
            )
        )
        session.commit()


# ---------------------------------------------------------------------------------------------
# Conversation messages and AI suggestions
# ---------------------------------------------------------------------------------------------

def message_to_schema(row: CaseMessageRow) -> CaseMessage:
    return CaseMessage(
        id=row.id,
        case_id=row.case_id,
        sender_role=row.sender_role,  # type: ignore[arg-type]
        message_type=row.message_type,  # type: ignore[arg-type]
        audio_url=f"/api/cases/{row.case_id}/messages/{row.id}/audio" if row.audio_path else None,
        audio_mime_type=row.audio_mime_type,
        duration_sec=row.duration_sec,
        raw_transcript=row.raw_transcript,
        translated_text=row.translated_text,
        detected_language=row.detected_language,  # type: ignore[arg-type]
        created_at=row.created_at,
        read_at=row.read_at,
        meta=json.loads(row.meta_json) if row.meta_json else {},
    )


def suggestion_to_schema(row: AISuggestionRow) -> AISuggestion:
    return AISuggestion(
        id=row.id,
        case_id=row.case_id,
        target_role=row.target_role,  # type: ignore[arg-type]
        suggestion_text=row.suggestion_text,
        translated_suggestion=row.translated_suggestion,
        category=row.category,  # type: ignore[arg-type]
        rationale=row.rationale,
        priority=row.priority,  # type: ignore[arg-type]
        status=row.status,  # type: ignore[arg-type]
        created_at=row.created_at,
        provider=row.provider,
    )


def add_message(row: CaseMessageRow) -> CaseMessage:
    with Session(get_engine()) as session:
        session.add(row)
        session.commit()
        session.refresh(row)
        return message_to_schema(row)


def get_message_row(case_id: str, message_id: str) -> Optional[CaseMessageRow]:
    with Session(get_engine()) as session:
        row = session.get(CaseMessageRow, message_id)
        if not row or row.case_id != case_id:
            return None
        session.expunge(row)
        return row


def update_message_translation(message_id: str, translated_text: Optional[str],
                               detected_language: Optional[str] = None) -> Optional[CaseMessage]:
    with Session(get_engine()) as session:
        row = session.get(CaseMessageRow, message_id)
        if not row:
            return None
        row.translated_text = translated_text
        if detected_language:
            row.detected_language = detected_language
        session.add(row)
        session.commit()
        session.refresh(row)
        return message_to_schema(row)


def list_messages(case_id: str) -> list[CaseMessage]:
    with Session(get_engine()) as session:
        rows = session.exec(
            select(CaseMessageRow)
            .where(CaseMessageRow.case_id == case_id)
            .order_by(CaseMessageRow.created_at, CaseMessageRow.id)
        ).all()
        return [message_to_schema(r) for r in rows]


def mark_messages_read(case_id: str, reader_sender_roles: set[str], read_at: str) -> int:
    """Mark as read every unread message in the case NOT sent by the reader's side."""
    with Session(get_engine()) as session:
        rows = session.exec(
            select(CaseMessageRow).where(
                CaseMessageRow.case_id == case_id,
                CaseMessageRow.read_at.is_(None),  # type: ignore[union-attr]
            )
        ).all()
        count = 0
        for row in rows:
            if row.sender_role in reader_sender_roles:
                continue
            row.read_at = read_at
            session.add(row)
            count += 1
        session.commit()
        return count


def list_suggestions(case_id: str, target_role: Optional[str] = None,
                     status: Optional[str] = None) -> list[AISuggestion]:
    with Session(get_engine()) as session:
        query = select(AISuggestionRow).where(AISuggestionRow.case_id == case_id)
        if target_role:
            query = query.where(AISuggestionRow.target_role == target_role)
        if status:
            query = query.where(AISuggestionRow.status == status)
        rows = session.exec(query.order_by(AISuggestionRow.created_at, AISuggestionRow.id)).all()
        # High priority first; otherwise the copilot's ranking (stored order)
        rows = sorted(rows, key=lambda r: 0 if r.priority == "high" else 1)
        return [suggestion_to_schema(r) for r in rows]


def get_suggestion(case_id: str, suggestion_id: str) -> Optional[AISuggestion]:
    with Session(get_engine()) as session:
        row = session.get(AISuggestionRow, suggestion_id)
        if not row or row.case_id != case_id:
            return None
        return suggestion_to_schema(row)


def set_suggestion_status(case_id: str, suggestion_id: str, status: str) -> Optional[AISuggestion]:
    with Session(get_engine()) as session:
        row = session.get(AISuggestionRow, suggestion_id)
        if not row or row.case_id != case_id:
            return None
        row.status = status
        session.add(row)
        session.commit()
        session.refresh(row)
        return suggestion_to_schema(row)


def replace_active_suggestions(case_id: str, target_role: str,
                               new_rows: list[AISuggestionRow]) -> list[AISuggestion]:
    """Make new_rows the active batch for target_role. A suggestion whose text is unchanged keeps
    its id (no flicker on screen); the rest of the old batch is marked superseded, not deleted."""
    with Session(get_engine()) as session:
        current = session.exec(
            select(AISuggestionRow).where(
                AISuggestionRow.case_id == case_id,
                AISuggestionRow.target_role == target_role,
                AISuggestionRow.status == "active",
            )
        ).all()
        by_text = {r.suggestion_text.strip().lower(): r for r in current}
        kept_ids: set[str] = set()
        result_rows: list[AISuggestionRow] = []
        for new in new_rows:
            existing = by_text.get(new.suggestion_text.strip().lower())
            if existing and existing.id not in kept_ids:
                kept_ids.add(existing.id)
                existing.priority = new.priority
                existing.rationale = new.rationale
                existing.translated_suggestion = new.translated_suggestion or existing.translated_suggestion
                session.add(existing)
                result_rows.append(existing)
            else:
                session.add(new)
                result_rows.append(new)
        for row in current:
            if row.id not in kept_ids:
                row.status = "superseded"
                session.add(row)
        session.commit()
        for row in result_rows:
            session.refresh(row)
        return [suggestion_to_schema(r) for r in sorted(result_rows, key=lambda r: 0 if r.priority == "high" else 1)]


def conversation_stats() -> list[dict]:
    """Per-case conversation summary for the admin audit view (closed cases included)."""
    with Session(get_engine()) as session:
        cases = session.exec(select(CaseRow).order_by(CaseRow.created_at.desc())).all()
        messages = session.exec(select(CaseMessageRow)).all()
        suggestions = session.exec(select(AISuggestionRow)).all()
    msg_by_case: dict[str, list[CaseMessageRow]] = {}
    for m in messages:
        msg_by_case.setdefault(m.case_id, []).append(m)
    sug_by_case: dict[str, list[AISuggestionRow]] = {}
    for sg in suggestions:
        sug_by_case.setdefault(sg.case_id, []).append(sg)

    out: list[dict] = []
    for c in cases:
        msgs = msg_by_case.get(c.id, [])
        sugs = sug_by_case.get(c.id, [])
        if not msgs and not sugs:
            continue
        payload = CasePayload.model_validate_json(c.payload_json)
        status_counts = {k: 0 for k in ("active", "used", "dismissed", "superseded")}
        for sg in sugs:
            status_counts[sg.status] = status_counts.get(sg.status, 0) + 1
        acted = status_counts["used"] + status_counts["dismissed"] + status_counts["superseded"]
        out.append({
            "case_id": c.id,
            "status": c.status,
            "created_at": c.created_at,
            "complaint": payload.atmist.mechanism_or_complaint,
            "news2_total": payload.scoring.news2.total_score,
            "esi_level": payload.scoring.esi.level,
            "message_count": len([m for m in msgs if m.sender_role != "system"]),
            "voice_count": len([m for m in msgs if m.message_type == "voice"]),
            "acuity_alerts": len([m for m in msgs if m.message_type == "acuity_alert"]),
            "last_message_at": max((m.created_at for m in msgs), default=None),
            "suggestions": status_counts,
            "suggestions_total": len(sugs),
            "adoption_rate": round(status_counts["used"] / acted, 3) if acted else None,
        })
    return out
