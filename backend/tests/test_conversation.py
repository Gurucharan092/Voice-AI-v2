"""Two-way conversation, incremental ATMIST merge + deterministic re-scoring, the role-aware copilot
(zero-key rule-based mode) and the CORS safety rules."""

import pytest
from fastapi.testclient import TestClient

from app import copilot
from app.config import Settings, get_settings
from app.main import app, cors_options
from app.pipeline import acuity_worsened, merge_atmist_update
from app.schema import ATMIST, AI_SUGGESTION_LABEL, Vitals
from app.scoring.esi import compute_esi
from app.scoring.news2 import compute_news2

EMT_AUTH = {"Authorization": "Bearer emt-test-token"}
ER_AUTH = {"Authorization": "Bearer er-test-token"}
ADMIN_AUTH = {"Authorization": "Bearer admin-test-token"}


@pytest.fixture(autouse=True)
def zero_key_mode(monkeypatch, tmp_path):
    """No API keys, rule-based fallback on, voice clips in a temp folder: the docker demo setup."""
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OLLAMA_BASE_URL"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("MOCK_AI_FALLBACK", "true")
    monkeypatch.setenv("MEDIA_DIR", str(tmp_path / "audio"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _new_case(client: TestClient, transcript: str) -> dict:
    resp = client.post("/api/handover/text", json={"transcript": transcript}, headers=EMT_AUTH)
    assert resp.status_code == 200, resp.text
    return resp.json()["case"]


# ---------------------------------------------------------------------------------------------
# 1. Two-way voice / text messages
# ---------------------------------------------------------------------------------------------

def test_attender_and_er_exchange_voice_and_text_messages(tmp_path):
    with TestClient(app) as client:
        case = _new_case(client, "60 year old female, chest pain, BP 130/80, pulse 90, SpO2 97")
        cid = case["id"]

        voice = client.post(
            f"/api/cases/{cid}/messages/voice",
            data={"sender_role": "attender", "transcript": "nenju vali romba irukku", "duration_sec": "3.4"},
            files={"audio": ("clip.webm", b"\x1aE\xdf\xa3 fake opus", "audio/webm;codecs=opus")},
            headers=EMT_AUTH,
        )
        assert voice.status_code == 200, voice.text
        vmsg = voice.json()
        assert vmsg["sender_role"] == "attender"
        assert vmsg["message_type"] == "voice"
        assert vmsg["raw_transcript"] == "nenju vali romba irukku"
        assert vmsg["detected_language"] == "mixed"
        assert vmsg["translated_text"] and "chest pain" in vmsg["translated_text"]
        assert vmsg["duration_sec"] == 3.4
        assert vmsg["audio_url"] == f"/api/cases/{cid}/messages/{vmsg['id']}/audio"
        assert "audio_path" not in vmsg  # the server path never leaves the backend

        # Stored under MEDIA_DIR/<case_id>/<message_id>.webm and streamed back to the ER
        stored = tmp_path / "audio" / cid / f"{vmsg['id']}.webm"
        assert stored.read_bytes() == b"\x1aE\xdf\xa3 fake opus"
        audio = client.get(vmsg["audio_url"], headers=ER_AUTH)
        assert audio.status_code == 200
        assert audio.headers["content-type"].startswith("audio/webm")
        assert audio.content == b"\x1aE\xdf\xa3 fake opus"

        reply = client.post(
            f"/api/cases/{cid}/messages/text",
            json={"text": "Does the pain spread to the arm?", "sender_role": "er_clinician"},
            headers=ER_AUTH,
        )
        assert reply.status_code == 200, reply.text
        assert reply.json()["sender_role"] == "er_clinician"
        assert reply.json()["message_type"] == "text"

        # Transcript-only voice turn (browser SpeechRecognition, zero-key demo)
        demo = client.post(
            f"/api/cases/{cid}/messages/voice",
            data={"transcript": "yes it goes to the left arm"},
            headers=EMT_AUTH,
        )
        assert demo.status_code == 200
        assert demo.json()["audio_url"] is None
        assert demo.json()["sender_role"] == "attender"  # EMT portal default speaker

        for auth in (ER_AUTH, EMT_AUTH):
            convo = client.get(f"/api/cases/{cid}/messages", headers=auth)
            assert convo.status_code == 200
            body = convo.json()
            human = [m for m in body["messages"] if m["sender_role"] != "system"]
            assert [m["sender_role"] for m in human] == ["attender", "er_clinician", "attender"]
            assert body["ai_label"] == AI_SUGGESTION_LABEL
            assert body["attender_language"] == "ta"

        # The ER fetch marked the attender's messages read; ER's own message is read by the EMT fetch
        msgs = client.get(f"/api/cases/{cid}/messages", headers=ER_AUTH).json()["messages"]
        assert all(m["read_at"] for m in msgs if m["sender_role"] in ("attender", "er_clinician"))


def test_message_role_and_upload_validation():
    with TestClient(app) as client:
        cid = _new_case(client, "45 male, fall from ladder, BP 120/80, pulse 100")["id"]

        # Each portal speaks only as its own side
        assert client.post(f"/api/cases/{cid}/messages/text",
                           json={"text": "hi", "sender_role": "er_clinician"}, headers=EMT_AUTH).status_code == 403
        assert client.post(f"/api/cases/{cid}/messages/text",
                           json={"text": "hi", "sender_role": "attender"}, headers=ER_AUTH).status_code == 403
        assert client.post(f"/api/cases/{cid}/messages/text",
                           json={"text": "hi"}, headers=ADMIN_AUTH).status_code == 403
        assert client.post(f"/api/cases/{cid}/messages/text", json={"text": "hi"}).status_code == 401
        assert client.post("/api/cases/GH-NOPE00/messages/text",
                           json={"text": "hi"}, headers=ER_AUTH).status_code == 404

        # Not audio -> 415; nothing at all -> 422; too large -> 413
        bad = client.post(f"/api/cases/{cid}/messages/voice",
                          files={"audio": ("x.html", b"<script>", "text/html")}, headers=EMT_AUTH)
        assert bad.status_code == 415
        assert client.post(f"/api/cases/{cid}/messages/voice", data={}, headers=EMT_AUTH).status_code == 422

    import os
    os.environ["MAX_AUDIO_MB"] = "0.001"
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            cid = _new_case(client, "45 male, fall from ladder, BP 120/80, pulse 100")["id"]
            big = client.post(f"/api/cases/{cid}/messages/voice",
                              files={"audio": ("a.webm", b"0" * 5000, "audio/webm")}, headers=EMT_AUTH)
            assert big.status_code == 413
    finally:
        del os.environ["MAX_AUDIO_MB"]
        get_settings.cache_clear()


def test_websocket_broadcasts_message_suggestions_acuity_and_presence():
    with TestClient(app) as client:
        cid = _new_case(client, "58 year old male chest pain, BP 130/80, pulse 88, SpO2 97, RR 16, alert")["id"]
        with client.websocket_connect(f"/ws/cases/{cid}", subprotocols=["bearer", "er-test-token"]) as er_ws, \
             client.websocket_connect(f"/ws/cases/{cid}", subprotocols=["bearer", "emt-test-token"]) as emt_ws:
            # Presence: EMT starts recording -> ER sees "Attender is recording"
            emt_ws.send_json({"event": "presence.recording", "data": {"is_recording": True}})
            presence = er_ws.receive_json()
            assert presence == {"event": "presence.recording",
                                "data": {"case_id": cid, "role": "attender", "is_recording": True}}

            resp = client.post(
                f"/api/cases/{cid}/messages/voice",
                data={"transcript": "BP 82 by 50 now, pulse 134, SpO2 88"},
                headers=EMT_AUTH,
            )
            assert resp.status_code == 200
            events = []
            while True:
                msg = er_ws.receive_json()
                events.append(msg["event"])
                if msg["event"] == "suggestions.updated":
                    assert msg["data"]["target_role"] == "er_clinician"
                    assert msg["data"]["ai_label"] == AI_SUGGESTION_LABEL
                    break
            assert events[:3] == ["message.created", "case.acuity_updated", "message.created"]

            # EMT side receives attender suggestions only
            emt_events = []
            while True:
                msg = emt_ws.receive_json()
                emt_events.append(msg["event"])
                if msg["event"] == "suggestions.updated":
                    assert msg["data"]["target_role"] == "attender"
                    break
            assert "case.acuity_updated" in emt_events


# ---------------------------------------------------------------------------------------------
# 2. Incremental ATMIST merge, deterministic re-scoring, escalation alert
# ---------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_merge_atmist_update_keeps_earlier_fields():
    existing = ATMIST(
        age=62, sex="F", mechanism_or_complaint="shortness of breath", time_of_onset_min=20,
        vitals=Vitals(sbp=118, dbp=76, hr=104, rr=24, spo2=93, avpu="A"),
        treatments=["oxygen"], allergies=["penicillin"], eta_min=12,
    )
    result = await merge_atmist_update(existing, "pulse 128 now, SpO2 89, nebulizer given")
    merged = result.atmist
    # Newly stated values merged
    assert merged.vitals.hr == 128
    assert merged.vitals.spo2 == 89
    assert "nebulizer" in " ".join(merged.treatments).lower()
    # Nothing earlier wiped by nulls
    assert (merged.age, merged.sex, merged.mechanism_or_complaint) == (62, "F", "shortness of breath")
    assert (merged.vitals.sbp, merged.vitals.dbp, merged.vitals.rr, merged.vitals.avpu) == (118, 76, 24, "A")
    assert merged.allergies == ["penicillin"]
    assert merged.eta_min == 12 and merged.time_of_onset_min == 20
    assert "oxygen" in merged.treatments
    assert set(result.changed) >= {"vitals.hr", "vitals.spo2"}
    # Original object untouched
    assert existing.vitals.hr == 104

    # A turn with no clinical content changes nothing
    unchanged = await merge_atmist_update(merged, "okay doctor, we are coming")
    assert unchanged.changed == {}
    assert unchanged.atmist.model_dump() == merged.model_dump()


@pytest.mark.asyncio
async def test_merge_survives_extraction_failure(monkeypatch):
    monkeypatch.setenv("MOCK_AI_FALLBACK", "false")  # no keys, no fallback: extractor raises
    get_settings.cache_clear()
    existing = ATMIST(age=40, vitals=Vitals(hr=90))
    result = await merge_atmist_update(existing, "pulse 150")
    assert result.changed == {}
    assert result.atmist.vitals.hr == 90


def test_acuity_worsened_rule():
    assert acuity_worsened(prev_news2=2, prev_esi=3, new_news2=4, new_esi=3)      # NEWS2 +2
    assert acuity_worsened(prev_news2=2, prev_esi=3, new_news2=2, new_esi=2)      # ESI escalates
    assert not acuity_worsened(prev_news2=2, prev_esi=3, new_news2=3, new_esi=3)  # +1 only
    assert not acuity_worsened(prev_news2=5, prev_esi=2, new_news2=1, new_esi=3)  # improved


def test_voice_turn_rescores_deterministically_and_raises_alert():
    with TestClient(app) as client:
        case = _new_case(client, "70 year old male, breathless, BP 128/80, pulse 92, SpO2 96, RR 18, alert, temp 37")
        cid = case["id"]
        before_news2 = case["scoring"]["news2"]["total_score"]
        before_esi = case["scoring"]["esi"]["level"]

        resp = client.post(f"/api/cases/{cid}/messages/voice",
                           data={"transcript": "BP 84 by 50, pulse 136, SpO2 87, RR 30"}, headers=EMT_AUTH)
        assert resp.status_code == 200

        updated = client.get(f"/api/cases/{cid}", headers=ER_AUTH).json()
        # Earlier fields kept
        assert updated["atmist"]["age"] == 70
        assert updated["atmist"]["vitals"]["temp_c"] == 37
        assert updated["atmist"]["vitals"]["avpu"] == "A"
        # New vitals merged
        v = updated["atmist"]["vitals"]
        assert (v["sbp"], v["hr"], v["spo2"], v["rr"]) == (84, 136, 87, 30)
        # Scores equal a direct call of the deterministic scorers on the merged record
        merged = ATMIST.model_validate(updated["atmist"])
        expected_news2 = compute_news2(merged.vitals)
        expected_esi = compute_esi(merged, expected_news2)
        assert updated["scoring"]["news2"]["total_score"] == expected_news2.total_score
        assert updated["scoring"]["esi"]["level"] == expected_esi.level
        assert expected_news2.total_score - before_news2 >= 2
        assert updated["timeline"][-1]["source"] == "conversation"

        messages = client.get(f"/api/cases/{cid}/messages", headers=ER_AUTH).json()["messages"]
        alerts = [m for m in messages if m["message_type"] == "acuity_alert"]
        assert len(alerts) == 1
        assert alerts[0]["sender_role"] == "system"
        assert alerts[0]["meta"]["news2_from"] == before_news2
        assert alerts[0]["meta"]["news2_to"] == expected_news2.total_score
        assert alerts[0]["meta"]["esi_from"] == before_esi

        # ER messages never change the ATMIST record or the scores
        snapshot = client.get(f"/api/cases/{cid}", headers=ER_AUTH).json()
        client.post(f"/api/cases/{cid}/messages/text",
                    json={"text": "Is the BP 60 by 40 now? pulse 40?"}, headers=ER_AUTH)
        after_er = client.get(f"/api/cases/{cid}", headers=ER_AUTH).json()
        assert after_er["atmist"] == snapshot["atmist"]
        assert after_er["scoring"] == snapshot["scoring"]

        # A turn that does not worsen acuity raises no new alert
        client.post(f"/api/cases/{cid}/messages/voice", data={"transcript": "he is still talking to us"},
                    headers=EMT_AUTH)
        messages = client.get(f"/api/cases/{cid}/messages", headers=ER_AUTH).json()["messages"]
        assert len([m for m in messages if m["message_type"] == "acuity_alert"]) == 1


# ---------------------------------------------------------------------------------------------
# 3. Role-specific copilot, rule-based (no API keys)
# ---------------------------------------------------------------------------------------------

def test_copilot_rule_based_suggestions_per_role_and_language():
    with TestClient(app) as client:
        cid = _new_case(client, "55 year old male, chest pain, BP 130/80, pulse 96")["id"]
        client.post(f"/api/cases/{cid}/messages/voice",
                    data={"transcript": "நெஞ்சு வலி அதிகமா இருக்கு"}, headers=EMT_AUTH)

        er = client.get(f"/api/cases/{cid}/messages", headers=ER_AUTH).json()
        att = client.get(f"/api/cases/{cid}/messages", headers=EMT_AUTH).json()
        er_sugg, att_sugg = er["suggestions"], att["suggestions"]

        assert 2 <= len(er_sugg) <= 3 and 2 <= len(att_sugg) <= 3
        assert all(s["target_role"] == "er_clinician" for s in er_sugg)
        assert all(s["target_role"] == "attender" for s in att_sugg)
        assert all(s["label"] == AI_SUGGESTION_LABEL for s in er_sugg + att_sugg)
        assert all(s["provider"] == "rule-based" for s in er_sugg + att_sugg)
        # Chest pain with no onset time -> the onset / radiation question, high priority, first
        assert er_sugg[0]["suggestion_text"].startswith("When did the chest pain start")
        assert er_sugg[0]["priority"] == "high"
        assert er_sugg[0]["category"] == "missing_atmist"
        # Attender language detected as Tamil: prompts come translated into Tamil script
        assert att["attender_language"] == "ta"
        assert all(s["translated_suggestion"] and copilot._TAMIL_SCRIPT.search(s["translated_suggestion"])
                   for s in att_sugg)
        assert any(s["category"] == "reassurance" for s in att_sugg)
        # Safety: no diagnosis, no dosing
        assert all(copilot.is_safe_suggestion(s["suggestion_text"]) for s in er_sugg + att_sugg)

        # Sending an ER suggestion: marked used, delivered with the Tamil translation
        first = er_sugg[0]
        sent = client.post(f"/api/cases/{cid}/messages/text", json={"suggestion_id": first["id"]}, headers=ER_AUTH)
        assert sent.status_code == 200
        assert sent.json()["raw_transcript"] == first["suggestion_text"]
        assert sent.json()["translated_text"] == first["translated_suggestion"]

        # Dismissing: gone, not offered again, dock refilled
        second = client.get(f"/api/cases/{cid}/messages", headers=ER_AUTH).json()["suggestions"][0]
        assert client.post(f"/api/cases/{cid}/suggestions/{second['id']}/dismiss", headers=EMT_AUTH).status_code == 403
        assert client.post(f"/api/cases/{cid}/suggestions/{second['id']}/dismiss", headers=ER_AUTH).status_code == 200
        refreshed = client.get(f"/api/cases/{cid}/messages", headers=ER_AUTH).json()["suggestions"]
        texts = [s["suggestion_text"] for s in refreshed]
        assert first["suggestion_text"] not in texts
        assert second["suggestion_text"] not in texts
        assert len(refreshed) >= 2

        # Admin audit: adoption counts
        audit = client.get("/api/admin/conversations", headers=ADMIN_AUTH).json()
        row = next(r for r in audit if r["case_id"] == cid)
        assert row["suggestions"]["used"] == 1 and row["suggestions"]["dismissed"] == 1
        assert row["adoption_rate"] is not None
        assert client.get("/api/admin/conversations", headers=ER_AUTH).status_code == 403
        detail = client.get(f"/api/admin/cases/{cid}/conversation", headers=ADMIN_AUTH).json()
        assert len(detail["messages"]) >= 2 and detail["ai_label"] == AI_SUGGESTION_LABEL


def test_copilot_red_flags_and_pending_question():
    case_atmist = ATMIST(age=30, sex="M", mechanism_or_complaint="road traffic accident",
                         vitals=Vitals(sbp=82, dbp=50, hr=132, spo2=95, avpu="A"), time_of_onset_min=10)
    from app.schema import CasePayload, CaseMessage, ScoringSummary
    news2 = compute_news2(case_atmist.vitals)
    case = CasePayload(id="GH-TEST01", atmist=case_atmist,
                       scoring=ScoringSummary(news2=news2, esi=compute_esi(case_atmist, news2)))
    result = copilot.rule_based_suggestions(case, [], "hi")
    er_keys = [d.key for d in result.er_clinician]
    assert er_keys[:2] == ["q_bp_repeat", "q_hr"]
    assert all(d.priority == "high" for d in result.er_clinician[:2])
    assert result.er_clinician[0].translated and copilot._DEVANAGARI.search(result.er_clinician[0].translated)

    # After the ER asks about BP, the BP question is not suggested again until the attender answers,
    # and the attender is prompted to answer
    asked = CaseMessage(id="m1", case_id=case.id, sender_role="er_clinician", message_type="text",
                        raw_transcript="Please repeat the blood pressure", created_at="2026-01-01T00:00:00+00:00")
    result2 = copilot.rule_based_suggestions(case, [asked], "hi")
    assert "q_bp_repeat" not in [d.key for d in result2.er_clinician]
    assert result2.attender[0].key == "a_answer_er"


def test_copilot_safety_filter_blocks_diagnosis_and_dosing():
    unsafe = [
        "Give aspirin 300 mg now",
        "Administer adrenaline",
        "This is likely a STEMI",
        "Patient has a stroke, activate thrombolysis",
        "Start him on insulin",
        "Dose: 2 puffs salbutamol",
        "Diagnosis: sepsis",
        "Triage as ESI 1",
    ]
    for text in unsafe:
        assert not copilot.is_safe_suggestion(text), text
    for text in ("Has any aspirin been given?", "When did the chest pain start?", "Is the patient awake?"):
        assert copilot.is_safe_suggestion(text), text


@pytest.mark.asyncio
async def test_copilot_llm_output_is_filtered_and_topped_up(monkeypatch):
    """LLM tier: unsafe items dropped, rest kept, each side topped up to >= 2 from the rules."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    get_settings.cache_clear()

    async def fake_llm(system_prompt, user_prompt, max_tokens=500):
        assert "Never state or suggest a diagnosis" in system_prompt
        return {
            "er_clinician": [
                {"text": "Give aspirin 300 mg", "category": "red_flag", "priority": "high"},
                {"text": "Is the pain worse on breathing in?", "text_local": "மூச்சு இழுக்கும்போது வலி அதிகமாகிறதா?",
                 "category": "clarification", "priority": "normal"},
            ],
            "attender": [{"text": "This is a heart attack", "category": "red_flag"}],
        }, "groq"

    monkeypatch.setattr(copilot, "_llm_json", fake_llm)
    atmist = ATMIST(age=50, mechanism_or_complaint="chest pain", vitals=Vitals(sbp=120, hr=90))
    from app.schema import CasePayload, ScoringSummary
    news2 = compute_news2(atmist.vitals)
    case = CasePayload(id="GH-TEST02", atmist=atmist,
                       scoring=ScoringSummary(news2=news2, esi=compute_esi(atmist, news2)))
    result = await copilot.generate_suggestions(case, [], "ta")
    er_texts = [d.text for d in result.er_clinician]
    assert "Give aspirin 300 mg" not in er_texts
    assert er_texts[0] == "Is the pain worse on breathing in?"
    assert result.er_clinician[0].translated.startswith("மூச்சு")
    assert len(result.er_clinician) >= 2 and len(result.attender) >= 2
    assert all(copilot.is_safe_suggestion(d.text) for d in result.er_clinician + result.attender)
    assert result.provider == "groq-copilot"


def test_copilot_uses_no_network_without_keys(monkeypatch):
    called = []

    async def boom(*a, **k):
        called.append(1)
        raise AssertionError("no LLM call expected in zero-key mode")

    monkeypatch.setattr(copilot, "_call_groq_llama", boom)
    monkeypatch.setattr(copilot, "_call_gemini_flash", boom)
    monkeypatch.setattr(copilot, "_call_ollama", boom)
    assert not copilot.llm_available()
    with TestClient(app) as client:
        cid = _new_case(client, "40 female, seizure, BP 120/80")["id"]
        client.post(f"/api/cases/{cid}/messages/voice", data={"transcript": "fits vandhuchu"}, headers=EMT_AUTH)
        assert len(client.get(f"/api/cases/{cid}/messages", headers=ER_AUTH).json()["suggestions"]) >= 2
    assert called == []


# ---------------------------------------------------------------------------------------------
# 4. CORS safety
# ---------------------------------------------------------------------------------------------

def test_cors_defaults_to_explicit_local_origins():
    opts = cors_options(Settings(cors_origins=""))
    assert "*" not in opts["allow_origins"]
    for origin in ("http://localhost:3000", "http://localhost:5173", "http://localhost:5174"):
        assert origin in opts["allow_origins"]
    assert opts["allow_credentials"] is True


def test_cors_wildcard_disables_credentials():
    opts = cors_options(Settings(cors_origins="*"))
    assert opts["allow_origins"] == ["*"]
    assert opts["allow_credentials"] is False
    mixed = cors_options(Settings(cors_origins="http://localhost:3000, *"))
    assert mixed["allow_credentials"] is False


def test_cors_explicit_origins_and_live_app():
    opts = cors_options(Settings(cors_origins="https://er.example.org,https://emt.example.org"))
    assert opts["allow_origins"] == ["https://er.example.org", "https://emt.example.org"]
    assert opts["allow_credentials"] is True

    with TestClient(app) as client:
        resp = client.options(
            "/api/cases",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
        )
        assert resp.headers.get("access-control-allow-origin") not in ("*", "https://evil.example")
        ok = client.options(
            "/api/cases",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
        )
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
