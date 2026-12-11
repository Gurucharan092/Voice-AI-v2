"""Role-aware AI clinical copilot for the attender / EMT <-> ER clinician conversation.

Safety rules (enforced in code, not only in the prompt):
- The copilot only SUGGESTS questions and prompts. It never sets acuity: NEWS2 and ESI come only from
  app.scoring (deterministic Python).
- No diagnostic conclusions and no medication names with doses / dosing instructions: every
  suggestion passes is_safe_suggestion(); anything that fails is dropped and replaced by a
  rule-based suggestion.
- Every suggestion is labelled AI_SUGGESTION_LABEL on screen.

Provider chain mirrors app.extract: Groq JSON mode -> Gemini Flash -> local Ollama -> deterministic
rule-based templates. With no API keys (zero-key demo) only the rule-based tier runs.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from typing import Literal, Optional

from app.config import get_settings
from app.db import AISuggestionRow
from app.extract import _call_gemini_flash, _call_groq_llama, _call_ollama, _strip_json_fences, normalize_transcript
from app.schema import ATMIST, AI_SUGGESTION_LABEL, CaseMessage, CasePayload

Lang = Literal["en", "ta", "hi"]
ATTENDER_SIDE = ("attender", "emt")

# ---------------------------------------------------------------------------------------------
# Language helpers
# ---------------------------------------------------------------------------------------------

_TAMIL_SCRIPT = re.compile(r"[஀-௿]")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
# Romanised Tamil / Hindi markers as speech-to-text writes code-switched speech
_ROMAN_TA = re.compile(
    r"\b(irukku|irukkanga|irukkaru|kuduthutom|kuduthom|vandhuduvom|vandhuchu|vandhuduchu|pottutom|"
    r"munnadi|aagum|illa|illai|enna|romba|nenju|moochu|vali|mayakkam|sollunga|seri|sari|aa\b)",
    re.IGNORECASE,
)
_ROMAN_HI = re.compile(
    r"\b(hai|hain|nahi|nahin|mein|pehle|dard|saans|takleef|taklif|behosh|bahut|abhi|kya|ho\s+raha|"
    r"ho\s+rahi|diya|dawai|chakkar|ji)\b",
    re.IGNORECASE,
)


def detect_language(text: Optional[str], hint: Optional[str] = None) -> Literal["en", "ta", "hi", "mixed"]:
    """Cheap offline detection: native script first, then romanised code-switch markers."""
    t = (text or "").strip()
    has_ta = bool(_TAMIL_SCRIPT.search(t))
    has_hi = bool(_DEVANAGARI.search(t))
    has_latin = bool(_LATIN_WORD.search(t))
    if has_ta or has_hi:
        if has_latin:
            return "mixed"
        return "ta" if has_ta else "hi"
    if _ROMAN_TA.search(t) or _ROMAN_HI.search(t):
        return "mixed"
    h = (hint or "").lower()
    if h.startswith("ta") and t == "":
        return "ta"
    if h.startswith("hi") and t == "":
        return "hi"
    return "en"


def language_family(text: Optional[str], hint: Optional[str] = None) -> Lang:
    """Which of en / ta / hi a (possibly code-switched) message leans to."""
    t = text or ""
    ta = len(_TAMIL_SCRIPT.findall(t)) + 3 * len(_ROMAN_TA.findall(t))
    hi = len(_DEVANAGARI.findall(t)) + 3 * len(_ROMAN_HI.findall(t))
    if ta > hi and ta > 0:
        return "ta"
    if hi > ta and hi > 0:
        return "hi"
    h = (hint or "").lower()
    if h.startswith("ta"):
        return "ta"
    if h.startswith("hi"):
        return "hi"
    return "en"


def attender_language(case: Optional[CasePayload], messages: list[CaseMessage],
                      preferred: Optional[str] = None) -> Lang:
    """Language the attender should be prompted in: their latest non-English turn wins."""
    if preferred in ("en", "ta", "hi"):
        return preferred  # type: ignore[return-value]
    # Code-switching speakers often answer a single turn in English: keep their language if any of
    # their last few turns used it.
    recent = [m for m in messages if m.sender_role in ATTENDER_SIDE and m.raw_transcript][-4:]
    for m in reversed(recent):
        fam = language_family(m.raw_transcript, m.detected_language)
        if fam != "en":
            return fam
    if recent:
        return "en"
    if case and case.atmist.language_detected:
        return language_family("", case.atmist.language_detected)
    return "en"


def offline_clinical_normalization(text: str) -> Optional[str]:
    """English clinical normalisation of a code-switched turn without any AI ("நெஞ்சு வலி" ->
    "chest pain"). None when it would not differ from what was said."""
    if detect_language(text) == "en":
        return None
    norm = normalize_transcript(text)
    if not norm or norm.strip().lower() == text.strip().lower():
        return None
    return norm


# ---------------------------------------------------------------------------------------------
# Safety filter
# ---------------------------------------------------------------------------------------------

_DOSE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|ug|g|gm|grams?|ml|millilit(?:re|er)s?|units?|iu|mmol|meq|"
    r"tablets?|tabs?|puffs?|drops?|mg/kg|mcg/kg)\b",
    re.IGNORECASE,
)
_FORBIDDEN_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bdiagnos",                      # diagnosis / diagnosed / diagnose
        r"\bdoses?\b", r"\bdosage\b", r"\bdosing\b",
        r"\bprescri",                      # prescribe / prescription
        r"\badminister\b", r"\binject\b", r"\binfuse\b", r"\bbolus\b",
        # Imperative medication instructions ("give aspirin", "start him on insulin"). A question about
        # what was already given ("has aspirin been given?") is allowed.
        r"\b(?:give|start|push|commence|put|administer|use)\b[^.?!]{0,30}?\b(?:aspirin|nitro\w*|gtn|"
        r"adrenaline|epinephrine|insulin|morphine|fentanyl|heparin|tpa|alteplase|tenecteplase|amiodarone|"
        r"atropine|naloxone|midazolam|diazepam|lorazepam|salbutamol|ondansetron|paracetamol|ibuprofen|"
        r"antibiotics?|dextrose|glucagon|clopidogrel|ticagrelor|furosemide|steroids?|hydrocortisone)\b",
        r"\b(?:has|is having|is|likely|probably|definitely|confirms?|consistent with)\s+(?:an?\s+)?"
        r"(?:stemi|nstemi|mi|myocardial infarction|heart attack|stroke|sepsis|pe|pulmonary embolism|"
        r"aortic dissection|anaphylaxis|dka)\b",
        r"\bthis is (?:an?\s+)?(?:stemi|mi|heart attack|stroke|sepsis)\b",
        r"\bno need (?:to|for) (?:hospital|ambulance|er|doctor)\b",
        r"\btriage (?:level|as)\b", r"\besi\s*[1-5]\b", r"\bnews2?\s*(?:score)?\s*(?:is|=)\s*\d",
    )
]


def is_safe_suggestion(text: Optional[str]) -> bool:
    """False for anything that reads as a diagnosis, a dose / dosing instruction, or an acuity
    verdict. Acuity belongs to the deterministic scorers only."""
    t = (text or "").strip()
    if not t or len(t) > 220:
        return False
    if _DOSE_PATTERN.search(t):
        return False
    return not any(p.search(t) for p in _FORBIDDEN_PATTERNS)


# ---------------------------------------------------------------------------------------------
# Rule-based templates (zero-key mode, and the top-up when an LLM returns too few safe items)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Template:
    key: str
    text: dict[str, str]
    category: str
    # Words that show this was already asked (ER side) and is waiting for an answer
    asked_terms: tuple[str, ...] = ()


ER_TEMPLATES: dict[str, Template] = {t.key: t for t in (
    Template("q_bp_repeat", {
        "en": "Please repeat the blood pressure. Is the patient dizzy, pale or sweaty?",
        "ta": "BP-ஐ மீண்டும் பாருங்கள். நோயாளிக்கு தலைசுற்றல், வெளிறிப்போதல் அல்லது வியர்வை இருக்கிறதா?",
        "hi": "कृपया BP दोबारा देखिए। क्या मरीज़ को चक्कर, पीलापन या पसीना है?",
    }, "red_flag", ("bp", "blood pressure", "dizzy")),
    Template("q_spo2", {
        "en": "What is the oxygen level (SpO2) now, and is the patient on oxygen?",
        "ta": "இப்போது ஆக்சிஜன் அளவு (SpO2) என்ன? நோயாளிக்கு ஆக்சிஜன் கொடுக்கப்படுகிறதா?",
        "hi": "अभी ऑक्सीजन लेवल (SpO2) कितना है? क्या मरीज़ को ऑक्सीजन लगी है?",
    }, "red_flag", ("spo2", "oxygen", "saturation")),
    Template("q_hr", {
        "en": "Please recheck the pulse. Is it regular or irregular?",
        "ta": "நாடித்துடிப்பை மீண்டும் பாருங்கள். அது சீராக இருக்கிறதா?",
        "hi": "कृपया नब्ज़ दोबारा देखिए। क्या यह नियमित है या अनियमित?",
    }, "red_flag", ("pulse", "heart rate")),
    Template("q_breathing_hard", {
        "en": "Is breathing getting harder? Can the patient speak full sentences?",
        "ta": "மூச்சு விடுவது கஷ்டமாகிறதா? நோயாளி முழு வாக்கியம் பேச முடிகிறதா?",
        "hi": "क्या सांस लेना मुश्किल हो रहा है? क्या मरीज़ पूरा वाक्य बोल पा रहे हैं?",
    }, "red_flag", ("breathing", "sentences")),
    Template("q_avpu", {
        "en": "Is the patient awake and talking normally, confused, or not responding?",
        "ta": "நோயாளி விழித்து சாதாரணமாக பேசுகிறாரா, குழப்பமாக இருக்கிறாரா, அல்லது பதில் இல்லையா?",
        "hi": "क्या मरीज़ जागे हुए हैं और ठीक से बात कर रहे हैं, उलझन में हैं, या जवाब नहीं दे रहे?",
    }, "missing_atmist", ("awake", "responding", "conscious", "avpu", "alert")),
    Template("q_onset_chest", {
        "en": "When did the chest pain start, and does it spread to the arm, jaw or back?",
        "ta": "நெஞ்சு வலி எப்போது தொடங்கியது? கை, தாடை அல்லது முதுகுக்கு பரவுகிறதா?",
        "hi": "सीने में दर्द कब शुरू हुआ? क्या यह हाथ, जबड़े या पीठ तक फैल रहा है?",
    }, "missing_atmist", ("start", "started", "when did", "spread", "radiat")),
    Template("q_last_normal", {
        "en": "What time was the patient last seen normal?",
        "ta": "நோயாளி கடைசியாக எப்போது சாதாரணமாக இருந்தார்?",
        "hi": "मरीज़ आखिरी बार कब बिल्कुल ठीक दिखे थे?",
    }, "missing_atmist", ("last seen", "last known", "normal")),
    Template("q_seizure", {
        "en": "How long did the seizure last, and has it stopped now?",
        "ta": "வலிப்பு எவ்வளவு நேரம் இருந்தது? இப்போது நின்றுவிட்டதா?",
        "hi": "दौरा कितनी देर रहा, और क्या अब रुक गया है?",
    }, "missing_atmist", ("seizure", "fit", "how long")),
    Template("q_mechanism", {
        "en": "How did the injury happen: speed, height of fall, helmet or seatbelt?",
        "ta": "காயம் எப்படி ஏற்பட்டது? வேகம், எவ்வளவு உயரத்தில் இருந்து விழுந்தார், ஹெல்மெட் அல்லது சீட் பெல்ட் இருந்ததா?",
        "hi": "चोट कैसे लगी? रफ़्तार, कितनी ऊंचाई से गिरे, हेलमेट या सीट बेल्ट था?",
    }, "missing_atmist", ("how did", "speed", "helmet", "seatbelt", "fall")),
    Template("q_onset", {
        "en": "When did the symptoms start?",
        "ta": "அறிகுறிகள் எப்போது தொடங்கின?",
        "hi": "ये लक्षण कब शुरू हुए?",
    }, "missing_atmist", ("start", "started", "when did", "how long ago")),
    Template("q_glucose", {
        "en": "Has the blood sugar been checked? What was the reading?",
        "ta": "ரத்த சர்க்கரை பார்த்தீர்களா? அளவு என்ன?",
        "hi": "क्या ब्लड शुगर चेक किया? रीडिंग कितनी थी?",
    }, "missing_atmist", ("sugar", "glucose")),
    Template("q_rr", {
        "en": "How fast is the patient breathing? Can you count breaths for 30 seconds?",
        "ta": "நோயாளி எவ்வளவு வேகமாக மூச்சு விடுகிறார்? 30 வினாடிகள் மூச்சை எண்ண முடியுமா?",
        "hi": "मरीज़ कितनी तेज़ सांस ले रहे हैं? क्या आप 30 सेकंड तक सांसें गिन सकते हैं?",
    }, "missing_atmist", ("breaths", "breathing rate", "respiratory")),
    Template("q_vitals", {
        "en": "Can you share the blood pressure and pulse?",
        "ta": "BP மற்றும் நாடித்துடிப்பு சொல்ல முடியுமா?",
        "hi": "क्या आप BP और नब्ज़ बता सकते हैं?",
    }, "missing_atmist", ("bp", "blood pressure", "pulse")),
    Template("q_age_complaint", {
        "en": "What is the patient's age and main problem?",
        "ta": "நோயாளியின் வயது என்ன, முக்கிய பிரச்சனை என்ன?",
        "hi": "मरीज़ की उम्र क्या है और मुख्य तकलीफ़ क्या है?",
    }, "missing_atmist", ("age", "main problem")),
    Template("q_allergies", {
        "en": "Does the patient have any medicine allergies?",
        "ta": "நோயாளிக்கு ஏதாவது மருந்து அலர்ஜி இருக்கிறதா?",
        "hi": "क्या मरीज़ को किसी दवा से एलर्जी है?",
    }, "missing_atmist", ("allerg",)),
    Template("q_eta", {
        "en": "How many minutes until you reach the hospital?",
        "ta": "மருத்துவமனைக்கு வர இன்னும் எத்தனை நிமிடம் ஆகும்?",
        "hi": "अस्पताल पहुंचने में कितने मिनट लगेंगे?",
    }, "missing_atmist", ("minutes", "eta", "reach")),
    Template("q_history", {
        "en": "Any past illness like diabetes, heart disease or high BP? Any regular medicines?",
        "ta": "சர்க்கரை, இதய நோய், அதிக BP போன்ற பழைய நோய் ஏதாவது இருக்கிறதா? வழக்கமாக சாப்பிடும் மருந்துகள்?",
        "hi": "क्या पहले से कोई बीमारी है, जैसे डायबिटीज़, दिल की बीमारी या हाई BP? कोई रोज़ की दवा?",
    }, "clarification", ("diabetes", "history", "past illness", "regular medicine")),
)}

ATTENDER_TEMPLATES: dict[str, Template] = {t.key: t for t in (
    Template("a_answer_er", {
        "en": "Please answer the doctor's question above, in your own words.",
        "ta": "மேலே டாக்டர் கேட்ட கேள்விக்கு உங்கள் வார்த்தைகளில் பதில் சொல்லுங்கள்.",
        "hi": "ऊपर डॉक्टर के सवाल का जवाब अपने शब्दों में दीजिए।",
    }, "clarification"),
    Template("a_awake", {
        "en": "Tell the doctor if the patient is awake and talking.",
        "ta": "நோயாளி கண் விழித்து பேசுகிறாரா என்று டாக்டரிடம் சொல்லுங்கள்.",
        "hi": "डॉक्टर को बताइए कि मरीज़ होश में हैं और बात कर रहे हैं या नहीं।",
    }, "missing_atmist"),
    Template("a_breathing", {
        "en": "Tell the doctor if breathing is getting easier or harder.",
        "ta": "மூச்சு விடுவது எளிதாகிறதா, கஷ்டமாகிறதா என்று டாக்டரிடம் சொல்லுங்கள்.",
        "hi": "डॉक्टर को बताइए कि सांस लेना आसान हो रहा है या मुश्किल।",
    }, "red_flag"),
    Template("a_onset", {
        "en": "Tell the doctor when the problem started.",
        "ta": "பிரச்சனை எப்போது தொடங்கியது என்று டாக்டரிடம் சொல்லுங்கள்.",
        "hi": "डॉक्टर को बताइए कि तकलीफ़ कब शुरू हुई।",
    }, "missing_atmist"),
    Template("a_pain", {
        "en": "Tell the doctor where the pain is and if it is spreading.",
        "ta": "வலி எங்கே இருக்கிறது, பரவுகிறதா என்று டாக்டரிடம் சொல்லுங்கள்.",
        "hi": "डॉक्टर को बताइए कि दर्द कहाँ है और क्या फैल रहा है।",
    }, "missing_atmist"),
    Template("a_allergies", {
        "en": "Tell the doctor about any medicine allergies.",
        "ta": "நோயாளிக்கு ஏதாவது மருந்து அலர்ஜி இருந்தால் டாக்டரிடம் சொல்லுங்கள்.",
        "hi": "अगर मरीज़ को किसी दवा से एलर्जी है तो डॉक्टर को बताइए।",
    }, "missing_atmist"),
    Template("a_history", {
        "en": "Tell the doctor about past illnesses like diabetes, heart or BP problems, and regular medicines.",
        "ta": "சர்க்கரை, இதய நோய், BP போன்ற பழைய நோய்கள், வழக்கமான மருந்துகள் இருந்தால் டாக்டரிடம் சொல்லுங்கள்.",
        "hi": "डायबिटीज़, दिल या BP जैसी पुरानी बीमारियाँ और रोज़ की दवाइयाँ हों तो डॉक्टर को बताइए।",
    }, "clarification"),
    Template("a_eta", {
        "en": "Tell the doctor how many minutes until you reach the hospital.",
        "ta": "மருத்துவமனைக்கு வர இன்னும் எத்தனை நிமிடம் ஆகும் என்று சொல்லுங்கள்.",
        "hi": "अस्पताल पहुंचने में कितने मिनट लगेंगे, डॉक्टर को बताइए।",
    }, "missing_atmist"),
    Template("a_change", {
        "en": "If anything changes, like more pain or sleepiness, tell the doctor straight away.",
        "ta": "வலி அதிகமானால் அல்லது தூக்கக் கலக்கம் வந்தால் உடனே டாக்டரிடம் சொல்லுங்கள்.",
        "hi": "अगर कुछ भी बदले, जैसे दर्द बढ़े या नींद आए, तो तुरंत डॉक्टर को बताइए।",
    }, "clarification"),
    Template("a_reassure", {
        "en": "Stay with the patient and keep talking to them calmly. The hospital team is getting ready.",
        "ta": "நோயாளியுடன் இருங்கள், அமைதியாக பேசிக்கொண்டே இருங்கள். மருத்துவக் குழு தயாராகிறது.",
        "hi": "मरीज़ के साथ रहिए और शांति से बात करते रहिए। अस्पताल की टीम तैयारी कर रही है।",
    }, "reassurance"),
)}

ER_TEXT_INDEX: dict[str, Template] = {t.text["en"].strip().lower(): t for t in ER_TEMPLATES.values()}


def translate_known_er_text(text: str, lang: Lang) -> Optional[str]:
    """Offline translation for an ER message that is one of the copilot's question templates."""
    if lang == "en":
        return None
    tpl = ER_TEXT_INDEX.get((text or "").strip().lower())
    return tpl.text.get(lang) if tpl else None


@dataclass
class Draft:
    text: str
    category: str
    rationale: str
    priority: str = "normal"
    translated: Optional[str] = None
    key: Optional[str] = None


@dataclass
class CopilotResult:
    er_clinician: list[Draft] = field(default_factory=list)
    attender: list[Draft] = field(default_factory=list)
    provider: str = "rule-based"
    errors: list[str] = field(default_factory=list)


def _case_text(atmist: ATMIST) -> str:
    return " ".join([atmist.mechanism_or_complaint or "", *atmist.injuries_findings]).lower()


def _has(text: str, *terms: str) -> bool:
    return any(re.search(r"(?<!\w)" + re.escape(t), text) for t in terms)


def _pending_er_questions(messages: list[CaseMessage]) -> str:
    """Text of ER messages sent since the attender side last spoke (questions still unanswered)."""
    pending: list[str] = []
    for m in reversed(messages):
        if m.sender_role in ATTENDER_SIDE:
            break
        if m.sender_role == "er_clinician":
            pending.append((m.raw_transcript or "") + " " + (m.translated_text or ""))
    return " ".join(pending).lower()


def _recent_attender_text(messages: list[CaseMessage], n: int = 4) -> str:
    texts = [
        (m.raw_transcript or "") + " " + (m.translated_text or "")
        for m in messages if m.sender_role in ATTENDER_SIDE
    ]
    return normalize_transcript(" ".join(texts[-n:])).lower()


def rule_based_suggestions(
    case: CasePayload,
    messages: list[CaseMessage],
    lang: Lang,
    excluded_texts: set[str] | None = None,
) -> CopilotResult:
    """Deterministic suggestions from missing ATMIST fields, abnormal vitals and red-flag terms."""
    excluded = {t.strip().lower() for t in (excluded_texts or set())}
    a = case.atmist
    v = a.vitals
    text = _case_text(a)
    pending = _pending_er_questions(messages)
    heard = _recent_attender_text(messages)

    chest = _has(text, "chest pain", "angina", "cardiac", "tightness")
    stroke = _has(text, "stroke", "slurred", "facial droop", "weakness", "paralysis", "aphasia")
    trauma = _has(text, "trauma", "accident", "rta", "crash", "fall", "fracture", "injury")
    seizure = _has(text, "seizure", "fit", "convulsion")
    sob = _has(text, "shortness of breath", "breath", "wheez", "asthma", "dyspnea")
    altered = v.avpu in ("C", "V", "P", "U") or (v.gcs is not None and v.gcs < 15)

    er: list[tuple[str, str, str]] = []  # (template key, priority, rationale)

    def add_er(key: str, priority: str, rationale: str) -> None:
        tpl = ER_TEMPLATES[key]
        if any(k == key for k, _, _ in er):
            return
        if tpl.text["en"].strip().lower() in excluded:
            return
        if tpl.asked_terms and pending and any(t in pending for t in tpl.asked_terms):
            return  # already asked, waiting for the answer
        er.append((key, priority, rationale))

    # Red flags from the deterministic vitals
    if v.sbp is not None and v.sbp <= 90:
        add_er("q_bp_repeat", "high", f"Red flag: SBP {v.sbp} mmHg (≤90)")
    if v.spo2 is not None and v.spo2 < 92:
        add_er("q_spo2", "high", f"Red flag: SpO2 {v.spo2}% (<92)")
    if v.hr is not None and (v.hr >= 130 or v.hr <= 40):
        add_er("q_hr", "high", f"Red flag: heart rate {v.hr}/min")
    if (v.rr is not None and v.rr >= 25) or (sob and v.rr is None):
        add_er("q_breathing_hard", "high", f"Red flag: respiratory rate {v.rr}/min" if v.rr else "Breathing complaint, RR not stated")
    # Missing ATMIST fields, most time-critical first
    if not a.mechanism_or_complaint and a.age is None:
        add_er("q_age_complaint", "high", "Missing ATMIST: age and complaint")
    if v.avpu is None and v.gcs is None:
        add_er("q_avpu", "high" if (stroke or seizure) else "normal", "Missing ATMIST: level of consciousness (AVPU)")
    if a.time_of_onset_min is None:
        if chest:
            add_er("q_onset_chest", "high", "Chest pain: onset time missing; radiation not documented")
        elif stroke:
            add_er("q_last_normal", "high", "Stroke signs: last-known-well time missing")
        else:
            add_er("q_onset", "normal", "Missing ATMIST: time of onset")
    if seizure:
        add_er("q_seizure", "high", "Seizure: duration and whether it has stopped")
    if trauma and not _has(heard, "speed", "helmet", "seatbelt", "seat belt", "fell from", "height"):
        add_er("q_mechanism", "normal", "Trauma: mechanism detail not documented")
    if (altered or stroke or seizure) and v.glucose_mgdl is None:
        add_er("q_glucose", "high", "Altered consciousness / neuro signs: glucose missing")
    if v.sbp is None and v.hr is None:
        add_er("q_vitals", "normal", "Missing ATMIST: blood pressure and pulse")
    if v.rr is None:
        add_er("q_rr", "normal", "Missing NEWS2 parameter: respiratory rate")
    if a.allergies is None:
        add_er("q_allergies", "normal", "Missing ATMIST: allergies")
    if a.eta_min is None:
        add_er("q_eta", "normal", "Missing ATMIST: ETA")
    add_er("q_history", "normal", "Background: past history and regular medicines")

    # Highest priority first, original order otherwise
    er_sorted = sorted(er, key=lambda item: 0 if item[1] == "high" else 1)[:3]
    result = CopilotResult(provider="rule-based")
    for key, priority, rationale in er_sorted:
        tpl = ER_TEMPLATES[key]
        result.er_clinician.append(Draft(
            text=tpl.text["en"],
            translated=tpl.text.get(lang) if lang != "en" else None,
            category=tpl.category,
            rationale=rationale,
            priority=priority,
            key=key,
        ))

    # Attender side: what helpful detail to share next, in their language
    att: list[tuple[str, str, str]] = []

    def add_att(key: str, priority: str, rationale: str) -> None:
        tpl = ATTENDER_TEMPLATES[key]
        if any(k == key for k, _, _ in att):
            return
        if tpl.text["en"].strip().lower() in excluded:
            return
        att.append((key, priority, rationale))

    if pending.strip():
        add_att("a_answer_er", "high", "The doctor asked a question that is not answered yet")
    if sob or (v.spo2 is not None and v.spo2 < 92) or (v.rr is not None and v.rr >= 25):
        add_att("a_breathing", "high", "Breathing is a red-flag area for this patient")
    if v.avpu is None and v.gcs is None:
        add_att("a_awake", "normal", "Level of consciousness not yet shared")
    if a.time_of_onset_min is None:
        add_att("a_onset", "normal", "Onset time not yet shared")
    if chest and not _has(heard, "spread", "arm", "jaw", "back"):
        add_att("a_pain", "normal", "Pain location / spread not yet shared")
    if a.allergies is None:
        add_att("a_allergies", "normal", "Allergies not yet shared")
    add_att("a_history", "normal", "Past illnesses and regular medicines help the ER team")
    if a.eta_min is None:
        add_att("a_eta", "normal", "Arrival time not yet shared")
    add_att("a_change", "normal", "Tell the ER about any change on the way")

    att_sorted = sorted(att, key=lambda item: 0 if item[1] == "high" else 1)[:2]
    for key, priority, rationale in att_sorted:
        tpl = ATTENDER_TEMPLATES[key]
        result.attender.append(Draft(
            text=tpl.text["en"], translated=tpl.text.get(lang) if lang != "en" else None,
            category=tpl.category, rationale=rationale, priority=priority, key=key,
        ))
    # Always end with one calm reassurance prompt for the attender (3 chips in total)
    reassure = ATTENDER_TEMPLATES["a_reassure"]
    if reassure.text["en"].strip().lower() not in excluded or len(result.attender) < 2:
        result.attender.append(Draft(
            text=reassure.text["en"], translated=reassure.text.get(lang) if lang != "en" else None,
            category="reassurance", rationale="Keep the attender calm and engaged", key="a_reassure",
        ))
    return result


# ---------------------------------------------------------------------------------------------
# LLM tier (Groq -> Gemini -> Ollama), validated and safety-filtered
# ---------------------------------------------------------------------------------------------

COPILOT_SYSTEM_PROMPT = """You are a clinical conversation copilot for an ambulance-to-emergency-room voice channel in India.
An attender (family member / bystander) or EMT in the ambulance talks to an ER clinician. Speech may mix Tamil, Hindi and English.

Your ONLY job: suggest what each side could ask or share next.
- "er_clinician": 2-3 concise, high-yield QUESTIONS the ER clinician can send to the ambulance, written in plain English
  (simple enough for a family member) and also in the attender language. Target missing ATMIST fields
  (Age, Time of onset, Mechanism/complaint, Injuries/findings, Signs/vitals, Treatment, allergies, ETA),
  abnormal vitals, or red flags.
- "attender": 2-3 simple, calm prompts telling the attender what helpful detail to share next, or a safe reassurance.

STRICT RULES:
- Never state or suggest a diagnosis ("this is a heart attack", "likely stroke").
- Never mention medication doses, dosing, or instructions to give / administer / inject any medicine.
- Never state a triage level, NEWS2 or ESI value: acuity is computed separately by validated rules.
- Do not repeat questions listed under "Already asked or dismissed".
- Keep each text under 160 characters.

Return ONLY JSON:
{"er_clinician":[{"text":"...","text_local":"...","category":"missing_atmist|red_flag|clarification|reassurance","rationale":"...","priority":"high|normal"}],
 "attender":[{"text":"...","text_local":"...","category":"missing_atmist|red_flag|clarification|reassurance","rationale":"...","priority":"high|normal"}]}
"text" is English. "text_local" is the same sentence in the attender language (same as text when the language is English)."""

TRANSLATE_SYSTEM_PROMPT = """You translate short ambulance-to-ER conversation turns. Speech may mix Tamil, Hindi and English.
Translate faithfully: never add, remove or interpret clinical facts, numbers or units. No diagnosis, no advice.
Return ONLY JSON: {"translation":"...","detected_language":"en|ta|hi|mixed"}"""

_LANG_NAMES = {"en": "English", "ta": "Tamil (Tamil script)", "hi": "Hindi (Devanagari script)"}


def llm_available() -> bool:
    s = get_settings()
    if not s.copilot_llm_enabled:
        return False
    groq = bool(s.groq_api_key) and not s.groq_api_key.startswith("gsk_your_")
    gemini = bool(s.gemini_api_key) and not s.gemini_api_key.startswith("AIza_your_")
    return groq or gemini or s.local_llm_configured


async def _llm_json(system_prompt: str, user_prompt: str, max_tokens: int = 500) -> tuple[dict, str]:
    """Run the extraction provider chain with a different system prompt. Returns (json, provider)."""
    s = get_settings()
    errors: list[str] = []
    calls = [
        ("groq", lambda: _call_groq_llama(user_prompt, system_prompt=system_prompt)),
        ("gemini", lambda: _call_gemini_flash(user_prompt, system_prompt=system_prompt)),
    ]
    if s.local_llm_configured:
        calls.append(("ollama", lambda: _call_ollama(
            user_prompt, system_prompt=system_prompt, output_hint="Output compact JSON on one line.",
            max_tokens=max_tokens,
        )))
    for name, call in calls:
        try:
            raw = await call()
            parsed = json.loads(_strip_json_fences(raw))
            if not isinstance(parsed, dict):
                raise ValueError("JSON root is not an object")
            return parsed, name
        except Exception as exc:  # provider down, timeout, bad JSON: try the next tier
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:120]}")
    raise RuntimeError("; ".join(errors))


def _summarise_case(case: CasePayload) -> str:
    a = case.atmist
    v = a.vitals
    vit = ", ".join(f"{k}={getattr(v, k)}" for k in type(v).model_fields if getattr(v, k) is not None) or "none stated"
    return (
        f"Age {a.age}, sex {a.sex}, complaint: {a.mechanism_or_complaint}, findings: {a.injuries_findings}, "
        f"onset_min: {a.time_of_onset_min}, vitals: {vit}, treatments: {a.treatments}, "
        f"allergies: {a.allergies}, eta_min: {a.eta_min}. "
        f"Deterministic NEWS2 {case.scoring.news2.total_score} ({case.scoring.news2.risk_band}"
        f"{', partial' if case.scoring.news2.is_partial else ''}), ESI {case.scoring.esi.level}. "
        f"Missing NEWS2 parameters: {case.scoring.news2.missing_parameters}."
    )


def _parse_llm_drafts(items: object, lang: Lang, target: str) -> list[Draft]:
    drafts: list[Draft] = []
    if not isinstance(items, list):
        return drafts
    for item in items[:4]:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        local = str(item.get("text_local") or "").strip() or None
        category = str(item.get("category") or "clarification").strip()
        if category not in ("missing_atmist", "red_flag", "clarification", "reassurance"):
            category = "clarification"
        priority = "high" if str(item.get("priority") or "").lower() == "high" else "normal"
        if not is_safe_suggestion(text):
            continue
        if local and not is_safe_suggestion(local):
            local = None
        if lang == "en" or (local and local.strip().lower() == text.lower()):
            local = None
        drafts.append(Draft(
            text=text[:200], translated=local[:300] if local else None, category=category,
            rationale=str(item.get("rationale") or "")[:200], priority=priority,
        ))
    return drafts[:3]


async def generate_suggestions(
    case: CasePayload,
    messages: list[CaseMessage],
    lang: Lang,
    excluded_texts: set[str] | None = None,
) -> CopilotResult:
    """2-3 suggestions per role. LLM tier when configured, rule-based otherwise; LLM output is
    safety-filtered and topped up from the rule-based tier so each side always gets >= 2."""
    rules = rule_based_suggestions(case, messages, lang, excluded_texts)
    if not llm_available():
        return rules

    excluded = sorted(excluded_texts or set())[:20]
    convo = "\n".join(
        f"[{m.sender_role}] {(m.raw_transcript or '')[:240]}"
        + (f" (EN: {m.translated_text[:240]})" if m.translated_text else "")
        for m in messages[-10:] if m.message_type != "acuity_alert"
    ) or "(no messages yet)"
    user_prompt = (
        f"Attender language: {_LANG_NAMES[lang]}\n"
        f"Case: {_summarise_case(case)}\n"
        f"Conversation (oldest first):\n{convo}\n"
        f"Already asked or dismissed: {json.dumps(excluded, ensure_ascii=False)}"
    )
    try:
        parsed, provider = await _llm_json(COPILOT_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:
        rules.errors.append(str(exc))
        return rules

    excluded_lower = {t.strip().lower() for t in (excluded_texts or set())}
    er = [d for d in _parse_llm_drafts(parsed.get("er_clinician"), lang, "er_clinician")
          if d.text.strip().lower() not in excluded_lower]
    att = [d for d in _parse_llm_drafts(parsed.get("attender"), lang, "attender")
           if d.text.strip().lower() not in excluded_lower]

    def top_up(chosen: list[Draft], fallback: list[Draft]) -> list[Draft]:
        texts = {d.text.strip().lower() for d in chosen}
        for d in fallback:
            if len(chosen) >= 2:
                break
            if d.text.strip().lower() not in texts:
                chosen.append(d)
        return chosen[:3]

    return CopilotResult(
        er_clinician=top_up(er, rules.er_clinician),
        attender=top_up(att, rules.attender),
        provider=f"{provider}-copilot" if (er or att) else "rule-based",
        errors=rules.errors,
    )


async def translate_turn(text: str, target: Lang) -> Optional[tuple[str, str]]:
    """LLM translation of one turn into target ('en' = English clinical normalisation).
    Returns (translation, detected_language) or None when no LLM answered."""
    if not text.strip() or not llm_available():
        return None
    try:
        parsed, _provider = await _llm_json(
            TRANSLATE_SYSTEM_PROMPT,
            f"Target language: {_LANG_NAMES[target]}\nText: \"{text[:800]}\"",
            max_tokens=300,
        )
    except Exception:
        return None
    translation = str(parsed.get("translation") or "").strip()
    detected = str(parsed.get("detected_language") or "").strip().lower()
    if detected not in ("en", "ta", "hi", "mixed"):
        detected = detect_language(text)
    if not translation or translation.strip().lower() == text.strip().lower():
        return None
    return translation[:1200], detected


def drafts_to_rows(case_id: str, target_role: str, drafts: list[Draft], provider: str) -> list[AISuggestionRow]:
    # created_at steps by 1 µs so the stored order is the copilot's ranking
    base = datetime.now(timezone.utc)
    return [
        AISuggestionRow(
            id=f"sg_{uuid.uuid4().hex[:12]}",
            case_id=case_id,
            target_role=target_role,
            suggestion_text=d.text,
            translated_suggestion=d.translated,
            category=d.category,
            rationale=d.rationale,
            priority=d.priority,
            status="active",
            created_at=(base + timedelta(microseconds=i)).isoformat(),
            provider=provider,
        )
        for i, d in enumerate(drafts)
    ]


__all__ = [
    "AI_SUGGESTION_LABEL",
    "CopilotResult",
    "Draft",
    "attender_language",
    "detect_language",
    "drafts_to_rows",
    "generate_suggestions",
    "is_safe_suggestion",
    "language_family",
    "llm_available",
    "offline_clinical_normalization",
    "rule_based_suggestions",
    "translate_known_er_text",
    "translate_turn",
]
