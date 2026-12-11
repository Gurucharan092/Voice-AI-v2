"""ATMIST extraction: Groq JSON mode -> Gemini Flash -> local Ollama -> rule-based fallback, with strict validation."""

import json
import re
from dataclasses import dataclass
from typing import Any, Optional
import httpx
from pydantic import ValidationError

from app import usage
from app.config import get_settings
from app.schema import ATMIST, ExtractionFlag, Vitals

NUMBER_WORDS = {
    # English
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
    # Tamil (transliterated)
    "onnu": "1", "rendu": "2", "moonu": "3", "naalu": "4", "anju": "5",
    "aaru": "6", "ezhu": "7", "ettu": "8", "onbathu": "9", "pathu": "10",
    "iruvathu": "20", "muppathu": "30", "naalpathu": "40", "aimbathu": "50",
    "aruvathu": "60", "ezhuvathu": "70", "enbathu": "80", "thonnooru": "90",
    "nooru": "100",
    # Tamil script number & English transliterated number words
    "பத்து": "10", "இருபது": "20", "முப்பது": "30", "நாற்பது": "40",
    "ஐம்பது": "50", "அறுபது": "60", "எழுபது": "70", "எண்பது": "80",
    "தொண்ணூறு": "90", "நூறு": "100",
    "ஒன்று": "1", "இரண்டு": "2", "மூன்று": "3", "நான்கு": "4", "ஐந்து": "5",
    "ஏழு": "7", "எட்டு": "8", "ஒன்பது": "9",
    "ஒன்": "1", "டூ": "2", "திரீ": "3", "ஃபோர்": "4", "ஃபைவ்": "5",
    "சிக்ஸ்": "6", "செவன்": "7", "எயிட்": "8", "நைன்": "9", "டென்": "10",
    "ட்வெண்ட்டி": "20", "டுவென்டி": "20", "தேர்ட்டி": "30", "ஃபார்ட்டி": "40",
    "ஃபிஃப்டி": "50", "சிக்ஸ்டி": "60", "செவென்டி": "70", "எய்ட்டி": "80",
    "நைன்டி": "90", "ஹன்ட்ரட்": "100",
    # Hindi (transliterated)
    "ek": "1", "chaar": "4", "paanch": "5",
    "chhe": "6", "saat": "7", "aath": "8", "nau": "9", "das": "10",
    "bees": "20", "tees": "30", "chalis": "40", "pachas": "50",
    "sattar": "70", "assi": "80", "nabbe": "90", "sau": "100",
    # Hindi Devanagari number words
    "दस": "10", "बीस": "20", "तीस": "30", "चालीस": "40", "पचास": "50",
    "साठ": "60", "सत्तर": "70", "अस्सी": "80", "नब्बे": "90", "सौ": "100",
}

EXTRACTION_SYSTEM_PROMPT = """You are a clinical ambulance handover parser.
Extract structured ATMIST JSON from a code-switched (Tamil/Hindi/English) paramedic transcript.

STRICT RULES:
1. Copy ONLY values that were explicitly spoken in the transcript.
2. Use null when a field was NOT stated. NEVER estimate, infer, or invent vitals.
3. Translate complaints, injuries, and treatments into concise clinical English. Keep severity words that were said (minor, mild, small, severe, deep, heavy).
4. Detect language mix as one of: "ta-en", "hi-en", "en".
5. Return ONLY valid JSON matching this schema:
{
  "age": int|null,
  "sex": "M"|"F"|"O"|null,
  "time_of_onset_min": int|null,
  "mechanism_or_complaint": string|null,
  "injuries_findings": string[],
  "vitals": {
    "sbp": int|null, "dbp": int|null, "hr": int|null, "rr": int|null,
    "spo2": int|null, "on_oxygen": bool|null, "temp_c": float|null,
    "avpu": "A"|"C"|"V"|"P"|"U"|null, "gcs": int|null, "glucose_mgdl": int|null
  },
  "treatments": string[],
  "allergies": string[]|null,
  "eta_min": int|null,
  "language_detected": "ta-en"|"hi-en"|"en"
}

WORKED EXAMPLES:
Example 1 (Tamil-English):
Transcript: "48-year-old male, severe chest pain 30 minutes-aa irukku, heavy sweating, BP 90 by 60, pulse 118, SpO2 94, aspirin kuduthutom, 7 minutes-la vandhuduvom."
JSON: {"age":48,"sex":"M","time_of_onset_min":30,"mechanism_or_complaint":"chest pain","injuries_findings":["heavy sweating"],"vitals":{"sbp":90,"dbp":60,"hr":118,"rr":null,"spo2":94,"on_oxygen":null,"temp_c":null,"avpu":null,"gcs":null,"glucose_mgdl":null},"treatments":["aspirin"],"allergies":null,"eta_min":7,"language_detected":"ta-en"}

Example 2 (Hindi-English):
Transcript: "62 female, left side weakness aur slurred speech 45 minute se hai, BP 170 by 95, pulse 88, sugar 250, alert hai, 10 minute mein pahunch rahe hain."
JSON: {"age":62,"sex":"F","time_of_onset_min":45,"mechanism_or_complaint":"suspected stroke","injuries_findings":["left-sided weakness","slurred speech"],"vitals":{"sbp":170,"dbp":95,"hr":88,"rr":null,"spo2":null,"on_oxygen":null,"temp_c":null,"avpu":"A","gcs":null,"glucose_mgdl":250},"treatments":[],"allergies":null,"eta_min":10,"language_detected":"hi-en"}

Example 3 (English):
Transcript: "27 male RTA motorcycle crash, right thigh deformity, BP 88 over 54, HR 126, SpO2 92 on oxygen, IV saline started, no known allergies, ETA 5 minutes."
JSON: {"age":27,"sex":"M","time_of_onset_min":null,"mechanism_or_complaint":"motorcycle RTA trauma","injuries_findings":["right thigh deformity"],"vitals":{"sbp":88,"dbp":54,"hr":126,"rr":null,"spo2":92,"on_oxygen":true,"temp_c":null,"avpu":null,"gcs":null,"glucose_mgdl":null},"treatments":["IV saline"],"allergies":["none"],"eta_min":5,"language_detected":"en"}

Example 4 (Tamil-English respiratory):
Transcript: "55 male, moochu vida kashtam 2 hours-aa irukku, wheezing, BP 130 by 80, pulse 112, RR 28, SpO2 88, nebulizer kuduthutom, 5 minutes-la vandhuduvom."
JSON: {"age":55,"sex":"M","time_of_onset_min":120,"mechanism_or_complaint":"shortness of breath","injuries_findings":["wheezing"],"vitals":{"sbp":130,"dbp":80,"hr":112,"rr":28,"spo2":88,"on_oxygen":null,"temp_c":null,"avpu":null,"gcs":null,"glucose_mgdl":null},"treatments":["nebulizer"],"allergies":null,"eta_min":5,"language_detected":"ta-en"}

Example 5 (Tamil script):
Transcript: "65 வயது பெண், மூச்சு திணறல் ஒரு மணி நேரமா இருக்கு, பிபி 100 பை 70, பல்ஸ் 124, SpO2 86, ஆக்ஸிஜன் கொடுத்துட்டோம், 8 நிமிஷத்துல வந்துடுவோம்."
JSON: {"age":65,"sex":"F","time_of_onset_min":60,"mechanism_or_complaint":"shortness of breath","injuries_findings":[],"vitals":{"sbp":100,"dbp":70,"hr":124,"rr":null,"spo2":86,"on_oxygen":true,"temp_c":null,"avpu":null,"gcs":null,"glucose_mgdl":null},"treatments":["oxygen"],"allergies":null,"eta_min":8,"language_detected":"ta-en"}

Example 6 (Hindi, Devanagari script):
Transcript: "70 साल का पुरुष, सिर पर चोट, बेहोश है, बीपी 160/100, पल्स 52, सांस 10, शुगर 110, 12 मिनट में पहुंचेंगे।"
JSON: {"age":70,"sex":"M","time_of_onset_min":null,"mechanism_or_complaint":"head injury","injuries_findings":["unresponsive"],"vitals":{"sbp":160,"dbp":100,"hr":52,"rr":10,"spo2":null,"on_oxygen":null,"temp_c":null,"avpu":"U","gcs":null,"glucose_mgdl":110},"treatments":[],"allergies":null,"eta_min":12,"language_detected":"hi-en"}

The transcript may be in English letters, Tamil script, Devanagari, or a mix, and numbers may be digits or number words.
If the speaker self-corrects (e.g. "BP 100, sorry 90 by 60"), use the final corrected value.
"""

SANITY_RANGES: dict[str, tuple[float, float]] = {
    "age": (0, 120),
    "time_of_onset_min": (0, 10080),
    "eta_min": (0, 240),
    "sbp": (40, 300),
    "dbp": (20, 200),
    "hr": (20, 250),
    "rr": (4, 60),
    "spo2": (50, 100),
    "temp_c": (30.0, 43.0),
    "gcs": (3, 15),
    "glucose_mgdl": (20, 1000),
}


@dataclass
class ExtractionOutcome:
    atmist: ATMIST
    raw_llm_output: str
    provider: str
    flags: list[ExtractionFlag]
    normalized_transcript: str


class ExtractionError(RuntimeError):
    """Raised when extraction fails across all configured providers."""


# Units that may follow a number; a number followed by one of these is never joined to the one before it.
_UNIT_WORDS = (
    r"min|mins|minute|minutes|minit|hr|hrs|hour|hours|nimidam|nimisham|ghante|ghanta|"
    r"sec|secs|second|seconds|day|days|l|lit|litre|litres|liter|liters|lpm|mg|mcg|ml|g|kg|"
    r"unit|units|year|years|yr|yrs|saal|மினிட்ஸ்|மினிட்ஸில்|மினிட்|நிமிடம்|நிமிஷம்|மினட்|मिनट|घंटे"
)
_NOT_UNIT = r"(?!\d)(?!\s*-?\s*(?:" + _UNIT_WORDS + r")(?![A-Za-z]))"
_VITAL_KEYWORD = (
    r"(?:bp|blood pressure|pulse|hr|heart rate|spo2|spo|sats?|saturation|rr|"
    r"resp(?:iratory)?\s*rate|resp|sugar|glucose|grbs|cbg|temp|temperature|gcs)"
)
_KW_PREFIX = r"(\b" + _VITAL_KEYWORD + r"\b\s*(?:is|of|at|:|=)?\s*)"


def _join_vital_numbers(text: str) -> str:
    """Join split spoken numbers only directly after a vital keyword (e.g. "pulse 1 18" -> "pulse 118")."""
    flags = re.IGNORECASE
    # Spoken hundreds after number-word substitution: "1 100 18" -> 118, "1 100 and 10" -> 110, "2 100" -> 200
    text = re.sub(
        r"\b([12])\s+100(?:\s+and)?\s+([1-9]\d?)" + _NOT_UNIT,
        lambda m: str(int(m.group(1)) * 100 + int(m.group(2))),
        text,
    )
    text = re.sub(r"\b([12])\s+100\b", lambda m: str(int(m.group(1)) * 100), text)
    text = re.sub(
        _KW_PREFIX + r"100(?:\s+and)?\s+([1-9]\d?)" + _NOT_UNIT,
        lambda m: m.group(1) + str(100 + int(m.group(2))),
        text,
        flags=flags,
    )
    # "1 20 8" -> 128
    text = re.sub(_KW_PREFIX + r"1\s+([2-9])0\s+([1-9])" + _NOT_UNIT, r"\g<1>1\2\3", text, flags=flags)
    # "1 30" -> 130, "1 18" -> 118
    text = re.sub(_KW_PREFIX + r"1\s+(1[0-9]|[2-9][0-9])" + _NOT_UNIT, r"\g<1>1\2", text, flags=flags)
    # "20 8" -> 28, "80 8" -> 88
    text = re.sub(_KW_PREFIX + r"([2-9])0\s+([1-9])" + _NOT_UNIT, r"\g<1>\2\3", text, flags=flags)
    return text


def normalize_transcript(text: str) -> str:
    """Normalize spoken clinical units and Tamil/Hindi/English number words and script."""
    norm = text.strip()

    # Normalize common Tamil & Hindi clinical terms (plus Tamil-script English transliterations)
    indic_phrase_map = {
        "நெஞ்சு வலி": "chest pain",
        "மார்பு வலி": "chest pain",
        "மூச்சு திணறல்": "shortness of breath",
        "மூச்சு விட கஷ்டம்": "shortness of breath",
        "மூச்சுவிட கஷ்டமா": "shortness of breath",
        "மூச்சு விட சிரமம்": "shortness of breath",
        "கஷ்டம்": "difficulty",
        "மயக்கம்": "unconscious",
        "வலிப்பு": "seizure",
        "விபத்து": "accident",
        "காய்ச்சல்": "fever",
        "வியர்வை": "heavy sweating",
        "ரத்த அழுத்தம்": "BP",
        "பிபி": "BP",
        "பி.பி": "BP",
        "ஆர்ஆர்": "RR",
        "எஸ்பிஓ": "SpO",
        "நாடி": "pulse",
        "பல்ஸ்": "pulse",
        "சர்க்கரை": "sugar",
        "ஆஸ்பிரின்": "aspirin",
        "நெபுலைசர்": "nebulizer",
        "சலைன்": "saline",
        "ஆக்ஸிஜன்": "oxygen",
        "இயர் ஓல்ட்": "year old",
        "வயது": "year old",
        "ஆண்": "male",
        "பெண்": "female",
        "ஃபீமேல்": "female",
        "ஃபைவ்": "5",
        "நிமிடம்": "minutes",
        "நிமிஷம்": "minutes",
        "மினிட்ஸில்": "minutes-la",
        "மினிட்ஸ்": "minutes",
        "மணி நேரம்": "hours",
        "ஹவர்ஸ்": "hours",
        "கொடுத்துட்டோம்": "given",
        "போட்டோம்": "given",
        "வந்துடுவோம்": "arriving",
        "வருவோம்": "arriving",
        "सीने में दर्द": "chest pain",
        "छाती में दर्द": "chest pain",
        "सांस लेने में तकलीफ": "shortness of breath",
        "सांस फूलना": "shortness of breath",
        "बेहोश नहीं": "conscious",
        "होश में": "conscious",
        "बेहोश": "unresponsive",
        "हाथ पैर": "arm and leg",
        "लकवा": "paralysis",
        "मुंह टेढ़ा": "facial droop",
        "बोल नहीं": "slurred speech",
        "पहले": "pehle",
        "से": "se",
        "में": "mein",
        "नहीं": "nahi",
        "दिया": "given",
        "चक्कर": "dizziness",
        "दौरा": "seizure",
        "दुर्घटना": "accident",
        "एक्सीडेंट": "accident",
        "बुखार": "fever",
        "पसीना": "heavy sweating",
        "बीपी": "BP",
        "पल्स": "pulse",
        "शुगर": "sugar",
        "साल": "year old",
        "पुरुष": "male",
        "मर्द": "male",
        "महिला": "female",
        "औरत": "female",
        "मिनट": "minutes",
    }
    # Single-pass longest-match substitution so substrings like "மேல்" never clobber "ஃபீமேல்"
    indic_pattern = re.compile(
        "|".join(re.escape(k) for k in sorted(indic_phrase_map.keys(), key=len, reverse=True))
    )
    norm = indic_pattern.sub(lambda m: f" {indic_phrase_map[m.group(0)]} ", norm)
    norm = re.sub(r"(?:^|\s)பை(?:\s|$)", " by ", norm)

    # Romanised Tamil / Hindi complaints, as speech-to-text writes them ("nenju vali", "nengivali",
    # "seene mein dard"). The Tamil-script and Devanagari forms are handled by indic_phrase_map.
    romanised_complaints = (
        # nenju vali, nengivali, nanjivali, nenju vaali, nenjvali, nenjivalli, nenjil vali
        (r"\bn[ae]n(?:j|g|ch)?(?:u|i|il|y)?\s*-?\s*va+[lz]+[iy]\b", "chest pain"),
        (r"\bmaarbu\s*-?\s*vali\b", "chest pain"),
        (r"\b(?:seene|sine|chhati|chati)\s+(?:mein|me|main)\s+dard\b", "chest pain"),
        (r"\bmoochu\s*(?:vida|vidave)?\s*(?:kashtam|kastam|sirammam)\b", "shortness of breath"),
        (r"\bsaans\s+(?:lene\s+mein\s+)?(?:takleef|taklif|phool)", "shortness of breath"),
    )
    for pattern, replacement in romanised_complaints:
        norm = re.sub(pattern, replacement, norm, flags=re.IGNORECASE)

    norm = re.sub(r"\b(?:not|no longer)\s+(?:unresponsive|unconscious)\b", "conscious", norm, flags=re.IGNORECASE)

    # Remove common speech fillers ("uh", "um")
    norm = re.sub(r"\b(?:uh|um|erm)\b", " ", norm, flags=re.IGNORECASE)

    # Replace standalone number words with digits
    def _word_sub(match: re.Match[str]) -> str:
        word = match.group(0).lower()
        return NUMBER_WORDS.get(word, match.group(0))

    pattern = r"(?<!\w)(" + "|".join(re.escape(k) for k in NUMBER_WORDS) + r")(?!\w)"
    norm = re.sub(pattern, _word_sub, norm, flags=re.IGNORECASE)

    # Whisper often writes a spoken "two" as "to": "70 to female" = 72, "BP 10 to by 68" = 102/68.
    # Only in those two shapes, so ordinary "to" ("referred to", "5 to 10 minutes") is untouched.
    norm = re.sub(
        r"\b([2-9])0\s+(?:to|two)\b(?=\s*-?\s*(?:year|years|yr|yrs|female|male|f\b|m\b))",
        r"\g<1>2", norm, flags=re.IGNORECASE,
    )
    norm = re.sub(r"\b((?:bp|blood pressure)\s*(?:is|of|:)?\s*)10\s+(?:to|two)\b(?=\s*(?:by|over|/))",
                  r"\g<1>102", norm, flags=re.IGNORECASE)

    # Join spoken multi-part numbers ("1 30" -> 130, "20 8" -> 28) ONLY right after a vital-sign
    # keyword, and never when the second number is followed by a unit such as minutes or litres.
    # Unscoped joining used to turn "SpO2 90 5 minutes" into "SpO2 95".
    norm = _join_vital_numbers(norm)

    # Fix Chrome SpeechRecognition "SpO2" glitches: "Spo 2S 94", "SPO 294", "SpO 280 8" -> "SpO2 88"
    norm = re.sub(r"\bspo\s*2([2-9])0\s+([1-9])\b" + _NOT_UNIT, r"SpO2 \1\2", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\bspo\s*2\s*s?\s*(\d{2,3})\b", r"SpO2 \1", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\bspo\s*2(\d{2})\b", r"SpO2 \1", norm, flags=re.IGNORECASE)
    norm = re.sub(r"\bspo2\s*(\d{2,3})\b", r"SpO2 \1", norm, flags=re.IGNORECASE)

    # Whisper often hears "IV" as "4": "4 saline", "4 access", "dextrose 4 start", "4 axes established"
    norm = re.sub(r"\b(?:axes|axis)\s+(?=established|secured|taken)", "access ", norm, flags=re.IGNORECASE)
    norm = re.sub(
        r"\b4\s+(?=(?:saline|ns|fluids?|access|line|cannula|drip|antibiotics?|dextrose|paracetamol)\b)",
        "IV ", norm, flags=re.IGNORECASE,
    )
    norm = re.sub(
        r"\b(dextrose|saline|fluids?|antibiotics?|paracetamol)\s+4\b" + _NOT_UNIT,
        r"\1 IV", norm, flags=re.IGNORECASE,
    )

    # Normalize "90 by 60" / "90 over 60" / "90 X 60" -> "90/60"
    norm = re.sub(r"\b(\d{2,3})\s*(?:by|over|x|×)\s*(\d{2,3})\b", r"\1/\2", norm, flags=re.IGNORECASE)
    # Normalize "sugar 250" -> "glucose 250"
    norm = re.sub(r"\bsugar\s*[:=]?\s*(\d{2,3})\b", r"glucose \1", norm, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", norm).strip()


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _build_user_prompt(
    normalized_transcript: str,
    question_id: Optional[str] = None,
    is_update: bool = False,
) -> str:
    context_lines = []
    if question_id == "confirm_vitals":
        context_lines.append(
            "Context: The vitals were just read back to the paramedic and this is their correction. "
            "Return ONLY the values they state now (e.g. 'pulse 128' -> hr 128, 'age 52' -> age 52); "
            "set every other field to null and lists to []."
        )
    elif question_id:
        context_lines.append(
            f"Context: This is a follow-up answer to question '{question_id}'. "
            "If the paramedic says 'no' or 'none' for allergies, return allergies: [\"none\"]. "
            "If answering AVPU, map alert->'A', confusion->'C', voice->'V', pain->'P', unresponsive->'U'."
        )
    if is_update:
        context_lines.append(
            "Context: This is an en-route update clip. Only populate fields and vitals mentioned in this update; set unmentioned fields to null."
        )
    prefix = "\n".join(context_lines)
    return f"{prefix}\nTranscript: \"{normalized_transcript}\"".strip()


async def _call_groq_llama(user_prompt: str, system_prompt: str = EXTRACTION_SYSTEM_PROMPT) -> str:
    settings = get_settings()
    if not settings.groq_api_key or settings.groq_api_key.startswith("gsk_your_"):
        raise ExtractionError("GROQ_API_KEY is not configured")

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    body = {
        "model": settings.groq_llm_model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        **({"reasoning_effort": "low"} if "gpt-oss" in settings.groq_llm_model else {}),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            usage.record("groq_llm", resp.headers, status=resp.status_code)
            raise ExtractionError(f"Groq Llama HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        usage.record("groq_llm", resp.headers, tokens=(payload.get("usage") or {}).get("total_tokens", 0))

    return payload["choices"][0]["message"]["content"]


async def _call_gemini_flash(user_prompt: str, system_prompt: str = EXTRACTION_SYSTEM_PROMPT) -> str:
    settings = get_settings()
    if not settings.gemini_api_key or settings.gemini_api_key.startswith("AIza_your_"):
        raise ExtractionError("GEMINI_API_KEY is not configured")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_llm_model}:generateContent"
    )
    headers = {"x-goog-api-key": settings.gemini_api_key}
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.status_code >= 400:
            usage.record("gemini_llm", resp.headers, status=resp.status_code)
            raise ExtractionError(f"Gemini Flash HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        usage.record("gemini_llm", resp.headers, tokens=(payload.get("usageMetadata") or {}).get("totalTokenCount", 0))

    return payload["candidates"][0]["content"]["parts"][0]["text"]


# Small local models write slower than cloud ones (~14 tokens/s on CPU), and most fields of a
# handover are empty, so ask for only the stated fields; the validator fills the rest with null.
OLLAMA_OUTPUT_HINT = (
    "Output compact JSON on one line. Include only keys whose values were stated in the transcript; "
    "omit null fields and empty lists. Use \"M\" / \"F\" for sex."
)


async def _call_ollama(
    user_prompt: str,
    system_prompt: str = EXTRACTION_SYSTEM_PROMPT,
    output_hint: str = OLLAMA_OUTPUT_HINT,
    max_tokens: int = 400,
) -> str:
    """Local LLM through Ollama's OpenAI-compatible chat endpoint (no API key)."""
    settings = get_settings()
    if not settings.local_llm_configured:
        raise ExtractionError("OLLAMA_BASE_URL is not configured")

    url = f"{settings.ollama_base_url.rstrip('/')}/v1/chat/completions"
    body = {
        "model": settings.ollama_model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{user_prompt}\n{output_hint}"},
        ],
    }

    async with httpx.AsyncClient(timeout=settings.ollama_timeout_sec) as client:
        resp = await client.post(url, json=body)
        if resp.status_code >= 400:
            raise ExtractionError(f"Ollama HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()

    return payload["choices"][0]["message"]["content"]


async def warm_up_local_llm() -> None:
    """Load the Ollama model and cache the system prompt at startup, so the first real
    handover does not pay ~5 s model load + ~13 s prompt reading. Errors are ignored."""
    if not get_settings().local_llm_configured:
        return
    try:
        await _call_ollama('Transcript: "58 year old male, chest pain, BP 90 by 60, pulse 120"')
    except Exception:
        pass


def _numeric_tokens_in_text(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def validate_and_sanitize_atmist(
    raw_data: dict[str, Any],
    normalized_transcript: Optional[str] = None,
) -> tuple[ATMIST, list[ExtractionFlag]]:
    """Validate LLM dict with Pydantic, apply sanity ranges, and verify numeric vitals against transcript."""
    flags: list[ExtractionFlag] = []
    data = dict(raw_data)
    vitals_dict = dict(data.get("vitals") or {})

    # Small local models sometimes write "male" / "female" or a single string instead of a list.
    # One bad field must not trigger schema recovery, which would drop every other field.
    sex = data.get("sex")
    if isinstance(sex, str):
        sex_map = {"m": "M", "male": "M", "man": "M", "f": "F", "female": "F", "woman": "F", "o": "O"}
        data["sex"] = sex_map.get(sex.strip().lower())
        if data["sex"] is None:
            flags.append(ExtractionFlag(field="sex", raw_value=sex, reason="Unrecognised sex - please confirm"))
    for list_field in ("injuries_findings", "treatments", "allergies"):
        if isinstance(data.get(list_field), str):
            data[list_field] = [data[list_field]]
    # Small models sometimes put vitals at the top level ({"avpu": "A", "sex": "M"})
    for v_name in Vitals.model_fields:
        if v_name in data and vitals_dict.get(v_name) is None:
            vitals_dict[v_name] = data.pop(v_name)

    # Check top-level numeric sanity ranges before Pydantic validation
    for field in ("age", "time_of_onset_min", "eta_min"):
        val = data.get(field)
        if val is not None:
            try:
                num = int(round(float(val)))
                lo, hi = SANITY_RANGES[field]
                if not (lo <= num <= hi):
                    flags.append(ExtractionFlag(field=field, raw_value=val, reason="Out of sanity range - please confirm"))
                    data[field] = None
                else:
                    data[field] = num
            except (TypeError, ValueError):
                flags.append(ExtractionFlag(field=field, raw_value=val, reason="Invalid numeric format - please confirm"))
                data[field] = None

    transcript_nums = _numeric_tokens_in_text(normalized_transcript) if normalized_transcript else None

    for v_field in ("sbp", "dbp", "hr", "rr", "spo2", "temp_c", "gcs", "glucose_mgdl"):
        val = vitals_dict.get(v_field)
        if val is None:
            continue
        try:
            num = float(val) if v_field == "temp_c" else int(round(float(val)))
        except (TypeError, ValueError):
            flags.append(ExtractionFlag(field=f"vitals.{v_field}", raw_value=val, reason="Invalid numeric format - please confirm"))
            vitals_dict[v_field] = None
            continue

        lo, hi = SANITY_RANGES[v_field]
        if not (lo <= num <= hi):
            flags.append(ExtractionFlag(field=f"vitals.{v_field}", raw_value=val, reason="Out of sanity range - please confirm"))
            vitals_dict[v_field] = None
            continue

        # Anti-hallucination check: digits must appear in transcript when transcript is supplied
        if transcript_nums is not None:
            str_num = str(num).rstrip("0").rstrip(".") if v_field == "temp_c" else str(num)
            # A temperature said in Fahrenheit ("temp 102") is stored in Celsius (38.9)
            said_in_f = v_field == "temp_c" and str(round(num * 9 / 5 + 32)) in transcript_nums
            if str_num not in transcript_nums and str(int(num)) not in transcript_nums and not said_in_f:
                flags.append(
                    ExtractionFlag(
                        field=f"vitals.{v_field}",
                        raw_value=num,
                        reason="Digits absent from transcript - please confirm",
                    )
                )
                vitals_dict[v_field] = None
                continue

        vitals_dict[v_field] = num

    if vitals_dict.get("avpu") is not None:
        avpu_norm = str(vitals_dict["avpu"]).strip().upper()[:1]
        if avpu_norm in {"A", "C", "V", "P", "U"}:
            vitals_dict["avpu"] = avpu_norm
        else:
            flags.append(ExtractionFlag(field="vitals.avpu", raw_value=vitals_dict["avpu"], reason="Invalid AVPU code"))
            vitals_dict["avpu"] = None

    data["vitals"] = vitals_dict
    if data.get("injuries_findings") is None:
        data["injuries_findings"] = []
    if data.get("treatments") is None:
        data["treatments"] = []

    try:
        atmist = ATMIST.model_validate(data)
    except ValidationError:
        # Recover by keeping valid vitals and dropping invalid top-level fields
        safe_vitals = Vitals.model_validate(
            {k: v for k, v in vitals_dict.items() if k in Vitals.model_fields}
        )
        atmist = ATMIST(vitals=safe_vitals)
        flags.append(ExtractionFlag(field="atmist", raw_value=raw_data, reason="Partial schema recovery"))

    return atmist, flags


# Follow-up answers are usually just the value ("24", "ten minutes", "voice"). The keyword regexes in
# _rule_based_fallback_parse need a label before each number, so for a follow-up answer the question
# that was asked supplies the label. Used only when no cloud LLM answered (the LLM gets the question
# in its prompt).
_NUMERIC_QUESTIONS = {"ask_rr", "ask_glucose", "ask_eta", "ask_onset"}
_AVPU_ANSWER_WORDS = {
    "alert": "A", "a": "A", "voice": "V", "verbal": "V", "v": "V", "pain": "P", "p": "P",
    "unresponsive": "U", "u": "U", "confused": "C", "c": "C",
}
_ALLERGY_FILLER_WORDS = {
    "yes", "yeah", "haan", "ok", "he", "she", "is", "has", "the", "patient", "allergic", "allergy",
    "allergies", "to", "drug", "a", "an",
}


def _join_answer_numbers(normalized: str, question_id: Optional[str]) -> str:
    """In a short answer to a number question, join a spoken number that number-word substitution
    split: "twenty four" -> "20 4" -> "24". Full handovers are untouched (_join_vital_numbers
    handles those, only after a vital keyword)."""
    if question_id not in _NUMERIC_QUESTIONS or len(normalized.split()) > 8:
        return normalized
    return re.sub(
        r"\b([2-9])0[\s-]+([1-9])\b",
        lambda m: str(int(m.group(1)) * 10 + int(m.group(2))),
        normalized,
    )


def _answer_minutes(lower: str) -> Optional[int]:
    """Minutes in a bare time answer: "10", "10 minutes", "1 hour", "half an hour"."""
    if re.search(r"\bhalf\s+(?:an?\s+)?hour\b", lower):
        return 30
    m = re.search(r"\b(\d{1,3})\s*(hours?|hrs?|h\b|min(?:ute)?s?)?", lower)
    if not m:
        return 60 if re.search(r"\ban\s+hour\b", lower) else None
    qty = int(m.group(1))
    return qty * 60 if (m.group(2) or "").startswith("h") else qty


def _rule_based_fallback_parse(normalized_transcript: str, question_id: Optional[str] = None) -> ATMIST:
    """General deterministic regex parser used when cloud LLMs are unavailable."""
    lower = normalized_transcript.lower()
    vitals = Vitals()

    # Blood pressure: "BP 120/80", "120/80", "bp 120 80"
    bp_match = (
        re.search(r"(?:bp|blood pressure)\s*(?:is|of|:|=|to)?\s*(\d{2,3})\s*(?:/|by|over|-)\s*(\d{2,3})", lower)
        or re.search(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b", lower)
    )
    if bp_match:
        vitals.sbp = int(bp_match.group(1))
        vitals.dbp = int(bp_match.group(2))

    # Heart rate / pulse
    hr_match = re.search(r"(?:pulse|heart\s*rate|hr)\s*(?:is|of|:|=|to)?\s*(\d{2,3})", lower)
    if hr_match:
        vitals.hr = int(hr_match.group(1))

    # SpO2 / oxygen saturation
    spo2_match = re.search(r"(?:spo2|sp\s*o2|saturation|oxygen\s*(?:level|sat)?|o2\s*sat)\s*(?:is|of|:|=|at)?\s*(\d{2,3})", lower)
    if spo2_match:
        vitals.spo2 = int(spo2_match.group(1))

    if any(p in lower for p in ("on oxygen", "on o2", "oxygen started", "o2 started", "nasal cannula", "mask oxygen")) or re.search(
        r"\b(?:oxygen|o2)\s+(?:given|diya|di|kuduth\w*|pott\w*)\b", lower
    ) or re.search(
        r"\b(?:oxygen|o2)\s*(?:at\s*)?\d{1,2}\s*(?:l\b|lpm|lit(?:er|re|ter)?s?\b)", lower
    ):
        vitals.on_oxygen = True
    elif "room air" in lower:
        vitals.on_oxygen = False

    # Respiratory rate
    rr_match = re.search(r"(?:rrs?|resp(?:iratory)?\s*rate|breathing\s*rate)\s*(?:is|of|:|=)?\s*(\d{1,2})", lower)
    if rr_match:
        vitals.rr = int(rr_match.group(1))

    # Temperature
    temp_match = re.search(r"(?:temp(?:erature)?)\s*(?:is|of|:|=)?\s*(\d{2,3}(?:\.\d)?)", lower)
    if temp_match:
        val = float(temp_match.group(1))
        # Convert Fahrenheit if spoken as e.g. 102 F
        if val > 45.0:
            val = round((val - 32.0) * 5.0 / 9.0, 1)
        vitals.temp_c = val

    # Glucose / sugar
    glu_match = re.search(r"(?:glucose|sugar|rbs|blood\s*sugar)\s*(?:is|of|:|=)?\s*(\d{2,3})", lower)
    if glu_match:
        vitals.glucose_mgdl = int(glu_match.group(1))

    # GCS
    gcs_match = re.search(r"\bgcs\s*(?:is|of|:|=)?\s*(\d{1,2})\b", lower)
    if gcs_match:
        vitals.gcs = int(gcs_match.group(1))

    # Age & Sex (supports "48-year-old male" AND "60 female" / "25 M")
    age_matches = list(re.finditer(r"\b(\d{1,3})\s*(?:-?\s*year(?:\s*-?\s*old)?|\s*yrs?\b|\s*yo\b|\s*y/o\b)", lower)) + list(
        re.finditer(r"\b(\d{1,3})\s+(?:male|female|man|woman|lady|boy|girl|m|f)\b", lower)
    )
    age_match = max(age_matches, key=lambda m: m.start()) if age_matches else None
    age = int(age_match.group(1)) if age_match else None
    sex = None
    if re.search(r"\b(female|woman|lady|girl|mother|aunty|she|f)\b", lower):
        sex = "F"
    elif re.search(r"\b(male|man|boy|gentleman|father|uncle|he|m)\b", lower):
        sex = "M"

    # Onset & ETA (supports "2 hours-aa irukku", "5 minutes-la vandhuduvom", "reach by 7 minutes")
    eta_match = (
        re.search(r"(?:eta|arriving in|reach(?:ed|ing)?(?:\s+the\s+hospital)?\s+(?:in|by))\s*(?:is|of|:|=)?\s*(\d{1,3})\s*min", lower)
        or re.search(r"(\d{1,3})\s*(?:min(?:ute)?s?|nimisham)[\s-]*(?:la|mein)\b", lower)
    )
    eta_min = int(eta_match.group(1)) if eta_match else None

    onset_match = (
        re.search(r"(?:since|for|onset)\s*(\d{1,3})\s*(min(?:ute)?s?|hours?|hrs?)", lower)
        or re.search(r"(\d{1,3})\s*(min(?:ute)?s?|hours?|hrs?)(?:[\s-]*(?:aa|ago|se|back|munnadi|munadi|munnaadi|pehle|pahle)\b|\s*prolong)", lower)
    )
    onset_min = None
    if onset_match:
        qty = int(onset_match.group(1))
        unit = onset_match.group(2)
        onset_min = qty * 60 if unit.startswith(("hour", "hr")) else qty

    # AVPU (check explicit pain/voice responses before generic "behosh")
    if any(w in lower for w in ("responds to pain", "only to pain", "painful", "pain pe respond", "avpu pain")):
        vitals.avpu = "P"
    elif any(w in lower for w in ("responds to voice", "only to voice", "drowsy", "avpu voice")):
        vitals.avpu = "V"
    elif any(w in lower for w in ("unresponsive", "not responding", "coma", "unconscious")) or re.search(r"\bbehosh\b", lower):
        vitals.avpu = "U"
    elif any(w in lower for w in ("confused", "disoriented")):
        vitals.avpu = "C"
    elif question_id == "ask_avpu" or any(w in lower for w in ("alert", "conscious", "talking", "oriented", "hosh")):
        if any(w in lower for w in ("alert", "conscious", "talking", "oriented", "hosh", "yes")):
            vitals.avpu = "A"

    # Allergies
    allergies = None
    unknown_answer = re.search(r"\b(?:don'?t\s+know|not\s+sure|unknown|not\s+known)\b", lower)
    if re.search(r"\b(?:no|none|nil|illai|nahi)\s*(?:known\s*)?(?:drug\s*)?allerg", lower) or re.search(
        r"\ballerg\w*\s+(?:nahi|nahin|illai|none|nil)\b", lower
    ) or (
        question_id == "ask_allergies"
        and not unknown_answer
        and re.search(r"\b(?:no|none|nil|nkda|illai|nahi|nothing)\b", lower)
    ):
        allergies = ["none"]
    elif m_allergy := re.search(r"allergic\s+to\s+([a-z0-9\s]+?)(?:,|and|$)", lower):
        allergies = [m_allergy.group(1).strip()]

    # Complaint / Mechanism detection (word-boundary safe)
    complaint_catalog = [
        ("chest pain", ("chest pain", "chest tightness", "seene mein dard", "angina", "heart attack")),
        ("suspected stroke", ("stroke", "slurred speech", "facial droop", "face droop", "one side weakness", "left side weakness",
                              "right side weakness", "paralysis", "left side", "right side", "one side", "arm and leg", "haath pair",
                              "hath pair", "lakwa", "munh tedha")),
        ("road traffic accident trauma", ("accident", "rta", "crash", "collision", "motorcycle", "hit by", "bike slip", "bike skid",
                                          "slipped from bike", "fell from bike", "two wheeler", "two-wheeler")),
        ("shortness of breath", ("shortness of breath", "breathing difficulty", "breathless", "asthma", "wheezing", "saans", "moochu", "mochu")),
        ("seizure", ("seizure", "fits", "convulsion", "epilepsy")),
        ("head injury", ("head injury", "hit head")),
        ("abdominal pain", ("abdominal pain", "stomach pain", "pet mein dard")),
        ("high fever", ("fever", "pyrexia")),
        ("minor sprain / cut", ("sprain", "minor cut", "abrasion", "allergic rash")),
        ("fracture / fall", ("fracture", "broken bone", "fall from", "fell down")),
        ("poisoning / overdose", ("overdose", "poison")),
        ("bleeding / laceration", ("bleeding", "hemorrhage", "laceration")),
    ]
    complaint = None
    for label, keywords in complaint_catalog:
        if any(re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", lower) for kw in keywords):
            complaint = label
            break
    # No recognised complaint: leave it empty ("Not stated" on the ER board; triage stays at a
    # provisional ESI 3) instead of pasting the transcript, which is shown separately anyway.

    finding_terms = [
        "heavy sweating", "sweating", "diaphoresis", "slurred speech", "facial droop",
        "vomiting", "dizziness", "bleeding", "wheezing", "swelling", "deformity", "weakness", "fracture",
    ]
    findings = [f for f in finding_terms if re.search(r"(?<!\w)" + re.escape(f) + r"(?!\w)", lower)]

    treatment_terms = [
        ("aspirin", ("aspirin",)),
        ("IV saline", ("saline", "iv fluids", "normal saline", "ns", "iv access")),
        ("oxygen", ("oxygen", "o2")),
        ("nebulizer", ("nebulizer", "nebulization")),
        ("nitroglycerin", ("nitroglycerin", "ntg", "sorbitrate")),
        ("dextrose IV", ("dextrose", "d50", "glucose iv")),
        ("splint", ("splint",)),
        ("CPR", ("cpr", "compressions")),
        ("paracetamol", ("paracetamol", "acetaminophen")),
    ]
    treatments = [
        label
        for label, kws in treatment_terms
        if any(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", lower) for k in kws)
    ]
    # A drug named as an allergy was not given: "allergic to paracetamol" or the answer
    # "paracetamol" to the allergy question must never show up as a treatment.
    if question_id == "ask_allergies":
        treatments = []
    elif allergies and allergies != ["none"]:
        allergy_text = " ".join(allergies).lower()
        treatments = [t for t in treatments if t.lower() not in allergy_text]

    if question_id:
        words = re.findall(r"[a-z]+", lower)
        number = re.search(r"\b(\d{1,3})\b", lower)
        if question_id == "ask_rr" and vitals.rr is None and number:
            vitals.rr = int(number.group(1))
        elif question_id == "ask_glucose" and vitals.glucose_mgdl is None and number:
            vitals.glucose_mgdl = int(number.group(1))
        elif question_id == "ask_eta" and eta_min is None:
            eta_min = _answer_minutes(lower)
        elif question_id == "ask_onset" and onset_min is None:
            onset_min = _answer_minutes(lower)
        elif question_id == "ask_avpu" and vitals.avpu is None and len(words) <= 4:
            vitals.avpu = next((_AVPU_ANSWER_WORDS[w] for w in words if w in _AVPU_ANSWER_WORDS), None)
        elif question_id == "ask_allergies" and allergies is None and words:
            if unknown_answer:
                allergies = ["unknown"]
            else:
                named = [w for w in words if w not in _ALLERGY_FILLER_WORDS]
                if named and len(named) <= 4:
                    allergies = [" ".join(named)]
                elif not named and {"yes", "yeah", "haan"} & set(words):
                    allergies = ["yes - drug not specified"]

    lang = "ta-en" if any(w in lower for w in ("irukku", "kuduthutom", "vandhuduvom", "illai", "moochu")) else (
        "hi-en" if any(w in lower for w in ("hai", "nahi", "pahunch", "dard", "saans")) else "en"
    )

    return ATMIST(
        age=age,
        sex=sex,  # type: ignore[arg-type]
        time_of_onset_min=onset_min,
        mechanism_or_complaint=complaint,
        injuries_findings=findings,
        vitals=vitals,
        treatments=treatments,
        allergies=allergies,
        eta_min=eta_min,
        language_detected=lang,
    )


_AVPU_EXPLICIT = re.compile(r"\bavpu\s*(?:is|=|:)?\s*(alert|a|voice|v|pain|p|unresponsive|u|confused|c)\b", re.IGNORECASE)
_AVPU_PATTERNS: tuple[tuple[str, str], ...] = (
    ("P", r"\b(?:respond(?:s|ing)?\s+(?:only\s+)?to\s+pain|pain\s+(?:pe|par|ku)\s+respond)"),
    ("V", r"\b(?:respond(?:s|ing)?\s+(?:only\s+)?to\s+voice|voice\s+(?:pe|par|ku)\s+respond)"),
    ("U", r"\b(?:unresponsive|not\s+responding|no\s+response|behosh\s+hai)\b"),
    ("C", r"\b(?:confused|confusion|disoriented)\b"),
    ("A", r"(?<!not )(?<!lab )(?<!team )(?<!stroke )(?<!pre-)(?<!pre )\balert\b"),
)
_AVPU_WORDS = {"alert": "A", "voice": "V", "pain": "P", "unresponsive": "U", "confused": "C"}


def avpu_from_transcript(normalized_transcript: str) -> Optional[str]:
    """Consciousness level stated in plain words, used only when the model left AVPU empty.
    Deterministic keywords, so the result is the same on every run and visible in the transcript."""
    m = _AVPU_EXPLICIT.search(normalized_transcript)
    if m:
        word = m.group(1).lower()
        return _AVPU_WORDS.get(word, word.upper())
    for code, pattern in _AVPU_PATTERNS:
        if re.search(pattern, normalized_transcript, flags=re.IGNORECASE):
            return code
    return None


def _fill_missing_avpu(atmist: ATMIST, normalized: str) -> ATMIST:
    if atmist.vitals.avpu is None:
        code = avpu_from_transcript(normalized)
        if code:
            atmist.vitals.avpu = code  # type: ignore[assignment]
    return atmist


# The one field each follow-up question asks for: (inside vitals?, field name)
_QUESTION_FIELDS: dict[str, tuple[bool, str]] = {
    "ask_avpu": (True, "avpu"),
    "ask_rr": (True, "rr"),
    "ask_glucose": (True, "glucose_mgdl"),
    "ask_eta": (False, "eta_min"),
    "ask_onset": (False, "time_of_onset_min"),
    "ask_allergies": (False, "allergies"),
}


def _fill_asked_field(atmist: ATMIST, normalized: str, question_id: Optional[str]) -> ATMIST:
    """A follow-up answer is about one field. If the model left that field empty (small local
    models often return {} for a one-word answer like "Alert"), use the deterministic
    question-aware parser on the same answer, validated the same way."""
    target = _QUESTION_FIELDS.get(question_id or "")
    if not target:
        return atmist
    in_vitals, field = target
    holder = atmist.vitals if in_vitals else atmist
    if getattr(holder, field) is not None:
        return atmist
    parsed = _rule_based_fallback_parse(normalized, question_id=question_id)
    checked, _ = validate_and_sanitize_atmist(parsed.model_dump(), normalized)
    value = getattr(checked.vitals if in_vitals else checked, field)
    if value is not None:
        setattr(holder, field, value)
    return atmist


def _answer_only(model_atmist: ATMIST, normalized: str, question_id: Optional[str]) -> ATMIST:
    """For a follow-up answer handled by the small local model, take only the asked field from
    the model. Every other field comes from the deterministic parser, which only reads what was
    said: given the answer "24" to the breathing-rate question, qwen2.5:3b returned
    {"age": 24, "allergies": ["none"]}, and the invented "no allergies" must never reach the ER."""
    target = _QUESTION_FIELDS.get(question_id or "")
    if not target:
        return model_atmist
    in_vitals, field = target
    parsed = _rule_based_fallback_parse(normalized, question_id=question_id)
    grounded, _ = validate_and_sanitize_atmist(parsed.model_dump(), normalized)
    model_value = getattr(model_atmist.vitals if in_vitals else model_atmist, field)
    if model_value is not None:
        setattr(grounded.vitals if in_vitals else grounded, field, model_value)
    return grounded


def _describe(exc: Exception) -> str:
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


async def extract_atmist(
    transcript: str,
    question_id: Optional[str] = None,
    is_update: bool = False,
) -> ExtractionOutcome:
    """Extract & validate ATMIST JSON from transcript using Groq Llama -> Gemini Flash failover."""
    settings = get_settings()
    normalized = _join_answer_numbers(normalize_transcript(transcript), question_id)
    user_prompt = _build_user_prompt(normalized, question_id=question_id, is_update=is_update)

    raw_output: Optional[str] = None
    provider = ""
    errors: list[str] = []

    # Primary: Groq with 1 retry for malformed JSON only. A timeout or HTTP error goes straight to
    # Gemini, so a slow provider never costs two full timeouts.
    for attempt in range(2):
        try:
            candidate = await _call_groq_llama(user_prompt)
        except Exception as exc:
            errors.append(f"groq attempt {attempt + 1}: {_describe(exc)}")
            break
        try:
            parsed = json.loads(_strip_json_fences(candidate))
            atmist, flags = validate_and_sanitize_atmist(parsed, normalized)
            atmist = _fill_asked_field(_fill_missing_avpu(atmist, normalized), normalized, question_id)
            return ExtractionOutcome(
                atmist=atmist,
                raw_llm_output=candidate,
                provider=f"groq:{settings.groq_llm_model} (attempt {attempt + 1})",
                flags=flags,
                normalized_transcript=normalized,
            )
        except Exception as exc:
            errors.append(f"groq attempt {attempt + 1}: {_describe(exc)}")

    # Failover: Gemini Flash
    try:
        raw_output = await _call_gemini_flash(user_prompt)
        parsed = json.loads(_strip_json_fences(raw_output))
        atmist, flags = validate_and_sanitize_atmist(parsed, normalized)
        atmist = _fill_asked_field(_fill_missing_avpu(atmist, normalized), normalized, question_id)
        return ExtractionOutcome(
            atmist=atmist,
            raw_llm_output=raw_output,
            provider="gemini-flash",
            flags=flags,
            normalized_transcript=normalized,
        )
    except Exception as exc:
        errors.append(f"gemini: {_describe(exc)}")

    # Local: Ollama (only when OLLAMA_BASE_URL is set, e.g. docker-compose.local-ai.yml)
    if settings.local_llm_configured:
        try:
            raw_output = await _call_ollama(user_prompt)
            parsed = json.loads(_strip_json_fences(raw_output))
            atmist, flags = validate_and_sanitize_atmist(parsed, normalized)
            atmist = _answer_only(atmist, normalized, question_id)
            atmist = _fill_asked_field(_fill_missing_avpu(atmist, normalized), normalized, question_id)
            return ExtractionOutcome(
                atmist=atmist,
                raw_llm_output=raw_output,
                provider=f"ollama:{settings.ollama_model}",
                flags=flags,
                normalized_transcript=normalized,
            )
        except Exception as exc:
            errors.append(f"ollama: {_describe(exc)}")

    if settings.mock_ai_fallback:
        atmist = _rule_based_fallback_parse(normalized, question_id=question_id)
        atmist, flags = validate_and_sanitize_atmist(atmist.model_dump(), normalized)
        return ExtractionOutcome(
            atmist=atmist,
            raw_llm_output=atmist.model_dump_json(),
            provider="mock-rule-fallback",
            flags=flags,
            normalized_transcript=normalized,
        )

    raise ExtractionError("; ".join(errors))

