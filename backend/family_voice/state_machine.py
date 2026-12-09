from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

SEVEN_CATEGORIES = (
    "fever",
    "diabetes",
    "cough_and_cold",
    "skin_allergies",
    "eye_problems",
    "cancer",
    "headache",
)

REPEAT_REQUEST_TEXT = "Sorry, I didn't hear that clearly. Could you say it once more?"

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "fever": ["fever", "temperature", "body feels hot", "body is hot", "chills", "jwaram"],
    "diabetes": ["diabetes", "diabetic", "sugar", "blood sugar", "glucose", "insulin", "fasting"],
    "cough_and_cold": ["cough", "cold", "runny nose", "blocked nose", "sneezing", "sore throat", "phlegm", "jalubu", "daggu"],
    "skin_allergies": ["skin", "allergy", "allergies", "rash", "itch", "itching", "hives", "redness", "eczema"],
    "eye_problems": ["eye", "eyes", "red eye", "watering", "blurred vision", "vision", "eye pain", "discharge"],
    "cancer": ["cancer", "chemotherapy", "chemo", "radiation", "oncology", "tumor", "tumour"],
    "headache": ["headache", "head ache", "migraine", "head is hurting", "head pain", "thala noppi"],
}

CATEGORY_SLOTS: dict[str, list[str]] = {
    "fever": ["temperature", "duration", "other_symptoms"],
    "diabetes": ["reading", "timing", "other_symptoms"],
    "cough_and_cold": ["duration", "fever_present", "breathing"],
    "skin_allergies": ["location", "duration", "triggers"],
    "eye_problems": ["which_eye", "vision_or_pain", "duration"],
    "cancer": ["user_goal"],
    "headache": ["severity_onset", "duration", "other_symptoms"],
    "general": ["duration", "other_symptoms"],
}

SLOT_QUESTIONS: dict[tuple[str, str], str] = {
    ("fever", "temperature"): "Do you know your temperature right now?",
    ("fever", "duration"): "How long have you had this fever?",
    ("fever", "other_symptoms"): "Are you having any other symptoms like cough, body pain, or vomiting?",
    ("diabetes", "reading"): "What is your latest blood sugar reading?",
    ("diabetes", "timing"): "Was that reading taken fasting or after food?",
    ("diabetes", "other_symptoms"): "Are you feeling any symptoms like dizziness, sweating, or unusual thirst?",
    ("cough_and_cold", "duration"): "How many days have you had this cough or cold?",
    ("cough_and_cold", "fever_present"): "Do you also have a fever?",
    ("cough_and_cold", "breathing"): "Is your breathing comfortable right now?",
    ("skin_allergies", "location"): "Which part of your body has the rash or itching?",
    ("skin_allergies", "duration"): "When did you first notice this skin change?",
    ("skin_allergies", "triggers"): "Did you use any new soap, cream, or eat anything unusual recently?",
    ("eye_problems", "which_eye"): "Is this affecting one eye or both eyes?",
    ("eye_problems", "vision_or_pain"): "Is your vision clear, and do you have any eye pain?",
    ("eye_problems", "duration"): "How long have your eyes been bothering you?",
    ("cancer", "user_goal"): "Would you like simple food suggestions, general treatment information, or questions to ask your cancer doctor?",
    ("headache", "severity_onset"): "Did the headache start gradually, and is it mild or strong?",
    ("headache", "duration"): "How long has your head been hurting?",
    ("headache", "other_symptoms"): "Do you have any other signs like nausea, fever, or sensitivity to light?",
    ("general", "duration"): "How long have you been feeling this way?",
    ("general", "other_symptoms"): "Are you noticing any other symptoms along with this?",
}

_PHONETIC_FIXES = [
    (r"\bw[ea]st(?:er|ar|a)?\s*day\b", "yesterday"),
    (r"\bf[ie]+v(?:ar|er|re|ur)\b", "fever"),
    (r"\bshug(?:ar|er)\b", "sugar"),
    (r"\bhead\s*ach(?:e|es)?\b", "headache"),
]

_VOCAB = [
    "fever", "temperature", "yesterday", "today", "morning", "night",
    "cough", "cold", "throat", "sneezing", "blocked", "nose",
    "diabetes", "sugar", "fasting", "insulin", "skin", "allergy",
    "rash", "itching", "eye", "eyes", "vision", "blurred",
    "cancer", "chemotherapy", "radiation", "headache", "migraine",
]

_GREETING_RE = re.compile(r"^(hi+|hello+|hey+|helo|hai|namaste|good (morning|afternoon|evening))\W*$", re.I)
_FOOD_RE = re.compile(r"\b(food|eat|eating|diet|meal|meals|breakfast|lunch|dinner|snack|fruit|fruits)\b", re.I)
_EMOTION_RE = re.compile(r"\b(scared|worried|afraid|anxious|stressed|sad|overwhelmed|crying)\b", re.I)
_UNKNOWN_RE = re.compile(r"\b(don'?t know|not sure|no idea|didn'?t check|haven'?t checked|none|no)\b", re.I)
_TEMP_RE = re.compile(r"\b(9[5-9]|10[0-7]|3[5-9]|4[0-2])(?:\.\d+)?\s*(?:°?\s*([fc])\b|fahrenheit|celsius)?", re.I)
_SUGAR_RE = re.compile(r"\b(\d{2,3})\s*(?:mg/dl)?\b", re.I)
_DURATION_RE = re.compile(
    r"\b(since (?:yesterday|today|morning|this morning|last night|\w+)|yesterday|today|this morning|last night|\d+\s*(?:hour|hours|day|days|week|weeks))\b",
    re.I,
)


def normalize_spoken_text(raw_text: str) -> tuple[str, bool, bool]:
    t = (raw_text or "").strip()
    for pat, rep in _PHONETIC_FIXES:
        t = re.sub(pat, rep, t, flags=re.I)

    out: list[str] = []
    for tok in t.split():
        core = re.sub(r"[^\w]", "", tok.lower())
        if len(core) >= 5 and not core.isdigit() and core not in _VOCAB:
            m = difflib.get_close_matches(core, _VOCAB, n=1, cutoff=0.84)
            if m:
                tok = re.sub(re.escape(core), m[0], tok, flags=re.I)
        out.append(tok)

    clean = re.sub(r"\s{2,}", " ", " ".join(out)).strip()
    low = clean.lower().strip(" .!?,")
    unclear = len(low) < 2 or low in {"you", "thank you", "thank you for watching", "mbc"}
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", clean)
    needs_num_confirm = bool(nums) and len(clean.split()) <= 4
    return clean, unclear, needs_num_confirm


@dataclass
class DialogState:
    session_id: str
    user_id: str
    user_name: str | None = None
    topic: str | None = None
    language: str = "simple English"
    facts: dict[str, Any] = field(default_factory=dict)
    questions_already_asked: list[str] = field(default_factory=list)
    advice_already_given: list[str] = field(default_factory=list)
    food_already_suggested: list[str] = field(default_factory=list)
    warning_signs: list[str] = field(default_factory=list)
    last_user_intent: str = ""
    next_action: str = "ask"
    pending_slot: str | None = None
    consecutive_questions: int = 0
    greeted: bool = False
    first_audio_done: bool = False
    question_to_ask: str = ""
    number_confirm_prefix: str = ""

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "user_name": self.user_name,
            "topic": self.topic,
            "language": self.language,
            "facts": self.facts,
            "questions_already_asked": self.questions_already_asked,
            "advice_already_given": self.advice_already_given,
            "food_already_suggested": self.food_already_suggested,
            "warning_signs": self.warning_signs,
            "last_user_intent": self.last_user_intent,
            "next_action": self.next_action,
        }


_STATES: dict[str, DialogState] = {}


def get_state(session_id: str, user_id: str, user_name: str = "", language: str = "simple English") -> DialogState:
    st = _STATES.get(session_id)
    if st is None:
        st = DialogState(session_id=session_id, user_id=user_id)
        _STATES[session_id] = st
    if user_name.strip():
        st.user_name = user_name.strip().split()[0].title()
    if language.strip():
        st.language = language.strip()
    return st


def clear_state(session_id: str) -> None:
    _STATES.pop(session_id, None)


def detect_topic(text: str) -> str | None:
    low = text.lower()
    for cat in SEVEN_CATEGORIES:
        if any(re.search(r"\b" + re.escape(k) + r"\b", low) for k in CATEGORY_KEYWORDS[cat]):
            return cat
    return None


def advance_state(raw_text: str, st: DialogState, is_emergency: bool, warning_signs: list[str]) -> str:
    clean, unclear, needs_num_confirm = normalize_spoken_text(raw_text)
    st.question_to_ask = ""
    st.number_confirm_prefix = ""

    if is_emergency:
        st.warning_signs = list(warning_signs)
        st.last_user_intent = "emergency"
        st.next_action = "emergency"
        st.pending_slot = None
        return clean

    if unclear:
        st.last_user_intent = "unclear_speech"
        st.next_action = "repeat_please"
        return clean

    if _GREETING_RE.match(clean):
        st.last_user_intent = "greeting"
        st.next_action = "greet"
        return clean

    new_topic = detect_topic(clean)
    if new_topic and new_topic != st.topic:
        st.topic = new_topic
        st.facts = {}
        st.questions_already_asked = []
        st.advice_already_given = []
        st.food_already_suggested = []
        st.pending_slot = None
        st.consecutive_questions = 0
    elif st.topic is None:
        st.topic = "general"

    low = clean.lower()
    if m := _DURATION_RE.search(clean):
        st.facts["duration"] = m.group(1).lower()
    if st.topic == "fever" and (m := _TEMP_RE.search(clean)):
        val = m.group(1)
        unit = (m.group(2) or ("C" if float(val) <= 45.0 else "F")).upper()
        st.facts["temperature"] = val
        st.facts["unit"] = unit
    if st.topic == "diabetes":
        if m := _SUGAR_RE.search(clean):
            num = int(m.group(1))
            if 30 <= num <= 700:
                st.facts["reading"] = str(num)
                st.facts["unit"] = "mg/dL"
        if "fasting" in low:
            st.facts["timing"] = "fasting"
        elif any(w in low for w in ("after food", "after eating", "post meal")):
            st.facts["timing"] = "after food"

    if st.pending_slot and st.pending_slot not in st.facts:
        if _UNKNOWN_RE.search(clean):
            st.facts[st.pending_slot] = "none / unknown"
        elif len(clean.split()) <= 12:
            st.facts[st.pending_slot] = clean.strip(" .")

    if needs_num_confirm and st.pending_slot in ("temperature", "reading"):
        val = st.facts.get(st.pending_slot, clean)
        unit = st.facts.get("unit", "")
        st.number_confirm_prefix = f"Okay, {val} {unit}. Is that right?".replace(" .", ".")

    if _FOOD_RE.search(clean) or _EMOTION_RE.search(clean):
        st.last_user_intent = "asks_for_food" if _FOOD_RE.search(clean) else "emotional_support"
        st.pending_slot = None
        st.consecutive_questions = 0
        st.next_action = "answer_directly"
        return clean

    st.last_user_intent = "shares_symptom"
    req_slots = CATEGORY_SLOTS.get(st.topic, ["duration", "other_symptoms"])
    missing = next((s for s in req_slots if s not in st.facts and s not in st.questions_already_asked), None)

    if missing and st.consecutive_questions < 3:
        st.pending_slot = missing
        st.questions_already_asked.append(missing)
        st.consecutive_questions += 1
        st.next_action = "ask"
        st.question_to_ask = SLOT_QUESTIONS.get((st.topic, missing), "Can you tell me a little more about how you feel?")
    else:
        st.pending_slot = None
        st.consecutive_questions = 0
        st.next_action = "answer_directly"

    return clean
