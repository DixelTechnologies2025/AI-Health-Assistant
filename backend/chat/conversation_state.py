# conversation_state.py - Structured, disease-agnostic consultation state.
#
# Design:
#  * One Complaint record per problem (fever, headache, ...) with its own duration/severity/location.
#    Multiple complaints live side by side; adding one never wipes another.
#  * Existing conditions, medicines and allergies are stored separately from complaints, so
#    "I have diabetes too" or "I have a kidney problem" never hijacks the topic.
#  * Slots are filled by TYPED parsers: an answer only fills the slot it is valid for
#    (102F can only be a temperature; 7/10 can only be severity). If an answer cannot be
#    parsed, the question is repeated once politely, then skipped - never guessed.
#  * Which questions are asked comes from the registry (DiseaseCategory.intake_slots).
#    A new disease document needs no code here.

from __future__ import annotations

import re

def _fix_asr_typos(text: str) -> str:
    t = text
    for bad, good in (
        ("yestraday", "yesterday"),
        ("yesatraday", "yesterday"),
        ("yestrday", "yesterday"),
        ("yesanksa", "yes"),
        ("fiware", "fever"),
    ):
        t = t.replace(bad, good).replace(bad.capitalize(), good.capitalize())
    return t

_VALID_ONSET_RE = re.compile(r"\b(?:today|yesterday|yestraday|yesatraday|tonight|last\s+night|this\s+morning|this\s+evening|this\s+afternoon|morning|evening|afternoon|night|just\s+now|now|since|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an|few|couple(?:\s+of)?)\s*(?:day|days|night|nights|hr|hrs|hour|hours|week|weeks|month|months)(?:\s+ago)?)\b", re.I)
_FUTURE_ONSET_RE = re.compile(r"\b(?:tomorrow|tommorow|tomorow|tommrow|next\s+day|next\s+week|later)\b", re.I)

def is_valid_onset_answer(text: str) -> tuple[bool, str]:
    t = _fix_asr_typos((text or "").strip())
    if _FUTURE_ONSET_RE.search(t):
        return False, "That sounds like a future time. When did the symptoms actually start — for example today, yesterday, or this morning?"
    if _VALID_ONSET_RE.search(t):
        return True, t
    return False, "I didn't catch when it started. Could you tell me if it began today, yesterday, this morning, or a few days ago?"


import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock

from backend.chat.disease_registry import DISEASE_CATEGORIES, detect_categories
from backend.chat.nutrition import get_patient_restrictions, patient_safety_notes

MAX_STATES = 500
STATE_TTL_SECONDS = 24 * 3600
MAX_COMPLAINT_QUESTIONS = 7
MAX_ATTEMPTS = 2
MAX_COMPLAINTS = 4


# ==========================================================
# TEXT NORMALISATION (spelling / Telugu-influenced English)
# ==========================================================

_PHRASE_FIXES: dict[str, str] = {
    "yestraday": "yesterday", "yestrday": "yesterday", "yestarday": "yesterday",
    "yesterdy": "yesterday", "ystrday": "yesterday", "yesterday's": "yesterday",
    "todai": "today", "tody": "today", "mornng": "morning", "mrng": "morning", "nite": "night",
    "dys": "days", "hrs": "hours", "wk": "week", "wks": "weeks",
    "temprature": "temperature", "tempature": "temperature", "temparature": "temperature",
    "fevr": "fever", "fiver": "fever", "faver": "fever", "feaver": "fever",
    "fyvar": "fever", "fývar": "fever", "fevar": "fever", "feever": "fever",
    "hedache": "headache", "headche": "headache", "headach": "headache", "headachee": "headache", "heddek": "headache",
    "kaff": "cough", "kaf": "cough",
    "weekness": "weakness", "weaknes": "weakness",
    "bdy pain": "body pain", "bodypain": "body pain", "body ache": "body pain",
    "bodyache": "body pain", "body pains": "body pain",
    "diabets": "diabetes", "diabetis": "diabetes", "diabeties": "diabetes",
    "allegries": "allergies", "itchng": "itching", "acitidy": "acidity", "gastrik": "gastric",
    "vomting": "vomiting", "vomitings": "vomiting", "loose motions": "diarrhea",
    "giddiness": "dizziness", "head reeling": "dizziness",
    "stomak": "stomach", "stomac": "stomach", "stomuck": "stomach",
    "kideny": "kidney", "kidny": "kidney", "kidnee": "kidney",
    "backside": "back of head", "back side": "back of head",
    "front side": "forehead", "one side only": "one side",
    "full cold": "severe cold", "full fever": "high fever", "full cough": "severe cough",
    "too much pain": "severe pain", "very much pain": "severe pain", "full pain": "severe pain",
    "little pain": "mild pain", "little bit": "mild", "koncham": "mild", "chala": "severe",
    "from yesterday": "since yesterday", "from morning": "since this morning",
    "from night": "since last night", "since morning": "since this morning",
    "stomach burning": "heartburn", "chest burning": "heartburn",
    "throat pain": "sore throat", "eyes burning": "burning eyes",
    "eye paining": "eye pain", "head paining": "headache", "stomach paining": "stomach pain",
}
_PHRASE_RE = [
    (re.compile(rf"(?<![a-z]){re.escape(k)}(?![a-z])"), v)
    for k, v in sorted(_PHRASE_FIXES.items(), key=lambda kv: -len(kv[0]))
]


def normalize_patient_text(text: str) -> str:
    s = " " + text.lower().replace("’", "'").strip() + " "
    for pattern, repl in _PHRASE_RE:
        s = pattern.sub(repl, s)
    return " ".join(s.split())


_NEG_WORDS = {"no", "not", "never", "without", "dont", "don't", "nope", "nahi", "ledu", "ledhu"}
_BREAKERS = {"but", "and", "however", "although", "though", "yet", "also", "or"}


def _negated_before(text: str, start: int) -> bool:
    words = re.findall(r"[a-z']+|[,.;:!?]", text[:start])
    window: list[str] = []
    for w in reversed(words):
        if w in {",", ".", ";", ":", "!", "?"} or w in _BREAKERS:
            break
        window.append(w)
        if len(window) == 3:
            break
    return any(w in _NEG_WORDS for w in window)


_NEG_MASK = re.compile(r"\b(?:no|not|without|never|nope)\s+(?:any\s+|a\s+|much\s+)?[a-z']+(?:\s+(?!and\b|but\b|or\b)[a-z']+)?")


def _mask_negated(norm: str) -> str:
    """Remove 'no fever', 'not anymore', 'without cough' ... so negated words are not picked up as symptoms."""
    return _NEG_MASK.sub(" ", norm)


# ==========================================================
# EMOTION, UNWELL, CONDITIONS, MEDICINES, ALLERGIES
# ==========================================================

_EMOTION_CUES: dict[str, tuple[str, ...]] = {
    "fear": ("scared", "afraid", "worried", "worry", "anxious", "panic", "panicking", "nervous",
             "frightened", "tensed", "tension", "scary", "fear", "afraid of"),
    "pain": ("severe pain", "unbearable", "hurts so much", "hurting a lot", "in pain", "so much pain",
             "crying in pain", "pain is killing"),
    "alone": ("nobody is helping", "no one is helping", "nobody helps", "no one helps", "nobody cares",
              "no one cares", "i am alone", "im alone", "nobody is there", "alone", "lonely"),
    "sad": ("sad", "crying", "feeling low", "hopeless", "helpless", "tired of this", "stressed",
            "cannot sleep", "can't sleep", "depressed", "down"),
}


def detect_emotional_tone(norm_text: str) -> str | None:
    t = f" {norm_text} "
    for cue, phrases in _EMOTION_CUES.items():
        for p in phrases:
            if re.search(rf"(?<![a-z]){re.escape(p)}(?![a-z])", t):
                return cue
    return None


GENERAL_UNWELL_PHRASES: tuple[str, ...] = (
    "not feeling well", "not feeling good", "feeling unwell", "feeling sick", "feel sick",
    "not well", "feeling bad", "something is wrong", "i am sick", "im sick", "body not well",
    "not keeping well", "unwell", "not okay", "not ok",
)


def has_generic_symptom(text: str) -> bool:
    t = normalize_patient_text(text)
    return any(rx.search(t) for rx in _SYMPTOM_RE.values())


def is_general_unwell_message(text: str) -> bool:
    t = normalize_patient_text(text)
    return any(p in t for p in GENERAL_UNWELL_PHRASES)


_CONDITION_PATTERNS: list[tuple[str, str]] = [
    (r"\bkidney\b|\brenal\b|\bdialysis\b", "Kidney problem"),
    (r"\bheart\b|\bcardiac\b", "Heart condition"),
    (r"\bliver\b", "Liver condition"),
    (r"\bthyroid\b", "Thyroid condition"),
    (r"\basthma\b", "Asthma"),
    (r"\bblood pressure\b|\bhypertension\b|\bbp\b", "Blood pressure problem"),
    (r"\bpregnan(?:t|cy)\b", "Pregnancy"),
    (r"\ban(?:a)?emi(?:a|c)\b", "Anaemia"),
]

_DIAG_PHRASE = re.compile(
    r"\b(?:i have|i am|i'm|im|i got|has|have|known|diagnosed|suffering from|suffers from|history of|also have|also has|have had|has had|since \d+ years?)\b"
)
_QUESTION_START = re.compile(r"^(?:do i have|am i|could i have|might i have|what is|what are|can diabetes)\b")


def _diabetes_condition(norm: str) -> str | None:
    if re.search(r"\bpre[- ]?diabet\w*\b", norm):
        return "Pre-diabetes"
    m = re.search(r"\bdiabet(?:es|ic)\b", norm)
    if not m or _QUESTION_START.search(norm.strip()):
        return None
    if _negated_before(norm, m.start()):
        return None
    t1 = re.search(r"\btype[\s-]?(?:1|i|one)\b", norm)
    t2 = re.search(r"\btype[\s-]?(?:2|ii|two)\b", norm)
    if t2:
        return "Type 2 diabetes"
    if t1:
        return "Type 1 diabetes"
    if "diabetic" in norm or _DIAG_PHRASE.search(norm) or "too" in norm.split() or "also" in norm.split():
        return "Diabetes"
    return None


def extract_chronic_conditions(norm_text: str) -> list[str]:
    found: list[str] = []
    for pattern, label in _CONDITION_PATTERNS:
        m = re.search(pattern, norm_text)
        if m and not _negated_before(norm_text, m.start()) and label not in found:
            found.append(label)
    d = _diabetes_condition(norm_text)
    if d:
        found.append(d)
    return found


_MEDICINES = (
    "metformin", "insulin", "glimepiride", "glipizide", "amlodipine", "telmisartan", "losartan",
    "atenolol", "paracetamol", "dolo", "crocin", "ibuprofen", "aspirin", "thyronorm", "thyroxine",
    "atorvastatin", "steroids", "steroid", "antibiotics", "antibiotic", "cetirizine",
)
_MED_TAKE = re.compile(
    r"\b(?:take|taking|takes|took|taken|on|is on|using|use|uses|had|have been taking|has been taking)\s+(?:a\s+|the\s+|some\s+)?("
    + "|".join(_MEDICINES) + r")\b"
)
_MED_TABLET = re.compile(r"\b(" + "|".join(_MEDICINES) + r")\s+(?:tablets?|daily|every day|regularly)\b")


def extract_medicines(norm: str) -> list[str]:
    found: list[str] = []
    for pat in (_MED_TAKE, _MED_TABLET):
        for m in pat.finditer(norm):
            name = m.group(1).title()
            if name not in found:
                found.append(name)
    return found


_ALLERGY = re.compile(r"\ballerg(?:ic|y)\s+(?:to|with)\s+([a-z]+(?:\s+[a-z]+){0,2}?)(?=\s+(?:and|but|so|because)\b|[.,;!?]|$)")
_ALLERGY_BEFORE = re.compile(r"\b(?:have|has|got|with)\s+([a-z]+)\s+allerg(?:y|ies)\b")


def extract_allergies(norm: str) -> list[str]:
    out = []
    for m in _ALLERGY.finditer(norm):
        item = m.group(1).strip()
        if item and item not in out:
            out.append(item)
    for m in _ALLERGY_BEFORE.finditer(norm):
        item = m.group(1).strip()
        if item and item not in {"any", "none", "no", "unknown", "a", "an", "food", "skin"} and item not in out:
            out.append(item)
    if out and "dairy" in norm and "dairy" not in out:
        out.append("dairy")
    return out


# ==========================================================
# SYMPTOMS WITHOUT A DOCUMENT CATEGORY (tracked generically)
# ==========================================================

_SYMPTOM_LEXICON: dict[str, str] = {
    "nausea": r"nausea|nauseous",
    "vomiting": r"vomit(?:ing|s)?",
    "dizziness": r"dizz(?:y|iness)",
    "weakness": r"weak(?:ness)?|fatigue|tiredness|exhausted|tired(?! of)",
    "body pain": r"body pain|joint pain|muscle pain",
    "diarrhea": r"diarrh?o?ea|loose\s+stools?",
    "constipation": r"constipation",
    "loss of appetite": r"loss of appetite|no appetite|not hungry",
    "swelling": r"swelling|swollen",
    "burning urination": r"burning (?:while|during) (?:urinat\w+|peeing)|burning urination|painful urination",
    "frequent urination": r"frequent urination|urinating frequently|urinate frequently",
    "back pain": r"back pain",
    "ear pain": r"ear pain|earache",
    "toothache": r"toothache|tooth pain",
}
_SYMPTOM_RE = {k: re.compile(rf"(?<![a-z])(?:{v})(?![a-z])") for k, v in _SYMPTOM_LEXICON.items()}


# ==========================================================
# TYPED PARSERS - each returns a value only if the text really is that kind of answer
# ==========================================================

_YES = {"yes", "yeah", "yep", "yup", "ya", "haan", "avunu", "correct", "right", "sure", "ok yes", "yes i do", "i do"}
_NO = {"no", "nope", "nah", "nahi", "ledu", "ledhu", "none", "nothing", "nothing else", "not really",
       "no other", "no thanks", "i dont", "i don't", "no i dont", "no i don't"}


def _parse_yes_no(norm: str) -> bool | None:
    t = norm.strip(" .!?,")
    if t in _YES or t.startswith(("yes ", "yeah ", "yep ")):
        return True
    if t in _NO or t.startswith(("no ", "nope ", "nah ", "no,")):
        return False
    return None


_DUR_WORDS = r"(?:\d+|one|two|three|four|five|six|seven|a|an|couple of|few)"
_DURATION_PATTERNS = [
    re.compile(r"\bsince\s+(?:yesterday(?:\s+\w+)?|this morning|last night|last week|today|\d+\s*(?:days?|hours?|weeks?|months?|years?)(?:\s+ago)?|\w+day)\b"),
    re.compile(rf"\b({_DUR_WORDS}\s*(?:to\s*\d+\s*)?(?:hours?|days?|weeks?|months?|years?))(?:\s+ago)?\b"),
    re.compile(r"\b(day before yesterday|yesterday(?:\s+(?:morning|afternoon|evening|night))?|this morning|last night|tonight|this evening|today)\b"),
]


def _parse_duration(norm: str) -> str | None:
    norm = re.sub(r"\b(?:9[89]|10[0-6])(?:\.\d)?\s*(?:°\s*[fc]|deg(?:rees?)?)?\b", " ", norm)
    for pat in _DURATION_PATTERNS:
        m = pat.search(norm)
        if m:
            return m.group(0).strip()
    return None


_SEVERITY_SCALE = re.compile(r"\b(10|[0-9])\s*(?:out of|/)\s*10\b")
_SEVERITY_WORDS = re.compile(r"\b(mild|moderate|medium|severe|unbearable|very bad|slight|slightly|bearable)\b")


def _parse_severity(norm: str) -> str | None:
    m = _SEVERITY_SCALE.search(norm)
    if m:
        score = int(m.group(1))
        band = "severe" if score >= 7 else ("moderate" if score >= 4 else "mild")
        return f"{band} ({score}/10)"
    # Check for standalone number (likely out of 10 if 1-10)
    standalone_num = re.search(r"^\s*([1-9]|10)\s*$", norm.strip())
    if standalone_num:
        score = int(standalone_num.group(1))
        band = "severe" if score >= 7 else ("moderate" if score >= 4 else "mild")
        return f"{band} ({score}/10)"
    m = _SEVERITY_WORDS.search(norm)
    if m:
        w = m.group(1)
        return {"medium": "moderate", "slight": "mild", "slightly": "mild", "bearable": "mild",
                "very bad": "severe", "unbearable": "severe"}.get(w, w)
    return None


_LOCATION_TERMS = re.compile(
    r"\b(forehead|temples?|back of (?:my |the )?head|top of (?:my |the )?head|left side|right side|one side|"
    r"both sides|whole head|all over|behind (?:my )?eyes|front|"
    r"upper (?:stomach|abdomen)|lower (?:stomach|abdomen)|stomach|abdomen|chest|throat|"
    r"arms?|hands?|legs?|face|neck|back|foot|feet|fingers?|scalp|palms?|body)\b"
)
_STRONG_HEAD_LOCATION = re.compile(
    r"\b(forehead|temples?|back of (?:my |the )?head|top of (?:my |the )?head|behind (?:my )?eyes|whole head)\b"
)


def _parse_location(norm: str, pending: bool) -> str | None:
    if _parse_temperature(norm, True) or _SEVERITY_SCALE.search(norm):
        return None  # 102F or 7/10 can never be a location
    m = _LOCATION_TERMS.search(norm)
    if m:
        return m.group(1)
    if pending and _parse_yes_no(norm) is None and re.search(r"[a-z]{3}", norm) and len(norm.split()) <= 5:
        if not _parse_duration(norm):
            return norm.strip(" .!?")
    return None


_GLUCOSE_CTX = re.compile(r"\b(?:sugar|glucose|mg\s*/?\s*dl|mmol|hba1c)\b")
_TEMP_UNIT = re.compile(r"\b(\d{2,3}(?:\.\d)?)\s*(?:°|º|degrees?|deg)?\s*([fc])\b")
_TEMP_DEG = re.compile(r"\b(\d{2,3}(?:\.\d)?)\s*(?:°|º|degrees?)\b")
_TEMP_BARE = re.compile(r"\b(\d{2,3}(?:\.\d)?)\b")


def _infer_fever_severity_from_temp(temp_str: str | None) -> str | None:
    if not temp_str or temp_str == "not checked":
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", temp_str)
    if not m:
        return None
    val = float(m.group(1))
    is_c = "c" in temp_str.lower() or val < 45.0
    if is_c:
        if val >= 39.1:
            return f"high ({temp_str})"
        if val >= 38.0:
            return f"moderate ({temp_str})"
        return f"mild ({temp_str})"
    if val >= 102.3:
        return f"high ({temp_str})"
    if val >= 100.4:
        return f"moderate ({temp_str})"
    return f"mild ({temp_str})"


def _parse_temperature(norm: str, allow_bare: bool) -> str | None:
    if _GLUCOSE_CTX.search(norm):
        return None
    for pat, has_unit in ((_TEMP_UNIT, True), (_TEMP_DEG, False)):
        m = pat.search(norm)
        if m:
            v = float(m.group(1))
            unit = m.group(2).upper() if has_unit else ("F" if v >= 90 else "C")
            if (unit == "F" and 94 <= v <= 109) or (unit == "C" and 34 <= v <= 43):
                return f"{m.group(1)}°{unit}"
    if allow_bare:
        for m in _TEMP_BARE.finditer(norm):
            v = float(m.group(1))
            if 30 <= v <= 109:
                return f"{m.group(1)}°F"
    return None


_GLUCOSE_UNIT = re.compile(r"\b(\d{2,3}(?:\.\d)?)\s*(mg\s*/?\s*dl|mmol\s*/?\s*l)\b")
_GLUCOSE_BARE = re.compile(r"\b(\d{2,3}(?:\.\d)?)\b")


def _parse_glucose(norm: str, allow_bare: bool) -> str | None:
    m = _GLUCOSE_UNIT.search(norm)
    if m:
        unit = "mg/dL" if m.group(2).startswith("mg") else "mmol/L"
        return f"{m.group(1)} {unit}"
    if allow_bare:
        for b in _GLUCOSE_BARE.finditer(norm):
            v = float(b.group(1))
            if 40 <= v <= 700:
                return f"{b.group(1)} (unit not stated)"
    return None


def _parse_meal_relation(norm: str) -> str | None:
    if re.search(r"empty stomach|before (?:eating|food|meals?)|skipp\w+ meals?|hungry", norm):
        return "worse on an empty stomach"
    if re.search(r"after (?:eating|food|meals?|lunch|dinner|breakfast)|spicy|oily", norm):
        return "worse after eating"
    if re.search(r"\bboth\b|any ?time|always|all the time", norm):
        return "at any time"
    return None


_RESOLVED = re.compile(r"\b(?:not now|not anymore|no longer|gone now|better now|its gone|it is gone)\b")


# ==========================================================
# STATE
# ==========================================================

@dataclass
class Complaint:
    key: str
    kind: str = "topic"
    data: dict[str, str] = field(default_factory=dict)
    skipped: set[str] = field(default_factory=set)
    resolved: bool = False

    @property
    def label(self) -> str:
        cat = DISEASE_CATEGORIES.get(self.key)
        return cat.symptom_label if cat else self.key


# ==========================================================
# SUBJECT / FAMILY MEMBER DETECTION
# ==========================================================

_SUBJECT_SPECS: list[tuple[str, str, str, str, str, str, str]] = [
    # (regex, relation, label, pronoun, possessive, obj, age_group)
    (r"\b(?:my|our)\s+(?:mother|mom|mummy|mama|amma)\b", "mother", "your mother", "she", "her", "her", ""),
    (r"\b(?:my|our)\s+(?:father|dad|papa|nanna|abba)\b", "father", "your father", "he", "his", "him", ""),
    (r"\b(?:my)\s+(?:husband|spouse)\b", "husband", "your husband", "he", "his", "him", ""),
    (r"\b(?:my)\s+(?:wife)\b", "wife", "your wife", "she", "her", "her", ""),
    (r"\b(?:my|our)\s+(?:daughter|baby girl|girl)\b", "daughter", "your daughter", "she", "her", "her", "child"),
    (r"\b(?:my|our)\s+(?:son|baby boy|boy)\b", "son", "your son", "he", "his", "him", "child"),
    (r"\b(?:my|our)\s+(?:child|kid|baby|toddler|infant|little one)\b", "child", "your child", "they", "their", "them", "child"),
    (r"\b(?:my)\s+(?:sister|sis)\b", "sister", "your sister", "she", "her", "her", ""),
    (r"\b(?:my)\s+(?:brother|bro)\b", "brother", "your brother", "he", "his", "him", ""),
    (r"\b(?:my|our)\s+(?:grandmother|grandma|nani|dadi)\b", "grandmother", "your grandmother", "she", "her", "her", "elderly"),
    (r"\b(?:my|our)\s+(?:grandfather|grandpa|nana|dada)\b", "grandfather", "your grandfather", "he", "his", "him", "elderly"),
    (r"\b(?:my)\s+(?:parent|parents|family member)\b", "family", "your family member", "they", "their", "them", ""),
]


def _detect_subject_relation(norm: str) -> tuple[str, str, str, str, str, str] | None:
    for pattern, rel, label, pron, poss, obj, age_grp in _SUBJECT_SPECS:
        if re.search(pattern, norm):
            return (rel, label, pron, poss, obj, age_grp)
    age_mod = r"(?:\d+\s*[- ]?(?:year|yr|month|mo)s?\s*[- ]?old\s+)"
    if re.search(rf"\bmy\s+{age_mod}?(?:mother|mom|mummy|amma)\b", norm):
        return ("mother", "your mother", "she", "her", "her", "")
    if re.search(rf"\bmy\s+{age_mod}?(?:father|dad|daddy|nanna)\b", norm):
        return ("father", "your father", "he", "his", "him", "")
    if re.search(rf"\bmy\s+{age_mod}?(?:baby|infant|child|kid|son|daughter)\b", norm):
        return ("child", "your child", "they", "their", "them", "child")
    if re.search(r"\b(?:for me|for myself|myself)\b", norm):
        return ("self", "", "you", "your", "you", "")
    return None


def subject_format_vars(state: "PatientConsultationState") -> dict[str, str]:
    """Natural subject/pronoun formatting tokens for slot questions."""
    rel = state.subject_relation or "self"
    if rel == "self" or not state.subject_label:
        return {
            "subj": "you",
            "poss": "your",
            "obj": "you",
            "subj_has": "have you",
            "subj_has_cap": "Have you",
            "subj_is": "are you",
            "subj_is_cap": "Are you",
            "subj_do": "do you",
        }
    label = state.subject_label
    poss = f"{label}'s" if rel == "child" else state.subject_possessive
    obj = label if rel == "child" else state.subject_object
    return {
        "subj": label,
        "poss": poss,
        "obj": obj,
        "subj_has": f"has {label}",
        "subj_has_cap": f"Has {label}",
        "subj_is": f"is {label}",
        "subj_is_cap": f"Is {label}",
        "subj_do": f"does {label}",
    }


@dataclass
class PatientConsultationState:
    conversation_id: str
    active_topic: str | None = None
    age: str | None = None
    gender: str | None = None
    subject_relation: str = "self"
    subject_label: str = ""
    subject_pronoun: str = "you"
    subject_possessive: str = "your"
    subject_object: str = "you"
    subject_age_group: str = ""
    patient_age: str | None = None
    profile_synced_for_self: bool = False
    asked_what_to_do: bool = False
    complaints: "OrderedDict[str, Complaint]" = field(default_factory=OrderedDict)
    conditions: list[str] = field(default_factory=list)
    medicines: list[str] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    other_notes: list[str] = field(default_factory=list)
    temperature: str | None = None
    temperature_unit_ambiguous: bool = False
    raw_temperature_value: str | None = None
    glucose: str | None = None
    uploaded_skin_photo: str | None = None
    uploaded_medical_records: list[dict] = field(default_factory=list)

    pending_slot: str | None = None
    pending_target: str | None = None
    pending_question: str = ""
    attempts: dict[str, int] = field(default_factory=dict)
    warning_checked: bool = False
    warning_flag: bool = False
    urgent_delivered: bool = False
    emergency_active: bool = False
    conditions_checked: bool = False
    complaint_questions: int = 0
    guidance_given: bool = False
    remedies_offered: bool = False
    remedies_given: bool = False
    food_offered: bool = False
    food_given: bool = False
    renal_restrictions_status: str = 'not_asked'
    renal_restrictions_detail: str = ''
    ambiguous_clarification: str | None = None

    emotional_cue: str | None = None
    new_facts: list[tuple[str, str]] = field(default_factory=list)
    previous_answers: list[str] = field(default_factory=list)
    asked_questions: list[str] = field(default_factory=list)
    last_lead: str = ""
    turn_count: int = 0
    last_touched: float = field(default_factory=time.time)

    @property
    def last_pending_slot(self) -> str | None:
        return self.pending_slot

    @property
    def diagnosed_conditions(self) -> str:
        return ", ".join(self.conditions) if self.conditions else "None reported"

    @property
    def current_symptoms(self) -> list[str]:
        return [c.key for c in self.complaints.values() if not c.resolved]

    def _primary_complaint(self) -> Complaint | None:
        if self.active_topic and self.active_topic in self.complaints:
            return self.complaints[self.active_topic]
        return next(iter(self.complaints.values()), None)

    @property
    def duration(self) -> str | None:
        c = self._primary_complaint()
        return c.data.get("duration") if c else None

    @property
    def symptom_location(self) -> str | None:
        c = self._primary_complaint()
        return c.data.get("location") if c else None

    @property
    def severity(self) -> str | None:
        c = self._primary_complaint()
        return c.data.get("severity") if c else None

    @property
    def offered_food_followup(self) -> bool:
        return self.food_offered

    @offered_food_followup.setter
    def offered_food_followup(self, value: bool) -> None:
        self.food_offered = bool(value)

    def reset(self) -> None:
        fresh = PatientConsultationState(conversation_id=self.conversation_id)
        self.__dict__.update(fresh.__dict__)


_STATES: "OrderedDict[str, PatientConsultationState]" = OrderedDict()
_STATE_LOCK = Lock()


def get_or_create_state(conversation_id: str) -> PatientConsultationState:
    cid = conversation_id or "default"
    now = time.time()
    with _STATE_LOCK:
        for old in [k for k, s in _STATES.items() if now - s.last_touched > STATE_TTL_SECONDS]:
            del _STATES[old]
        state = _STATES.get(cid)
        if state is None:
            state = PatientConsultationState(conversation_id=cid)
            _STATES[cid] = state
            while len(_STATES) > MAX_STATES:
                _STATES.popitem(last=False)
        else:
            _STATES.move_to_end(cid)
        state.last_touched = now
        return state


def reset_state(conversation_id: str) -> None:
    cid = conversation_id or "default"
    with _STATE_LOCK:
        if cid in _STATES:
            _STATES[cid].reset()


def _add_unique(items: list[str], value: str) -> bool:
    if value and value.lower() not in (i.lower() for i in items):
        items.append(value)
        return True
    return False


def sync_profile_to_state(state: PatientConsultationState, history: list[dict]) -> None:
    if state.subject_relation != "self":
        return
    for message in history:
        if message.get("role") != "system":
            continue
        for line in str(message.get("content", "")).splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            k, v = key.strip().lower(), val.strip()
            if not v or v.lower() in {"none", "none reported", "n/a"}:
                continue
            if k == "age":
                state.age = v
            elif k == "gender":
                state.gender = v
            elif k.startswith("allergies"):
                for item in re.split(r"[,;]", v):
                    _add_unique(state.allergies, item.strip().lower())
            elif k.startswith("ongoing health"):
                for item in re.split(r"[,;]", v):
                    _add_unique(state.conditions, item.strip())
    state.profile_synced_for_self = True


def _is_correction(norm: str) -> bool:
    return any(p in norm for p in ("actually", "sorry i meant", "i meant", "correction", "instead", "change that", "it is now", "not anymore"))


_EXPLICIT_NEW = (
    "also", " too", "another", "as well", "i have", "i am having", "i've got", "ive got",
    "along with", "and i", "now i", "she also", "he also", "she has", "he has", "also has",
    "also have", "they also",
)


# ==========================================================
# STATE UPDATE
# ==========================================================

def _snapshot(state: PatientConsultationState) -> str:
    return repr((
        [(c.key, sorted(c.data.items()), c.resolved) for c in state.complaints.values()],
        state.conditions, state.medicines, state.allergies, state.temperature, state.glucose,
        state.warning_checked, state.conditions_checked, state.other_notes,
    ))


def _add_complaint(state: PatientConsultationState, key: str, kind: str = "topic") -> Complaint | None:
    if key in state.complaints:
        c = state.complaints[key]
        if c.resolved:
            c.resolved = False
        return None
    if len(state.complaints) >= MAX_COMPLAINTS:
        return None
    c = Complaint(key=key, kind=kind)
    state.complaints[key] = c
    if not state.active_topic or state.active_topic == "general_unwell":
        state.active_topic = key if kind == "topic" else state.active_topic
    state.guidance_given = False
    state.new_facts.append(("complaint", c.label))
    return c


def _fill_pending(state: PatientConsultationState, norm: str) -> bool:
    slot, target = state.pending_slot, state.pending_target
    if not slot:
        return False
    c = state.complaints.get(target) if target else None

    if slot == "symptoms":
        return False
    if slot == "warning":
        yn = _parse_yes_no(norm)
        if yn is None:
            return False
        state.warning_checked = True
        state.warning_flag = bool(yn)
        return True
    if slot == "conditions":
        yn = _parse_yes_no(norm)
        if yn is False:
            state.conditions_checked = True
            return True
        return False
    if c is None:
        return False

    if _RESOLVED.search(norm) and slot in {"severity", "duration", "location", "detail"}:
        c.resolved = True
        return True
    if slot == "duration_same":
        yn = _parse_yes_no(norm)
        if yn is None and "same" not in norm:
            return False
        c.data["_same_asked"] = "1"
        if yn or "same" in norm:
            first = next(iter(state.complaints.values()))
            if first.data.get("duration"):
                c.data["duration"] = first.data["duration"]
        return True
    if slot == "duration":
        v = _parse_duration(norm)
        if v:
            c.data["duration"] = v
        return bool(v)
    if slot == "severity":
        v = _parse_severity(norm)
        if v:
            c.data["severity"] = v
            c.skipped.discard("severity")  # Ensure not marked as skipped
        return bool(v)
    if slot == "location":
        v = _parse_location(norm, pending=True)
        if v:
            c.data["location"] = v
        return bool(v)
    if slot == "temperature":
        v = _parse_temperature(norm, allow_bare=True)
        if v:
            state.temperature = v
            state.temperature_unit_ambiguous = False
            state.raw_temperature_value = None
            state.new_facts.append(("temperature", v))
            fever_c = state.complaints.get("fever")
            inferred = _infer_fever_severity_from_temp(v)
            if fever_c and inferred and not fever_c.data.get("severity"):
                fever_c.data["severity"] = inferred
            return True
        if _parse_yes_no(norm) is False or re.search(r"not checked|not checking|dont have|don't have|no thermometer|didnt check|didn't check|did not check|not yet", norm):
            state.temperature = "not checked"
            return True
        return False
    if slot == "glucose":
        v = _parse_glucose(norm, allow_bare=True)
        if v:
            state.glucose = v
            state.new_facts.append(("glucose", v))
            return True
        if _parse_yes_no(norm) is False or re.search(r"not checked|dont know|don't know|not yet", norm):
            state.glucose = "not checked"
            return True
        return False
    if slot == "diagnosis":
        cond = _diabetes_condition(norm)
        if cond:
            _add_unique(state.conditions, cond)
            return True
        if re.search(r"\btype[\s-]?(?:1|2|one|two)\b", norm):
            _add_unique(state.conditions, "Type 1 diabetes" if re.search(r"type[\s-]?(?:1|one)", norm) else "Type 2 diabetes")
            return True
        yn = _parse_yes_no(norm)
        if yn is True:
            _add_unique(state.conditions, "Diabetes")
            return True
        if yn is False:
            c.data["diagnosis"] = "not diagnosed"
            return True
        return False
    if slot == "meal_relation":
        v = _parse_meal_relation(norm)
        if v:
            c.data["meal_relation"] = v
        return bool(v)
    if slot == "detail":
        words = [w for w in re.findall(r"[a-z]+", norm) if w not in {"yes", "no", "ok", "okay", "the", "it", "is"}]
        if words and len(words) <= 14:
            c.data["detail"] = norm.strip(" .!?")
            return True
        return False
    return False


def _split_glued_tokens(text: str) -> str:
    t = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", text)
    t = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", t)
    typos = (
        ("yestraday", "yesterday "),
        ("yestrday", "yesterday "),
        ("allgeries", "allergies"),
        ("alergies", "allergies"),
        ("fevr", "fever"),
        ("fiver", "fever"),
        ("hedache", "headache"),
        ("headche", "headache"),
        ("headach", "headache"),
        ("diabets", "diabetes"),
        ("gastrik", "gastric"),
        ("itchng", "itching"),
    )
    for bad, good in typos:
        t = re.sub(bad, good, t, flags=re.IGNORECASE)
    return " ".join(t.split())


def update_state_from_turn(
    state: PatientConsultationState,
    question: str,
    history: list[dict],
) -> None:
    if isinstance(question, str):
        question = _fix_asr_typos(question)
    if isinstance(question, str) and re.search(r"^(?:yeah,?\s*|yes,?\s*|ok(?:ay)?,?\s*)?(?:i\s*am|iam|i'm|im|doing|feeling|everything\s+is|all)\s+(?:very\s+|pretty\s+|quite\s+)?(?:well|good|fine|great|okay|ok|better|healthy|alright)\b", question.strip(), re.I):
        state.active_topic = None
        if hasattr(state, "pending"):
            state.pending = None
        state.next_question = ""
        return
    if getattr(state, 'pending', None) == 'since' and isinstance(question, str) and question.strip():
        _ok_onset, _onset_msg = is_valid_onset_answer(question)
        if not _ok_onset:
            state.next_question = _onset_msg
            return
    # Bypass intake questions when user asks a direct medical question
    if re.search(r"\b(?:what|why|how|when|can i|should i|is it ok|is it safe|which medicine|what medicine)\b|\?", (question or "").lower()):
        state.guidance_given = True

    question = _split_glued_tokens(question)
    _raw_norm = normalize_patient_text(question)
    _clean_words = re.findall(r"[a-z]+", _raw_norm)

    # Track kidney restriction responses
    if any("kidney" in c.lower() for c in state.conditions) or "kidney restriction" in _raw_norm:
        if any(p in _raw_norm for p in ("don't know", "dont know", "not sure", "no idea", "unknown", "never told")):
            _add_unique(state.conditions, "Kidney problem")
            state.renal_restrictions_status = "unknown"
        elif state.pending_slot == "kidney_restrictions":
            if _parse_yes_no(_raw_norm) is False:
                state.renal_restrictions_status = "none_prescribed"
            else:
                state.renal_restrictions_status = "known"
                state.renal_restrictions_detail = question.strip()

    # 1. Ambiguous "breathing" -> immediate safety clarification
    if _clean_words == ["breathing"] or (_raw_norm in {"breathing", "my breathing", "breathing issue", "breathing problem"} and "no " not in _raw_norm):
        state.pending_slot = "confirm_breathing_emergency"
        state.ambiguous_clarification = "breathing"
        state.previous_answers.append(question.strip())
        return
    if state.pending_slot == "confirm_breathing_emergency":
        if _parse_yes_no(_raw_norm) is False:
            state.pending_slot = None
            state.ambiguous_clarification = None
            state.warning_checked = True
            state.previous_answers.append("No breathing difficulty")
            return

    # 2. Ambiguous bare "pain" -> clarify without losing state
    if _clean_words == ["pain"] or _raw_norm in {"pain", "i have pain", "having pain", "some pain"}:
        state.pending_slot = "clarify_pain"
        state.ambiguous_clarification = "pain"
        state.previous_answers.append(question.strip())
        return
    if state.pending_slot == "clarify_pain":
        if _parse_yes_no(_raw_norm) is False:
            state.pending_slot = None
            state.ambiguous_clarification = None
            state.warning_checked = True
            state.previous_answers.append("No severe/specific pain")
            return
        state.ambiguous_clarification = None
        state.pending_slot = None

    """Update structured patient state from the latest message (and the profile in history)."""
    norm = normalize_patient_text(question)
    detected_subj = _detect_subject_relation(norm)
    if detected_subj:
        rel, label, pron, poss, obj, age_grp = detected_subj
        if rel != "self" and state.subject_relation == "self" and state.profile_synced_for_self:
            # Clear account-holder's personal profile fields so they don't bleed into family member care
            state.age = None
            state.gender = None
            state.conditions = []
            state.allergies = []
            state.profile_synced_for_self = False
        if rel != state.subject_relation:
            state.active_topic = None
        state.subject_relation = rel
        state.subject_label = label
        state.subject_pronoun = pron
        state.subject_possessive = poss
        state.subject_object = obj
        if age_grp:
            state.subject_age_group = age_grp

    m_age = re.search(
        r"\b(\d{1,3})\s*[- ]?(?:year|yr)s?\s*[- ]?old\b"
        r"|\b(\d{1,2})\s*[- ]?(?:month|mo)s?\s*[- ]?old\b"
        r"|\b(?:he|she|patient|age|father|mother|mom|dad|child|son|daughter|wife|husband|baby)\s+(?:is\s+)?(\d{1,3})\b",
        norm,
    )
    if m_age:
        if m_age.group(1):
            state.patient_age = f"{m_age.group(1)} years"
        elif m_age.group(2):
            state.patient_age = f"{m_age.group(2)} months"
        elif m_age.group(3):
            state.patient_age = f"{m_age.group(3)} years"

    state.asked_what_to_do = bool(
        re.search(
            r"\b(?:what should i do|what to do|what can i do|what should we do|how can i help|how to help|what do i do|what next)\b",
            norm,
        )
    )

    sync_profile_to_state(state, history)
    for msg in history:
        if msg.get("role") in ("user", "human"):
            c = str(msg.get("content") or "")
            if c.startswith("Uploaded skin photo:"):
                state.uploaded_skin_photo = c.split(":", 1)[1].strip()

    state.turn_count += 1
    state.new_facts = []
    masked = _mask_negated(norm)
    state.emotional_cue = detect_emotional_tone(norm)
    correction = _is_correction(norm)
    before = _snapshot(state)

    # 1. Answer to the question we asked (typed parsing, pending slot first)
    answered = _fill_pending(state, norm)

    # 2. Conditions / medicines / allergies (never become the active topic)
    for label in extract_chronic_conditions(norm):
        if _add_unique(state.conditions, label):
            state.new_facts.append(("condition", label))
    for med in extract_medicines(norm):
        if _add_unique(state.medicines, med):
            state.new_facts.append(("medicine", med))
    for allergy in extract_allergies(norm):
        if _add_unique(state.allergies, allergy):
            state.new_facts.append(("allergy", allergy))
    if state.pending_slot == "conditions" and (
        state.conditions or state.medicines or state.allergies
    ):
        state.conditions_checked = True
        answered = True

    # 3. New complaints (skipped when a short reply simply answered the pending question)
    explicit_new = any(cue in f" {norm}" for cue in _EXPLICIT_NEW)
    newly_added: list[Complaint] = []
    if not (answered and not explicit_new):
        history_diabetes = _diabetes_condition(norm) is not None
        for cat in detect_categories(masked):
            if cat.key == "diabetes" and (history_diabetes or any("diabet" in x.lower() for x in state.conditions)) and state.complaints:
                continue
            created = _add_complaint(state, cat.key, "topic")
            if created:
                newly_added.append(created)
        topic_present = any(c.kind == "topic" for c in state.complaints.values())
        for name, pat in _SYMPTOM_RE.items():
            m = pat.search(masked)
            if m and not _negated_before(norm, norm.find(m.group(0))):
                created = _add_complaint(state, name, "symptom")
                if created:
                    newly_added.append(created)
        _ = topic_present

    if not state.complaints and is_general_unwell_message(norm):
        state.active_topic = "general_unwell"

    if state.pending_slot == "temperature" and re.search(r"\b(?:don'?t know|do not know|not sure|no idea|haven'?t checked|not checked|not checking|didn'?t check|no thermometer)\b", norm):
        state.temperature = "not checked"
        target_c = state.complaints.get(state.pending_target or state.active_topic or "")
        if target_c and not target_c.data.get("severity"):
            target_c.data["severity"] = "unspecified"
        state.pending_slot = None
        state.pending_target = None

    if state.pending_slot == "severity" and re.search(r"^(?:no|nope|not sure|don'?t know|do not know)\b", norm):
        target_c = state.complaints.get(state.pending_target or state.active_topic or "")
        if target_c:
            target_c.data["severity"] = "unspecified"
        state.pending_slot = None
        state.pending_target = None

    if state.pending_slot == "warning" and re.fullmatch(r"(?:yes|yeah|yep|yup)", norm.strip()):
        state.warning_checked = True
        state.warning_flag = False
        state.pending_slot = None
        state.pending_target = None

    # 4. Explicit values volunteered outside the pending question
    temp = _parse_temperature(norm, allow_bare=bool(re.search(r"\b(?:temp|temperature|fever|thermometer)\b", norm) or re.fullmatch(r"\d{2,3}(?:\.\d)?", norm.strip())))
    if temp and (not state.temperature or state.temperature == "not checked" or correction):
        state.temperature = temp
        state.temperature_unit_ambiguous = False
        state.raw_temperature_value = None
        if not answered or state.pending_slot != "temperature":
            state.new_facts.append(("temperature", temp))
        if "fever" in DISEASE_CATEGORIES and "fever" not in state.complaints:
            _add_complaint(state, "fever", "topic")
        fever_c = state.complaints.get("fever")
        inferred = _infer_fever_severity_from_temp(temp)
        if fever_c and inferred and (not fever_c.data.get("severity") or correction):
            fever_c.data["severity"] = inferred
    gl = _parse_glucose(norm, allow_bare=bool(_GLUCOSE_CTX.search(norm)))
    if gl and (not state.glucose or state.glucose == "not checked" or correction):
        state.glucose = gl
        if not (answered and state.pending_slot == "glucose"):
            state.new_facts.append(("glucose", gl))

    dur = _parse_duration(norm)
    if dur and not (answered and state.pending_slot in {"duration", "duration_same"}):
        targets = newly_added or [c for c in state.complaints.values() if (not c.data.get("duration") or correction) and not c.resolved]
        targets = [c for c in targets if c.kind == "topic"] or targets
        if newly_added or len(targets) == 1:
            for c in targets:
                if not c.data.get("duration") or correction:
                    c.data["duration"] = dur

    if not (answered and state.pending_slot == "severity"):
        sev = _parse_severity(norm)
        pain = [c for c in state.complaints.values() if (not c.data.get("severity") or correction) and not c.resolved]
        if sev and len(pain) > 1:
            named = [c for c in pain if c.key in norm or c.label in norm]
            located = [c for c in pain if c.data.get("location")]
            pain = named or located or pain
        if sev and len(pain) == 1:
            pain[0].data["severity"] = sev

    head = state.complaints.get("headache")
    if head and not head.data.get("location") and _STRONG_HEAD_LOCATION.search(norm):
        head.data["location"] = _STRONG_HEAD_LOCATION.search(norm).group(1)

    # Capture universal single-turn details across gastric, cough_cold, eye_problems, skin, diabetes
    if "gastric" in state.complaints and not state.complaints["gastric"].data.get("meal_relation"):
        if re.search(r"\b(?:after eating|after meal|after food|empty stomach|before eating)\b", norm):
            state.complaints["gastric"].data["meal_relation"] = "reported"
        # Cardiac warning sign check - if gastric symptoms with cardiac red flags
        if re.search(r"\b(chest pain|chest tightness|pressure|palpitations|shortness of breath|spreading to arm|jaw pain)\b", norm):
            state.complaints["gastric"].data["cardiac_warning"] = True
    if "cough_cold" in state.complaints and not state.complaints["cough_cold"].data.get("detail"):
        if re.search(r"\b(?:dry cough|wet cough|phlegm|mucus|sore throat|runny nose|blocked nose)\b", norm):
            state.complaints["cough_cold"].data["detail"] = "reported"
    if "eye_problems" in state.complaints and not state.complaints["eye_problems"].data.get("detail"):
        if re.search(r"\b(?:red|itchy|watery|blurry|blurred|discharge|burning)\b", norm):
            state.complaints["eye_problems"].data["detail"] = "reported"
    if "skin" in state.complaints and not state.complaints["skin"].data.get("detail"):
        if re.search(r"\b(?:red|itchy|itching|dry|scaly|bumps|blisters|hives)\b", norm):
            state.complaints["skin"].data["detail"] = "reported"
    if "diabetes" in state.complaints and not state.complaints["diabetes"].data.get("diagnosis"):
        if re.search(r"\b(?:type 1|type 2|diabetic|diabetes|fasting|postprandial|hba1c)\b", norm):
            state.complaints["diabetes"].data["diagnosis"] = "confirmed"

    loc = _parse_location(norm, pending=False)
    if loc:
        loc_targets = [c for c in (newly_added or list(state.complaints.values())) if not c.data.get("location") and not c.resolved]
        if len(loc_targets) == 1:
            loc_targets[0].data["location"] = loc

    # 5. Corrections to earlier values
    # (handled above through the `correction` flag on duration/temperature/glucose)

    # 6. Clarification bookkeeping: unanswered pending question -> count the attempt
    if state.pending_slot and not answered:
        progressed = _snapshot(state) != before
        key0 = f"{state.pending_slot}:{state.pending_target}"
        if state.pending_slot == "duration_same" and state.pending_target in state.complaints:
            sc = state.complaints[state.pending_target]
            sc.data["_same_asked"] = "1"
            sc.skipped.add("duration")
        soft = state.attempts.get(key0 + "!soft", 0) + 1
        state.attempts[key0 + "!soft"] = soft
        if soft >= 3 and state.pending_slot in {"warning", "conditions"}:
            state.attempts[key0] = MAX_ATTEMPTS
            if state.pending_slot == "warning":
                state.warning_checked = True
            else:
                state.conditions_checked = True
        if not progressed and not state.emotional_cue and state.pending_slot != "symptoms":
            key = f"{state.pending_slot}:{state.pending_target}"
            state.attempts[key] = state.attempts.get(key, 0) + 1
            if state.attempts[key] >= MAX_ATTEMPTS and state.pending_slot in {"warning", "conditions"}:
                if state.pending_slot == "warning":
                    state.warning_checked = True
                else:
                    state.conditions_checked = True
                    state.other_notes.append(norm[:120])
    if state.pending_slot == "conditions" and newly_added and not answered:
        state.conditions_checked = True
        answered = True
    if state.pending_slot == "conditions" and answered:
        state.conditions_checked = True

    state.previous_answers.append(question.strip()[:200])
    del state.previous_answers[:-8]


# ==========================================================
# WHICH QUESTION NEXT (generic, registry-driven)
# ==========================================================

_DEFAULT_SLOTS = ("duration", "severity")

_SLOT_QUESTIONS = {
    "duration": "When did {poss} {label} start?",
    "severity": "How would you describe {poss} {label}?",
    "location": "Can you tell me where {subj} {subj_is} feeling the {label}?",
    "temperature": "Have you been able to check {poss} temperature?",
    "glucose": "What was {poss} latest blood sugar reading?",
    "diagnosis": "Has a doctor confirmed diabetes for {obj}, and if so, which type?",
    "detail": "Could you share one more detail — {hint}?",
    "meal_relation": "Does it feel worse on an empty stomach or after eating?",
    "warning": "Are you having any body pain, chills, sore throat, or trouble breathing?",
    "conditions": "Does {subj} have any other health conditions, regular medicines, or allergies I should keep in mind?",
    "symptoms": "What symptom is bothering {obj} the most right now?",
}


def _slot_filled(state: PatientConsultationState, c: Complaint, slot: str) -> bool:
    if slot in c.skipped:
        return True
    if state.attempts.get(f"{slot}:{c.key}", 0) >= MAX_ATTEMPTS:
        return True
    if slot == "temperature":
        return bool(state.temperature)
    if slot == "glucose":
        return bool(state.glucose)
    if slot == "diagnosis":
        return any("diabet" in x.lower() for x in state.conditions) or bool(c.data.get("diagnosis"))
    if slot == "location" and c.key == "skin" and state.uploaded_skin_photo:
        return True
    if slot == "severity":
        return bool(c.data.get("severity"))
    return bool(c.data.get(slot))


def _intake_targets(state: PatientConsultationState) -> list[Complaint]:
    live = [c for c in state.complaints.values() if not c.resolved]
    topics = [c for c in live if c.kind == "topic"]
    return topics or live


def _next_question(state: PatientConsultationState) -> tuple[str, str | None] | None:
    targets = _intake_targets(state)
    if not targets and not state.complaints:
        return ("symptoms", None)
    if state.complaint_questions < MAX_COMPLAINT_QUESTIONS:
        for idx, c in enumerate(targets):
            cat = DISEASE_CATEGORIES.get(c.key)
            slots = cat.intake_slots if (cat and c.kind == "topic") else _DEFAULT_SLOTS
            for slot in slots:
                if slot == "duration" and idx > 0:
                    first = targets[0]
                    if first.data.get("duration") and not c.data.get("duration") and not c.data.get("_same_asked"):
                        return ("duration_same", c.key)
                if not _slot_filled(state, c, slot):
                    return (slot, c.key)
    is_mild_simple_headache = (
        len(targets) == 1
        and targets[0].key == "headache"
        and (targets[0].data.get("severity") or "").lower() == "mild"
        and not re.search(r"\b(\d+\s*(?:day|week|month|year)|few days|several days|weeks|months)\b", (targets[0].data.get("duration") or "").lower())
    )
    if not is_mild_simple_headache and not state.warning_checked and state.attempts.get("warning:None", 0) < MAX_ATTEMPTS:
        return ("warning", None)
    needs_conditions = (
        len(targets) > 1
        or any(c.key == "diabetes" for c in targets)
        or any((c.data.get("severity") or "").lower() in {"moderate", "severe", "high"} for c in targets)
        or any(re.search(r"\b(\d+\s*(?:day|week|month|year)|few days|several days|weeks|months)\b", (c.data.get("duration") or "").lower()) for c in targets)
    )
    if (needs_conditions and not state.conditions_checked and not state.conditions and not state.medicines
            and state.attempts.get("conditions:None", 0) < MAX_ATTEMPTS):
        return ("conditions", None)
    return None


def _question_for(state: PatientConsultationState, slot: str, target: str | None) -> str:
    c = state.complaints.get(target) if target else None
    cat = DISEASE_CATEGORIES.get(target) if target else None
    label = c.label if c else "problem"
    svars = subject_format_vars(state)
    if slot == "duration_same":
        first = next(iter(_intake_targets(state))).label
        text = f"Did {svars['poss']} {label} start around the same time as the {first}?"
    else:
        overrides = dict(cat.question_overrides) if cat else {}
        template = overrides.get(slot) or _SLOT_QUESTIONS.get(slot, "Could you tell me a little more about how {subj} {subj_is} feeling?")
        if slot == "conditions" and state.subject_relation == "self":
            template = "Do you have any other health conditions, regular medicines, or allergies I should keep in mind?"
        text = template.format(
            label=label,
            hint=(cat.detail_hint if cat else "what you notice most"),
            **svars,
        )
    if state.attempts.get(f"{slot}:{target}", 0) > 0:
        text = "Just to make sure I didn't miss that — " + text[0].lower() + text[1:]
    return text


# ==========================================================
# DIRECTIVE, PROMPT STATE, FALLBACK WORDING
# ==========================================================

def is_accepting_remedies_offer(state: PatientConsultationState, question: str) -> bool:
    norm = normalize_patient_text(question).strip("!.?, ")
    accept = {"yes", "yeah", "yep", "ok", "okay", "sure", "please", "tell me", "yes please",
              "give", "give me", "suggest", "show", "show me", "go ahead"}
    return state.remedies_offered and not state.remedies_given and (norm in accept or norm.startswith(("yes ", "give ")))


def is_accepting_food_offer(state: PatientConsultationState, question: str) -> bool:
    norm = normalize_patient_text(question).strip("!.?, ")
    accept = {"yes", "yeah", "yep", "ok", "okay", "sure", "please", "tell me", "yes please",
              "give", "give me", "suggest", "show", "show me", "go ahead"}
    return state.food_offered and not state.food_given and (norm in accept or norm.startswith(("yes ", "give ")))


def determine_consultation_directive(
    state: PatientConsultationState,
    is_nutrition: bool,
) -> tuple[str, str]:
    if not is_nutrition and state.guidance_given and (state.active_topic or state.complaints) and not state.warning_flag:
        subj = state.subject_label or "the user"
        return (
            "COMPLETE_GUIDANCE",
            f"Give clear, practical home-care guidance for {subj} grounded in the retrieved notes and end with one warning sign.",
        )
    if getattr(state, "explicit_guidance_requested", False) and (state.active_topic or state.complaints):
        subj = state.subject_label or "the user"
        return (
            "COMPLETE_GUIDANCE",
            f"Give clear, practical home-care guidance for {subj} grounded in the retrieved notes and end with one warning sign.",
        )
    subj_desc = state.subject_label or "the user"
    cue = (
        f" The user seems {state.emotional_cue}; acknowledge their concern gently without false promises (never say 'everything will be fine')."
        if state.emotional_cue else ""
    )
    safety = " ".join(patient_safety_notes(state))

    if state.warning_flag and not state.urgent_delivered:
        state.urgent_delivered = True
        state.pending_slot = None
        return ("URGENT_ADVICE", f"Warn kindly and clearly that {subj_desc} should get medical care urgently.")

    if is_nutrition:
        state.pending_slot = None
        again = (" You already shared food ideas earlier - do NOT repeat them; add only something new or ask what else they want."
                 if state.food_given else "")
        state.food_given = True
        return ("NUTRITION_PLAN",
                f"Answer directly about food and drink for {subj_desc}, grounded in the retrieved notes and condition safety." + again + cue + " " + safety)

    filled_slots_count = (
        int(bool(state.temperature))
        + int(bool(state.glucose))
        + sum(
            sum(1 for k, v in c.data.items() if not k.startswith("_") and v)
            for c in state.complaints.values()
        )
        + max(0, len([c for c in state.complaints.values() if not c.resolved]) - 1)
    )
    last_user_msg = (state.previous_answers[-1] if state.previous_answers else "").lower()
    # Check for cardiac warning with gastric symptoms before routine routing
    has_gastric_complaint = state.complaints and any(c.key == "gastric" for c in state.complaints.values())
    cardiac_warning = has_gastric_complaint and state.complaints["gastric"].data.get("cardiac_warning", False) if has_gastric_complaint else False

    if cardiac_warning and not state.urgent_delivered:
        state.urgent_delivered = True
        subj_desc = state.subject_label or "the user"
        return (
            "URGENT_ADVICE",
            f"Warn kindly and clearly that {subj_desc}'s symptoms may indicate a cardiac event. "
            "Please seek emergency medical assessment now. Call 112 or 108 immediately. "
            "Do not delay - every minute counts for potential heart issues.",
        )
    asks_direct_answer = state.asked_what_to_do or bool(
        re.search(
            r"\b(?:what\s+(?:should|can)\s+i\s+do(?:\s+now)?|what\s+is\s+(?:the\s+)?problem|whats\s+(?:the\s+)?problem|what\s+happened|why\s+(?:do\s+i|is\s+it|am\s+i)|is\s+it\s+serious|tell\s+me\s+about\s+it|what\s+could\s+it\s+be)\b",
            last_user_msg,
        )
    )
    if asks_direct_answer and state.complaints and not state.guidance_given:
        state.pending_slot = state.pending_target = None
        state.guidance_given = True
        offer = ("" if get_patient_restrictions(state)["fluid_restricted"]
                 else f" End with a gentle offer of light food or drink ideas for {subj_desc}.")
        state.food_offered = not get_patient_restrictions(state)["fluid_restricted"]
        names = " and ".join(c.label for c in state.complaints.values() if not c.resolved) or "these symptoms"
        return (
            "COMPLETE_GUIDANCE",
            f"The user asked what to do next for {subj_desc}'s {names}. Using ONLY the retrieved notes, give practical, gentle home-care steps "
            "and clear warning signs for when to see a doctor. Never give a confirmed diagnosis or name medicines/doses."
            + offer + cue + " " + safety,
        )

    # Check for cardiac warning with gastric symptoms before routine routing
    has_gastric_complaint = state.complaints and any(c.key == "gastric" for c in state.complaints.values())
    cardiac_warning = has_gastric_complaint and state.complaints["gastric"].data.get("cardiac_warning", False) if has_gastric_complaint else False

    if cardiac_warning and not state.urgent_delivered:
        state.urgent_delivered = True
        subj_desc = state.subject_label or "the user"
        return (
            "URGENT_ADVICE",
            f"Warn kindly and clearly that {subj_desc}'s symptoms may indicate a cardiac event. "
            "Please seek emergency medical assessment now. Call 112 or 108 immediately. "
            "Do not delay - every minute counts for potential heart issues.",
        )

    nxt = _next_question(state)
    if nxt:
        slot, target = nxt
        state.pending_slot, state.pending_target = slot, target
        state.pending_question = _question_for(state, slot, target)
        if slot not in {"warning", "conditions", "symptoms"}:
            state.complaint_questions += 1
        comfort_hint = ""
        if state.asked_what_to_do:
            comfort_hint = (
                f" Because the user asked what to do for {subj_desc}, include 1 brief, safe comfort/safety step first "
                "(e.g., rest, light comfortable clothes, small sips of water if not fluid-restricted, and watching for warning signs), "
            )
        return (
            "INTAKE_" + slot.upper(),
            f"Refer consistently to {subj_desc} (never switch to 'you' if asking about a family member). "
            "Acknowledge what was just shared in one warm, natural sentence." + cue + comfort_hint +
            f' Then ask ONLY this ONE clear, open-ended question, rephrased naturally (avoid listing multiple-choice options): "{state.pending_question}". '
            "Vary your opening naturally, keep sentences short for voice and text, and include no diagnosis, no medicine names, and no second question. " + safety,
        )

    state.pending_slot = state.pending_target = None
    if not state.guidance_given:
        state.guidance_given = True
        state.remedies_offered = True
        names = " and ".join(c.label for c in state.complaints.values() if not c.resolved) or "their symptoms"
        return (
            "COMPLETE_GUIDANCE",
            f"In 1-2 short sentences (no bullet lists), using ONLY the retrieved notes, briefly mention the possible type for {subj_desc}'s {names} cautiously "
            "(for example: 'Your symptoms may be consistent with a tension-type headache.', never as a confirmed diagnosis), "
            "give 1 short basic suggestion (like rest and staying hydrated), and end with: 'Would you like some home remedies?' "
            "Do not repeat symptom history or add food suggestions. Do not name medicines or doses." + cue + " " + safety,
        )
    return (
        "FOLLOW_UP",
        f"Answer the user's latest question directly for {subj_desc} in ONE simple, warm everyday sentence using ONLY the retrieved notes. "
        "Do not repeat earlier advice or food ideas." + cue + " " + safety,
    )


def format_state_for_prompt(state: PatientConsultationState, stage: str, next_action: str) -> str:
    if state.subject_relation != "self" and state.subject_label:
        subj_line = (
            f"CONSULTATION FOR: {state.subject_label} "
            f"(pronouns: {state.subject_pronoun}/{state.subject_possessive}/{state.subject_object}). "
            f"Always refer to {state.subject_label} — do NOT address the user as if they personally have the symptoms."
        )
    else:
        subj_line = "CONSULTATION FOR: the user themselves (you/your)."

    lines = [
        f"CONSULTATION STAGE: {stage}",
        f"REQUIRED NEXT STEP: {next_action}",
        subj_line,
        f"Patient profile/context: age {state.age or 'unknown'}, gender {state.gender or 'unknown'}",
    ]
    if state.subject_age_group == "child":
        lines.append("SAFETY: Patient is a child — be extra cautious, highlight child warning signs (high fever, lethargy, poor fluid intake, fast breathing), and recommend prompt pediatric evaluation when appropriate.")
    elif state.subject_age_group == "elderly":
        lines.append("SAFETY: Patient is an older adult — recommend earlier medical review for persistent symptoms or warning signs.")
    for c in state.complaints.values():
        facts = ", ".join(f"{k}: {v}" for k, v in c.data.items() if not k.startswith("_"))
        lines.append(f"Complaint - {c.label}{' (resolved)' if c.resolved else ''}: {facts or 'no details yet'}")
    if state.temperature:
        lines.append(f"Temperature: {state.temperature}")
    if state.glucose:
        lines.append(f"Blood sugar: {state.glucose}")
    lines.append(f"Existing conditions: {', '.join(state.conditions) or 'none reported'}")
    lines.append(f"Medicines mentioned: {', '.join(state.medicines) or 'none reported'}")
    lines.append(f"Allergies: {', '.join(state.allergies) or 'none reported'}")
    if state.other_notes:
        lines.append("Other notes from user: " + " | ".join(state.other_notes[-2:]))
    if state.emotional_cue:
        lines.append(f"Emotional cue: {state.emotional_cue}")
    if state.uploaded_skin_photo:
        lines.append(f"Uploaded skin photo clues: {state.uploaded_skin_photo}")
    for rec in state.uploaded_medical_records[-3:]:
        lines.append(f"Uploaded {rec.get('recordType', 'record')} ({rec.get('title', '')}): {rec.get('summary', '')}")
    if state.asked_questions:
        lines.append("Questions already asked (do not repeat unless clarifying): " + " | ".join(state.asked_questions[-4:]))
    if state.guidance_given:
        lines.append("Guidance was already given earlier in this conversation.")
    if state.food_given:
        lines.append("Food ideas were already given earlier.")
    for note in patient_safety_notes(state):
        lines.append("SAFETY: " + note)

    fluid_conds = [c for c in state.conditions if any(k in c.lower() for k in ("kidney", "renal", "heart", "cardiac", "liver"))]
    if fluid_conds:
        cond_names = " and ".join(c.lower() for c in fluid_conds)
        lines.append(
            f"SAFETY: Patient has {cond_names}. Acknowledge ALL reported conditions ({cond_names}). "
            "NEVER recommend extra water, cold water, ORS, juices, or potassium-rich foods automatically ? ALL fluids count toward their daily limit. "
            "NEVER recommend NSAID painkillers without doctor guidance. "
            f"Dietary/fluid restriction status: {state.renal_restrictions_status}. "
            "Explain clearly that their doctor should guide safe daily fluid and food limits."
        )
    if (state.active_topic == "fever" or "fever" in state.complaints) and stage == "COMPLETE_GUIDANCE" and not state.guidance_given:
        lines.append(
            "SAFETY: Do NOT diagnose or assume the fever is viral. Mention briefly that fever can have different causes "
            "and cannot be confirmed from temperature alone."
        )
    return "\n".join(lines)


# ==========================================================
# ENHANCED EMOTION LEADS AND NATURAL ACKNOWLEDGMENTS
# ==========================================================

_EMOTION_LEADS = {
    "fear": [
        "That sounds worrying. Let's take this one step at a time together.",
        "I understand - it can feel scary when you're unwell. I'm here with you.",
        "It's okay to feel worried. Let's go through this carefully, one question at a time.",
        "It's completely normal to feel worried. We'll figure this out together, slowly and carefully.",
    ],
    "pain": [
        "I'm sorry you're in so much pain. Let me understand how severe it feels and what might help most.",
        "That sounds really uncomfortable. Tell me more about the pain so I can understand it better.",
        "I'm sorry you're hurting. Let's see what we can figure out about your pain.",
        "That sounds really painful. Let me understand the details so we can help you feel better.",
    ],
    "alone": [
        "I'm sorry you're feeling alone. I'm here to listen and help you through this.",
        "You matter, and I'm here with you. Let's work through this together.",
        "I'm listening. You're not alone in understanding what's happening with your health.",
        "I'm here with you. Let's take this one step at a time.",
    ],
    "sad": [
        "I'm sorry you're feeling this way. I'm here to listen.",
        "That sounds heavy. I'm sorry you're carrying that weight.",
        "Sounds like you're having a tough time. I'm here to help however I can.",
        "I understand. Let's take things gently from here.",
    ],
}

_NATURAL_ACKNOWLEDGMENTS = [
    "I see what you're describing.",
    "Thank you for explaining that.",
    "Got it, that helps.",
    "Oh, I see.",
    "That makes sense.",
    "I'm following along.",
    "That sounds uncomfortable.",
]

_HEALTH_INFO_ACKS = {
    "condition": "Thank you for telling me about your health condition. I'll keep it in mind as we talk.",
    "medicine": "Thanks for letting me know about your medication. I've noted that.",
    "allergy": "Got it, I've noted your allergy.",
    "temperature": "Okay.",
    "glucose": "I've noted your blood sugar reading. Let's understand how that relates to what you're feeling.",
}

_UNWELL_RESPONSES = [
    "I'm sorry you're not feeling well. Let's understand what's happening together.",
    "I'm sorry to hear you're unwell. I'm here, and we'll figure this out together.",
    "Sorry you're not feeling your best. Let's take this slowly and understand what's going on.",
    "I'm sorry you're feeling off. Let's start by understanding what's bothering you most.",
]

_GENERIC_LEADS = _NATURAL_ACKNOWLEDGMENTS


def _fever_is_real(temp: str) -> bool:
    m = re.match(r"(\d+(?:\.\d)?)°([FC])", temp)
    if not m:
        return False
    v = float(m.group(1))
    return v >= 100.4 if m.group(2) == "F" else v >= 38.0


def _lead_in(state: PatientConsultationState) -> str:
    """Generate a contextual, warm, subject-aware lead-in without repetition."""
    svars = subject_format_vars(state)
    subj = svars["subj"]
    is_family = state.subject_relation != "self" and bool(state.subject_label)

    if state.emotional_cue == "fear":
        if is_family:
            options = [
                f"It's very natural to feel worried when {subj} isn't feeling well. Let's check {svars['poss']} symptoms gently step by step.",
                f"It's natural to feel worried about {subj}. Let's take a calm look at what's happening so we know what to do next.",
            ]
        else:
            options = _EMOTION_LEADS["fear"]
    elif state.emotional_cue in _EMOTION_LEADS:
        options = _EMOTION_LEADS[state.emotional_cue]
    elif state.active_topic == "general_unwell" and not state.complaints and state.turn_count <= 2:
        options = (
            [f"I'm sorry {subj} isn't feeling well. Let's check what's bothering {svars['obj']} most."]
            if is_family else _UNWELL_RESPONSES[:2]
        )
    elif state.new_facts:
        kind, _value = state.new_facts[0]
        if kind == "complaint":
            names = " and ".join(v for k, v in state.new_facts if k == "complaint")
            if is_family:
                options = [
                    f"I'm sorry {subj} is feeling unwell.",
                    f"Thank you for letting me know {subj} has {names}.",
                ]
            else:
                options = [
                    "That sounds uncomfortable.",
                    "I'm sorry you're feeling unwell.",
                ]
        elif kind == "condition":
            options = [_HEALTH_INFO_ACKS["condition"]]
        elif kind == "medicine":
            options = [_HEALTH_INFO_ACKS["medicine"]]
        elif kind == "allergy":
            options = [_HEALTH_INFO_ACKS["allergy"]]
        elif kind == "temperature":
            options = [_HEALTH_INFO_ACKS["temperature"]]
        elif kind == "glucose":
            options = [_HEALTH_INFO_ACKS["glucose"]]
        elif kind == "breathing_emergency":
            options = [
                f"Breathing symptoms are important to check right away. {svars['subj_is_cap']} having trouble catching {svars['poss']} breath?",
            ]
        else:
            options = _GENERIC_LEADS
    else:
        options = _GENERIC_LEADS

    # Rotate through options fairly, avoiding repetition
    start = state.turn_count % len(options)
    for i in range(len(options)):
        choice = options[(start + i) % len(options)]
        if choice != state.last_lead:
            state.last_lead = choice
            return choice
    return options[0]


def build_deterministic_intake_reply(state: PatientConsultationState, stage: str) -> str:
    """Safe fallback wording (used when the LLM is unavailable or returns an invalid reply)."""
    svars = subject_format_vars(state)
    question = state.pending_question or _SLOT_QUESTIONS["symptoms"].format(**svars)
    comfort = ""
    if state.asked_what_to_do and not get_patient_restrictions(state)["fluid_restricted"]:
        if state.active_topic == "fever":
            comfort = (
                f"For now, keeping {svars['obj']} comfortable in light clothes and offering small sips of plain water or ORS can help. "
            )
        elif state.active_topic == "gastric":
            comfort = (
                f"For now, offering small sips of plain water and keeping {svars['obj']} upright for a little while after meals can help ease discomfort. "
            )
    text = f"{_lead_in(state)} {comfort}{question}".strip()
    if question not in state.asked_questions:
        state.asked_questions.append(question)
        del state.asked_questions[:-8]
    return text


def record_asked_question(state: PatientConsultationState) -> None:
    if state.pending_question and state.pending_question not in state.asked_questions:
        state.asked_questions.append(state.pending_question)
        del state.asked_questions[:-8]


# Preserve primary fever active_topic when user answers associated symptoms during fever triage
_orig_update_state_from_turn = update_state_from_turn


def update_state_from_turn(state, text: str, *args, **kwargs):
    prev_topic = (getattr(state, "active_topic", None) or "").strip().lower() if state is not None else ""
    res = _orig_update_state_from_turn(state, text, *args, **kwargs)
    if state is not None and re.search(
        r"\b(?:chest\s+pain|cannot\s+breathe|can't\s+breathe|throat\s+is\s+swelling|sweating\s+and\s+faintness|sudden\s+severe\s+headache)\b",
        text or "",
        re.I,
    ):
        state.emergency_active = True
    if (
        prev_topic == "fever"
        and state is not None
        and re.search(
            r"\b(?:body\s*pain|body\s*pains|body\s*ache|chills|shivering|sore\s*throat|headache|weakness|fatigue)\b",
            text or "",
            re.I,
        )
    ):
        state.active_topic = "fever"
    # Clear conditions pending_slot on explicit negative reply
    if state.pending_slot == "conditions" and re.fullmatch(
        r"\s*(no|nope|none|nothing|nil|nah|no\s+conditions|no\s+allergies)\s*[.!?]*\s*",
        (text or "").lower(),
    ):
        if hasattr(state, "conditions_checked"):
            state.conditions_checked = True
        if hasattr(state, "asked_slots") and isinstance(state.asked_slots, set):
            state.asked_slots.add("conditions")
        if hasattr(state, "asked_questions") and isinstance(state.asked_questions, list) and "conditions" not in state.asked_questions:
            state.asked_questions.append("conditions")
        state.pending_slot = None
    return res

def classify_asr_short_reply(text: str) -> str:
    """Classify short/ambiguous speech-recognition replies without misinterpreting them as symptoms."""
    cleaned = re.sub(r"[^a-z\s]", " ", (text or "").lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in {"sq", "yes you", "please", "pls", "um", "uh"}:
        return "ambiguous_asr"
    if cleaned in {"maybe", "not sure", "unsure", "i think so"}:
        return "uncertain"
    if cleaned in {"no", "nope", "none", "nothing", "nah"}:
        return "negative"
    if cleaned in {"yes", "yeah", "yep", "ok", "okay"}:
        return "affirmative"
    return "content"
