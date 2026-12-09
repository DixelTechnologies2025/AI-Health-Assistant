from __future__ import annotations

import re
from dataclasses import dataclass, field

EMERGENCY_SCRIPT = (
    "This sounds serious, and I want you to get help right now. "
    "Please call 112 or your local emergency service. "
    "In India, you can also try 108 for an ambulance. "
    "Ask someone nearby to stay with you."
)

EYE_CHEMICAL_SCRIPT = (
    "Rinse your eye gently with clean running water right away for at least 20 minutes, "
    "and get emergency medical help immediately. Please call 112 or 108 if you need urgent transport."
)

LOW_SUGAR_SCRIPT = (
    "A blood sugar reading below 70 can be low blood sugar. "
    "If you are awake and can swallow safely, follow your low-sugar plan—commonly 15 grams of fast-acting glucose or sugar—"
    "and check your sugar again after 15 minutes. If you feel confused, shaky, or it stays low, get urgent medical help."
)

SELF_HARM_SCRIPT = (
    "I'm really sorry you're going through such a heavy moment, and I care about your safety. "
    "Are you in immediate danger right now? Please stay with someone you trust and reach out for immediate help—"
    "in India, you can call 112 for emergency support or 14416 for Tele-MANAS."
)


@dataclass
class SafetyResult:
    is_emergency: bool = False
    is_self_harm: bool = False
    urgent_type: str = ""
    reply_text: str = ""
    warning_signs: list[str] = field(default_factory=list)


_GENERAL_EMERGENCIES = [
    (r"\b(chest pain|chest tightness|pressure in (?:my )?chest)\b", "chest_pain"),
    (r"\b(can'?t breathe|cannot breathe|trouble breathing|difficulty breathing|shortness of breath|gasping)\b", "breathing_difficulty"),
    (r"\b(faint(?:ed|ing)?|passed out|unconscious|not waking up|seizure|convulsion)\b", "unconscious_or_seizure"),
    (r"\b(heavy bleeding|won'?t stop bleeding|vomiting blood|coughing blood|blood in vomit)\b", "severe_bleeding"),
    (r"\b(face droop|slurred speech|one side weak|arm weakness|stroke)\b", "stroke_signs"),
    (r"\b(tongue swelling|throat swelling|swollen lips|anaphylaxis)\b", "severe_allergic_swelling"),
]

_EYE_CHEMICAL = [
    r"\b(chemical|acid|bleach|detergent|soap|splash|cleaner)\b.*\b(eye|eyes)\b",
    r"\b(eye|eyes)\b.*\b(chemical|acid|bleach|detergent|splash)\b",
]

_EYE_URGENT = [
    r"\b(sudden loss of vision|cannot see|can'?t see|lost vision|vision loss)\b",
    r"\b(severe eye pain|eye injury|hit in the eye|sharp object in eye)\b",
]

_HEADACHE_URGENT = [
    r"\b(worst headache|sudden severe headache|thunderclap)\b",
    r"\b(headache|head pain)\b.*\b(stiff neck|weakness|slurred|confused|confusion|vision|head injury)\b",
]

_FEVER_URGENT = [
    r"\b(baby|newborn|infant)\b.*\b(fever|temperature|38|39|100\.4|101|102|103)\b",
    r"\b(fever|temperature)\b.*\b(stiff neck|confused|confusion|rash|breathing)\b",
]

_SELF_HARM = [
    r"\b(kill myself|end my life|suicide|suicidal|want to die|hurt myself|self[- ]harm)\b",
]


def evaluate_safety(text: str, topic: str | None = None) -> SafetyResult:
    t = (text or "").strip().lower()
    if not t:
        return SafetyResult()

    for pat in _SELF_HARM:
        if re.search(pat, t):
            return SafetyResult(True, True, "self_harm", SELF_HARM_SCRIPT, ["self_harm_risk"])

    for pat in _EYE_CHEMICAL:
        if re.search(pat, t):
            return SafetyResult(True, False, "eye_chemical", EYE_CHEMICAL_SCRIPT, ["chemical_eye_exposure"])

    for pat, label in _GENERAL_EMERGENCIES:
        if re.search(pat, t):
            return SafetyResult(True, False, label, EMERGENCY_SCRIPT, [label])

    for pat in _EYE_URGENT:
        if re.search(pat, t):
            return SafetyResult(True, False, "eye_emergency", EMERGENCY_SCRIPT, ["urgent_eye_warning"])

    for pat in _HEADACHE_URGENT:
        if re.search(pat, t):
            return SafetyResult(True, False, "headache_red_flag", EMERGENCY_SCRIPT, ["urgent_headache_warning"])

    for pat in _FEVER_URGENT:
        if re.search(pat, t):
            return SafetyResult(True, False, "fever_red_flag", EMERGENCY_SCRIPT, ["urgent_fever_warning"])

    if topic == "diabetes" or any(w in t for w in ("sugar", "glucose", "diabetes", "mg/dl")):
        m = re.search(r"\b(\d{2,3})\b", t)
        if m:
            val = int(m.group(1))
            if 20 <= val < 70:
                if any(w in t for w in ("unconscious", "seizure", "can't swallow", "cannot swallow")):
                    return SafetyResult(True, False, "severe_hypoglycemia", EMERGENCY_SCRIPT, ["severe_low_sugar"])
                return SafetyResult(True, False, "hypoglycemia_conscious", LOW_SUGAR_SCRIPT, ["low_sugar_below_70"])
            if val >= 300 and any(w in t for w in ("vomit", "vomiting", "breathing", "confused", "confusion", "weakness", "fruity")):
                return SafetyResult(True, False, "hyperglycemic_crisis", EMERGENCY_SCRIPT, ["high_sugar_crisis"])

    return SafetyResult()
