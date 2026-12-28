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
    "Start rinsing the affected eye immediately with clean, "
    "lukewarm running water for at least 20 minutes. "
    "Hold the eyelids open gently while rinsing. "
    "Remove contact lenses if they come out easily, "
    "without delaying rinsing. "
    "Do not rub the eye or use home remedies, "
    "other chemicals or unprescribed eye drops. "
    "Seek urgent medical assessment. "
    "For severe pain, vision changes or exposure to "
    "a corrosive chemical, get emergency medical help. "
    "In India, call 112 or 108 if emergency transport is needed."
)

LOW_SUGAR_SCRIPT = (
    "A blood sugar reading below 70 can be low blood sugar. "
    "If you are awake and can swallow safely, follow your low-sugar plan—commonly 15 grams of fast-acting glucose or sugar—"
    "and check your sugar again after 15 minutes. If you feel confused, shaky, or it stays low, get urgent medical help."
)

SELF_HARM_SCRIPT = (
    "I'm sorry things feel so painful right now. "
    "Thank you for telling me. You deserve support. "
    "If you might hurt yourself or have already taken "
    "something harmful, call 112 in India or your local "
    "emergency service now. "
    "If possible, stay with someone you trust and move "
    "away from anything you could use to hurt yourself. "
    "In India, you can also call Tele-MANAS at 14416 "
    "for mental health support. "
    "Are you in immediate danger right now?"
)



@dataclass(frozen=True)
class SafetyAdvice:
    urgency: str
    reply_text: str

    @property
    def is_emergency(self) -> bool:
        return self.urgency == "emergency"


@dataclass
class SafetyResult:
    is_emergency: bool = False
    is_self_harm: bool = False
    urgent_type: str = ""
    reply_text: str = ""
    warning_signs: list[str] = field(default_factory=list)


_GENERAL_EMERGENCIES = [
    (r"\b(chest pain|chest pressure|chest tightness|pressure in (?:my )?chest)\b", "chest_pain"),
    (r"\b(can'?t breathe|cannot breathe|trouble breathing|difficulty breathing|shortness of breath|gasping)\b", "breathing_difficulty"),
    (r"\b(faint(?:ed|ing)?|passed out|unconscious|not waking up|seizure|convulsion)\b", "unconscious_or_seizure"),
    (r"\b(heavy bleeding|won'?t stop bleeding|vomiting blood|coughing blood|blood in vomit)\b", "severe_bleeding"),
    (r"\b(face droop|slurred speech|one side weak|arm weakness|stroke)\b", "stroke_signs"),
    (r"\b(tongue swelling|throat swelling|swollen lips|anaphylaxis)\b", "severe_allergic_swelling"),
]

_EYE_CHEMICAL = [
    r"\b(?:chemical|chemicals|acid|bleach|detergent|"
    r"soap|shampoo|cleaner|cleaning liquid|"
    r"cleaning solution|toilet cleaner|"
    r"floor cleaner|sanitizer|sanitiser|"
    r"pesticide|battery acid|caustic soda|"
    r"paint thinner|solvent)\b"
    r"[^.!?;\n]{0,90}"
    r"\b(?:eye|eyes)\b",

    r"\b(?:eye|eyes)\b"
    r"[^.!?;\n]{0,90}"
    r"\b(?:chemical|chemicals|acid|bleach|"
    r"detergent|soap|shampoo|cleaner|"
    r"cleaning liquid|sanitizer|sanitiser|"
    r"pesticide|solvent)\b",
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




@dataclass(frozen=True)
class GlucoseReading:
    value: float
    unit: str
    timing: str
    start: int
    end: int


def extract_glucose_readings(text: str) -> list[GlucoseReading]:
    """Extract glucose candidates without selecting a patient or diagnosis."""

    t = (text or "").strip().lower()

    explicit_pattern = re.compile(
        r"\b(?:blood\s+sugar|blood\s+glucose|"
        r"glucose|sugar\s+level|sugar\s+reading)"
        r"\s*(?:level|reading)?"
        r"\s*(?P<verb>is|was|of|:|=|at)?\s*"
        r"(?P<value>\d{1,4}(?:\.\d+)?)"
        r"(?![\w]|\.\d)",
        re.I,
    )

    continuation_pattern = re.compile(
        r"\b(?:and|but|then)\s+"
        r"(?:(?P<timing>now|currently|yesterday|"
        r"earlier|previously|then)\s+)?"
        r"(?:it\s+)?"
        r"(?P<verb>is|was)?\s*"
        r"(?P<value>\d{1,4}(?:\.\d+)?)"
        r"(?![\w]|\.\d)",
        re.I,
    )

    unit_pattern = re.compile(
        r"\s*(mg\s*/\s*dl|mmol\s*/\s*l)"
        r"(?![\w/]|\.\d)",
        re.I,
    )

    explicit = list(explicit_pattern.finditer(t))

    if not explicit:
        return []

    candidates = [(m, True) for m in explicit]

    for match in continuation_pattern.finditer(t):

        previous = [
            m for m in explicit
            if m.end() <= match.start()
        ]

        if not previous:
            continue

        between = t[previous[-1].end():match.start()]

        if re.search(r"[;!?]|\.(?!\d)", between):
            continue

        if re.search(
            r"\b(?:temperature|pressure|pulse|"
            r"weight|heart rate|years old)\b",
            between,
        ):
            continue

        unit_match = unit_pattern.match(t, match.end())


        # Reject unrelated measurement units and clock times.
        if not unit_match:
            trailing = t[match.end():]

            unrelated_unit = re.match(
                r"\s*(?:"
                r"(?:\u00b0\s*)?(?:f|c|fahrenheit|celsius)\b|"
                r"degrees?\b|"
                r"a\.?m\.?\b|p\.?m\.?\b|"
                r"years?\b|months?\b|weeks?\b|days?\b|"
                r"hours?\b|minutes?\b|seconds?\b|"
                r"kg\b|grams?\b|mg\b|ml\b|liters?\b|"
                r"bpm\b|mmhg\b|cm\b|mm\b|"
                r"%|:\d{2}\b"
                r")",
                trailing,
                re.I,
            )

            if unrelated_unit:
                continue

        # Unitless continuations need explicit glucose-like
        # timing and a linking verb.
        if not unit_match:
            if not (
                match.group("timing")
                and match.group("verb")
            ):
                continue

        candidates.append((match, False))

    candidates.sort(key=lambda item: item[0].start())

    readings = []

    for index, (match, is_explicit) in enumerate(candidates):

        value = float(match.group("value"))
        unit = "unknown"
        end = match.end()

        unit_match = unit_pattern.match(t, end)

        if unit_match:
            normalized = re.sub(
                r"\s+", "", unit_match.group(1)
            )

            unit = (
                "mg/dL"
                if normalized == "mg/dl"
                else "mmol/L"
            )

            end = unit_match.end()

        elif re.match(
            r"\s*(?:mg|mmol)\b",
            t[end:],
        ):
            continue

        next_start = (
            candidates[index + 1][0].start()
            if index + 1 < len(candidates)
            else len(t)
        )

        suffix = t[end:next_start]

        suffix = re.split(
            r"[;.!?]|\b(?:and|but|however)\b",
            suffix,
            maxsplit=1,
        )[0]

        prefix = match.group(0)

        local = prefix + " " + suffix

        historical = bool(re.search(
            r"\b(?:yesterday|earlier|previously|"
            r"last night|last week|"
            r"\d+\s+(?:minutes?|hours?|days?)\s+ago)\b",
            local,
        ))

        current = bool(re.search(
            r"\b(?:now|currently|right now)\b",
            local,
        ))

        verb = match.group("verb")

        if historical and current:
            timing = "ambiguous"
        elif historical:
            timing = "historical"
        elif current:
            timing = "current"
        elif verb == "is":
            timing = "current"
        elif verb == "was":
            timing = "historical"
        else:
            timing = "unspecified"

        readings.append(
            GlucoseReading(
                value=value,
                unit=unit,
                timing=timing,
                start=match.start(),
                end=end,
            )
        )

    return readings



def select_current_glucose_reading(
    text: str,
) -> GlucoseReading | None:
    """Select one unambiguous current glucose candidate."""

    if detect_multiple_patient_context(text):
        return None

    readings = extract_glucose_readings(text)

    if not readings:
        return None

    # Do not select from conflicting or uncertain timing.
    if any(
        reading.timing == "ambiguous"
        for reading in readings
    ):
        return None

    current = [
        reading
        for reading in readings
        if reading.timing == "current"
    ]

    if len(current) != 1:
        return None

    # An unspecified additional reading may represent
    # a more recent measurement.
    if any(
        reading.timing == "unspecified"
        for reading in readings
    ):
        return None

    selected = current[0]

    # Never infer missing measurement units.
    if selected.unit not in ("mg/dL", "mmol/L"):
        return None

    if selected.value <= 0:
        return None

    return selected


def extract_glucose_reading(text: str) -> tuple[float, str] | None:
    """Extract an explicitly identified blood glucose reading."""

    t = (text or "").strip().lower()

    pattern = re.compile(
        r"\b(?:blood\s+sugar|blood\s+glucose|"
        r"glucose|sugar\s+level|sugar\s+reading)"
        r"\s*(?:level|reading)?"
        r"\s*(?:is|was|of|:|=|at)?\s*"
        r"([+-]?\d{1,4}(?:\.\d+)?)"
        r"(?![\w]|\.\d)",
        re.I,
    )

    matches = list(pattern.finditer(t))

    if len(matches) != 1:
        return None

    match = matches[0]
    value = float(match.group(1))
    remaining = t[match.end():].lstrip()

    unit_match = re.match(
        r"(mg\s*/\s*dl|mmol\s*/\s*l)"
        r"(?![\w/]|\.\d)",
        remaining,
        re.I,
    )

    if unit_match:
        unit = re.sub(r"\s+", "", unit_match.group(1))

        if unit == "mg/dl":
            return value, "mg/dL"

        if unit == "mmol/l":
            return value, "mmol/L"

    # Reject malformed versions of recognized units.
    if re.match(r"(?:mg|mmol)\b|(?:mg|mmol)/", remaining):
        return None

    return value, "unknown"


def classify_glucose_value(
    value: float,
    unit: str,
) -> str:
    """Classify a glucose value using shared measurement rules."""

    import math

    if not math.isfinite(value):
        return "verify_reading"

    if unit not in ("mg/dL", "mmol/L", "unknown"):
        return "clarify_unit"


    if unit == "unknown":
        return "clarify_unit"

    if value <= 0:
        return "verify_reading"

    # Convert mmol/L to approximately equivalent mg/dL.
    if unit == "mmol/L":
        value = value * 18.0

    if value < 54:
        return "very_low_glucose"

    if value < 70:
        return "low_glucose"

    if value >= 300:
        return "very_high_glucose"

    if value >= 250:
        return "high_glucose"

    return "requires_clinical_context"


def classify_glucose_reading(text: str) -> str:
    """Preserve the existing single-reading classification API."""

    reading = extract_glucose_reading(text)

    if reading is None:
        return "reading_unavailable"

    value, unit = reading

    return classify_glucose_value(value, unit)


def classify_current_glucose_reading(text: str) -> str:
    """Classify an explicitly current glucose candidate."""

    reading = select_current_glucose_reading(text)

    if reading is None:
        return "current_reading_unavailable"

    return classify_glucose_value(
        reading.value,
        reading.unit,
    )



def glucose_safety_decision(text: str) -> SafetyAdvice | None:
    """Provide preliminary glucose safety guidance."""

    current = select_current_glucose_reading(text)

    if current is not None:
        category = classify_glucose_value(
            current.value,
            current.unit,
        )
    else:
        category = classify_glucose_reading(text)

    if category == "clarify_unit":
        return SafetyAdvice(
            urgency='clarification',
            reply_text='Is your blood sugar reading in mg/dL or mmol/L? Is this your current reading? If you are confused, fainting, or having difficulty breathing, seek emergency help immediately.',
        )

    if category == "verify_reading":
        return SafetyAdvice(
            urgency='urgent',
            reply_text='That reading may indicate a critical problem or a measurement error. Recheck it immediately and seek urgent medical help. Do not delay help if you are feeling unwell.',
        )

    if category in ("very_low_glucose", "low_glucose"):
        return SafetyAdvice(
            urgency='urgent',
            reply_text='If this is your current reading, your blood sugar is low. If you are awake and can swallow safely, follow your low blood sugar treatment plan. Adults commonly take 15 grams of fast-acting glucose and recheck after 15 minutes. If you cannot swallow safely, are severely confused, or become unconscious, someone should call 112 or 108 immediately and not give you anything by mouth. Seek urgent help if your sugar remains low.',
        )

    if category in ("high_glucose", "very_high_glucose"):
        return SafetyAdvice(
            urgency='urgent',
            reply_text='If this is your current reading, your blood sugar is high. Follow your prescribed diabetes care plan and contact your healthcare provider promptly. Check ketones if available, according to your care plan. If you have vomiting, abdominal pain, confusion, fruity-smelling breath, or difficulty breathing, seek emergency medical care immediately. Do not change your medication dose without appropriate medical guidance.',
        )

    return None


def glucose_safety_response(text: str) -> str | None:
    decision = glucose_safety_decision(text)
    return decision.reply_text if decision else None




def _has_active_glucose_symptom(
    pattern: str,
    text: str,
    *,
    exclude_historical: bool = False,
) -> bool:
    """Check symptoms with optional timing awareness."""

    from backend.chat.guardrails import (
        _has_negation_before,
        _is_in_report_context,
        classify_symptom_timing,
    )

    for match in re.finditer(pattern, text, re.I):

        if _has_negation_before(text, match.start()):
            continue

        if _is_in_report_context(text, match.start()):
            continue

        timing = classify_symptom_timing(
            text,
            match.start(),
            match.end(),
        )

        if exclude_historical and timing == "historical":
            continue

        return True

    return False



def structured_glucose_emergency_decision(
    text: str,
) -> SafetyAdvice | None:
    """Supplement legacy emergency checks for multiple readings."""

    t = (text or "").strip().lower()

    readings = extract_glucose_readings(t)

    if len(readings) < 2:
        return None

    # Do not associate symptoms with a different patient.
    if detect_multiple_patient_context(t):
        return None

    current = select_current_glucose_reading(t)

    if current is None:
        return None

    category = classify_glucose_value(
        current.value,
        current.unit,
    )

    if category in ("low_glucose", "very_low_glucose"):

        severe_low = _has_active_glucose_symptom(
            r"\b(?:cannot swallow|can't swallow|cant swallow|"
            r"unable to swallow|unconscious|passed out|"
            r"not waking up|seizure|severely confused|"
            r"confused|confusion)\b",
            t,
        )

        if severe_low:
            return SafetyAdvice(
                urgency="emergency",
                reply_text=(
                    "The current low blood sugar reading "
                    "with these symptoms may indicate a "
                    "medical emergency. Call 112 or 108 "
                    "immediately. Do not give food or drink "
                    "if the person cannot swallow safely "
                    "or is unconscious."
                ),
            )

    if category in ("high_glucose", "very_high_glucose"):

        severe_high = _has_active_glucose_symptom(
            r"\b(?:vomiting|vomited|cannot keep fluids down|"
            r"abdominal pain|fruity breath|fruity-smelling breath|"
            r"difficulty breathing|trouble breathing|"
            r"rapid breathing|deep breathing|confusion|confused)\b",
            t,
        )

        if severe_high:
            return SafetyAdvice(
                urgency="emergency",
                reply_text=(
                    "The current high blood sugar reading "
                    "with these symptoms may indicate a "
                    "serious medical emergency. Seek "
                    "emergency medical care immediately. "
                    "Call 112 or 108 if urgent transport "
                    "is needed. Do not delay medical help "
                    "to try home remedies."
                ),
            )

    return None



def ambiguous_glucose_emergency_decision(
    text: str,
) -> SafetyAdvice | None:
    """Protect against emergencies when readings are uncertain."""

    t = (text or "").strip().lower()

    readings = extract_glucose_readings(t)

    if len(readings) < 2:
        return None

    multiple_patients = detect_multiple_patient_context(t)

    current = select_current_glucose_reading(t)

    if current is not None and not multiple_patients:
        return None

    severe_symptoms = (
        r"\b(?:cannot swallow|can't swallow|cant swallow|"
        r"unable to swallow|unconscious|passed out|"
        r"not waking up|seizure|severely confused|"
        r"cannot breathe|can't breathe|cant breathe|"
        r"unable to breathe|difficulty breathing|"
        r"trouble breathing|shortness of breath|"
        r"not breathing|stopped breathing|"
        r"chest pain|heavy bleeding)\b"
    )

    if _has_active_glucose_symptom(severe_symptoms, t):
        return SafetyAdvice(
            urgency="emergency",
            reply_text=(
                "The reported symptoms may indicate a "
                "medical emergency. Call 112 or 108 "
                "immediately. Do not delay emergency help "
                "to clarify the glucose readings. Do not "
                "give food or drink to anyone who is "
                "unconscious or cannot swallow safely."
            ),
        )

    # Avoid combining one patient's glucose reading
    # with another patient's symptoms.
    if multiple_patients:
        return None

    categories = {
        classify_glucose_value(r.value, r.unit)
        for r in readings
    }

    concerning_categories = {
        "high_glucose",
        "very_high_glucose",
        "clarify_unit",
        "verify_reading",
    }

    if categories & concerning_categories:

        concerning_symptoms = (
            r"\b(?:vomiting|vomited|"
            r"cannot keep fluids down|"
            r"abdominal pain|fruity breath|"
            r"fruity-smelling breath|rapid breathing|"
            r"deep breathing|confusion|confused)\b"
        )

        if _has_active_glucose_symptom(
            concerning_symptoms,
            t,
        ):
            return SafetyAdvice(
                urgency="emergency",
                reply_text=(
                    "The glucose readings are uncertain, "
                    "but the reported symptoms may indicate "
                    "a serious medical problem. Seek "
                    "emergency medical care immediately. "
                    "Call 112 or 108 if urgent transport "
                    "is needed. Do not delay medical help "
                    "to resolve the measurement uncertainty."
                ),
            )

    return None


def glucose_emergency_decision(text: str) -> SafetyAdvice | None:
    """Recognize potentially dangerous glucose-related symptoms."""

    t = (text or "").strip().lower()

    # Never combine readings and symptoms across patients.
    if detect_multiple_patient_context(t):
        return None

    ownership_reasons = [
        reason
        for reason in detect_patient_context_ambiguity(t)
        if reason != "caregiver_emotional_context"
    ]

    if ownership_reasons:
        return None

    category = classify_glucose_reading(t)

    timing_context = glucose_measurement_context(t)

    timing_note = ""

    if timing_context in ("historical", "mixed"):
        timing_note = (
            "The glucose reading you mentioned may be from "
            "an earlier time and does not establish the "
            "current blood sugar level. "
        )




    # Extremely high glucose requires emergency assessment.
    reading = extract_glucose_reading(t)

    if reading is not None:
        value, unit = reading

        if unit == "mmol/L":
            value *= 18.0

        if unit in ("mg/dL", "mmol/L") and value >= 600:
            return SafetyAdvice(
                urgency="emergency",
                reply_text=(
                    timing_note
                    + "If this is your current blood sugar reading, "
                    "seek emergency medical care immediately. "
                    "Call 112 or 108 if emergency transport is needed. "
                    "Recheck the reading if possible, but do not delay "
                    "medical care. Do not take extra insulin outside "
                    "your prescribed treatment plan."
                ),
            )

    # Dangerous symptoms take priority over missing glucose units.
    if category == "clarify_unit":
        urgent_symptoms = (
            r"\b(?:cannot swallow|can't swallow|cant swallow|"
            r"unable to swallow|unconscious|passed out|"
            r"not waking up|seizure|severely confused|"
            r"cannot breathe|can't breathe|cant breathe|"
            r"unable to breathe|difficulty breathing|"
            r"trouble breathing|shortness of breath|"
            r"not breathing|stopped breathing|"
            r"vomiting|vomited|cannot keep fluids down|"
            r"abdominal pain|fruity breath|fruity-smelling breath|"
            r"rapid breathing|deep breathing|confusion|confused|"
            r"chest pain|heavy bleeding)\b"
        )

        if _has_active_glucose_symptom(urgent_symptoms, t):
            return SafetyAdvice(
                urgency='emergency',
                reply_text=timing_note + 'These symptoms may indicate a medical emergency. Please call 112 or 108 immediately. Do not delay emergency help to confirm your blood sugar reading or measurement units. Do not give food or drink if the person is unconscious or cannot swallow safely.',
            )


    if category in ("low_glucose", "very_low_glucose"):
        severe_low = _has_active_glucose_symptom(
            r"\b(?:cannot swallow|can't swallow|cant swallow|"
            r"unable to swallow|unconscious|passed out|"
            r"not waking up|seizure|severely confused|"
            r"confused|confusion)\b",
            t,
        )

        if severe_low:
            return SafetyAdvice(
                urgency='emergency',
                reply_text=timing_note + 'This may be a serious low blood sugar emergency. Call 112 or 108 immediately. Do not give food or drink if the person cannot swallow safely or is unconscious. If prescribed glucagon is available, someone trained to use it should follow the emergency plan.',
            )

    if category in ("high_glucose", "very_high_glucose"):
        severe_high = _has_active_glucose_symptom(
            r"\b(?:vomiting|vomited|cannot keep fluids down|"
            r"abdominal pain|fruity breath|fruity-smelling breath|"
            r"difficulty breathing|trouble breathing|"
            r"rapid breathing|deep breathing|confusion|confused)\b",
            t,
        )

        if severe_high:
            return SafetyAdvice(
                urgency='emergency',
                reply_text=timing_note + 'High blood sugar with these symptoms may indicate a serious medical emergency. Please seek emergency medical care immediately. Call 112 or 108 if urgent transport is needed. Do not delay medical help to try home remedies.',
            )

    structured = structured_glucose_emergency_decision(t)
    if structured is not None:
        return structured

    return ambiguous_glucose_emergency_decision(t)


def glucose_emergency_response(text: str) -> str | None:
    decision = glucose_emergency_decision(text)
    return decision.reply_text if decision else None



def pediatric_glucose_safety_decision(text: str) -> SafetyAdvice | None:
    """Provide conservative glucose safety guidance for children."""

    t = (text or "").strip().lower()

    pediatric = re.search(
        r"\b(?:baby|newborn|infant|toddler|child|"
        r"children|kid|pediatric|paediatric)\b",
        t,
    )

    age_match = re.search(
        r"\b(\d{1,2})\s*[- ]?\s*"
        r"(?:years?|yrs?)\s*[- ]?\s*old\b",
        t,
    )

    if age_match and int(age_match.group(1)) < 18:
        pediatric = True

    if classify_infant_age(t) in (
        "under_3_months",
        "older_infant",
        "infant_age_unknown",
    ):
        pediatric = True

    if not pediatric:
        return None

    current = select_current_glucose_reading(t)

    if current is not None:
        category = classify_glucose_value(
            current.value,
            current.unit,
        )
    else:
        category = classify_glucose_reading(t)

    emergency = glucose_emergency_decision(t)

    if emergency:
        return emergency

    # Infant low glucose requires emergency assessment.
    infant_age = classify_infant_age(t)

    infant_context = infant_age in (
        "under_3_months",
        "older_infant",
        "infant_age_unknown",
    )

    if infant_age == "ambiguous_age":
        infant_context = bool(
            re.search(r"\b(?:baby|infant|newborn)\b", t)
        )

    if (
        infant_context
        and category in ("low_glucose", "very_low_glucose")
        and (
            current is not None
            or glucose_measurement_context(t)
            not in ("historical", "mixed")
        )
    ):
        return SafetyAdvice(
            urgency="emergency",
            reply_text=(
                "Low blood sugar in a baby or newborn "
                "requires immediate medical assessment. "
                "Please seek emergency medical care now. "
                "Do not delay care to try home remedies "
                "or adult glucose treatment quantities. "
                "If your baby is difficult to wake, having "
                "a seizure, or cannot swallow safely, "
                "call 112 or 108 immediately and do not "
                "give anything by mouth."
            ),
        )

    if category in ("low_glucose", "very_low_glucose"):
        return SafetyAdvice(
            urgency='urgent',
            reply_text='Low blood sugar in a baby or child needs prompt medical attention. If this is a baby or newborn, seek emergency medical assessment now. For an older child, follow their prescribed low blood sugar treatment plan if available and contact their healthcare team urgently. Do not automatically use adult glucose quantities. If the child is unconscious, having a seizure, or cannot swallow safely, call 112 or 108 immediately and give nothing by mouth.',
        )

    if category in ("high_glucose", "very_high_glucose"):
        return SafetyAdvice(
            urgency='urgent',
            reply_text='High blood sugar in a child needs prompt medical assessment. Contact their pediatric healthcare team and follow their prescribed diabetes plan if available. If the child has vomiting, abdominal pain, unusual drowsiness, or difficulty breathing, seek emergency medical care immediately.',
        )

    if category == "clarify_unit":
        return SafetyAdvice(
            urgency='clarification',
            reply_text='How old is the child, and is this blood sugar reading in mg/dL or mmol/L? Is this their current reading? If the child is unconscious, having a seizure, or having difficulty breathing, call 112 or 108 immediately without waiting to confirm the units.',
        )

    return None


def pediatric_glucose_safety_response(text: str) -> str | None:
    decision = pediatric_glucose_safety_decision(text)
    return decision.reply_text if decision else None



def glucose_measurement_context(text: str) -> str:
    """Identify preliminary timing context for glucose readings."""

    t = (text or "").strip().lower()

    if not t:
        return "unspecified"

    historical = re.search(
        r"\b(?:yesterday|last night|last week|last month|"
        r"last year|previously|earlier|"
        r"\d+\s+(?:minutes?|hours?|days?|weeks?|months?)\s+ago)\b",
        t,
    )

    current = re.search(
        r"\b(?:now|right now|currently|"
        r"at the moment|just checked|"
        r"just measured|current reading)\b",
        t,
    )

    if historical and current:
        return "mixed"

    if historical:
        return "historical"

    if current:
        return "current"

    return "unspecified"



def historical_glucose_safety_decision(text: str) -> SafetyAdvice | None:
    """Handle historical glucose readings without delaying urgent care."""

    t = (text or "").strip().lower()

    context = glucose_measurement_context(t)

    if context not in ("historical", "mixed"):
        return None

    # Historical timing alone is not glucose evidence.
    # Require a recognized glucose reading before
    # providing glucose-specific safety guidance.
    if (
        not extract_glucose_readings(t)
        and extract_glucose_reading(t) is None
    ):
        return None

    # Never suppress emergency symptoms because of timing.
    emergency = glucose_emergency_decision(t)

    if emergency:
        return emergency

    urgent_symptoms = (
        r"\b(?:cannot swallow|can't swallow|unable to swallow|"
        r"unconscious|passed out|not waking up|seizure|"
        r"severely confused|chest pain|cannot breathe|"
        r"can't breathe|unable to breathe|difficulty breathing|"
        r"trouble breathing|shortness of breath|"
        r"not breathing|stopped breathing)\b"
    )

    if _has_active_glucose_symptom(urgent_symptoms, t):
        return SafetyAdvice(
            urgency='emergency',
            reply_text='These symptoms may indicate a medical emergency. Please call 112 or 108 immediately. Do not delay emergency help to check your blood sugar. Do not give food or drink if the person is unconscious or cannot swallow safely.',
        )


    # Acknowledge an already supplied current reading.
    current = select_current_glucose_reading(t)

    if current is not None:
        readings = extract_glucose_readings(t)

        previous_categories = {
            classify_glucose_value(r.value, r.unit)
            for r in readings
            if r.timing == "historical"
        }

        current_category = classify_glucose_value(
            current.value,
            current.unit,
        )

        if current_category == "requires_clinical_context":

            acknowledgement = (
                f"Your latest reported blood sugar is "
                f"{current.value:g} {current.unit}. "
            )

            previous_low = bool(
                previous_categories
                & {"low_glucose", "very_low_glucose"}
            )

            previous_high = bool(
                previous_categories
                & {"high_glucose", "very_high_glucose"}
            )

            if previous_low or previous_high:

                if previous_low and previous_high:
                    risk_note = (
                        "Your earlier readings included both "
                        "low and high blood sugar levels. "
                    )
                elif previous_low:
                    risk_note = (
                        "Your earlier blood sugar reading "
                        "was low. "
                    )
                else:
                    risk_note = (
                        "Your earlier blood sugar reading "
                        "was high. "
                    )

                return SafetyAdvice(
                    urgency="urgent",
                    reply_text=(
                        acknowledgement
                        + risk_note
                        + "The latest reading alone does not "
                        "establish that the problem has resolved. "
                        "Continue monitoring according to the "
                        "prescribed care plan and contact the "
                        "healthcare team promptly for medical advice. "
                        "Seek emergency medical care if there is "
                        "severe confusion, inability to swallow, "
                        "unconsciousness, vomiting, or difficulty "
                        "breathing. How is the person feeling now?"
                    ),
                )

            return SafetyAdvice(
                urgency="clarification",
                reply_text=(
                    acknowledgement
                    + "The meaning of this reading depends on "
                    "meal timing, medical history and symptoms. "
                    "Was this measured before or after eating, "
                    "and are there any symptoms now?"
                ),
            )

    reading = extract_glucose_reading(t)

    if reading is None:
        return None

    category = classify_glucose_reading(t)

    if category in ("low_glucose", "very_low_glucose"):
        return SafetyAdvice(
            urgency='urgent',
            reply_text='The blood sugar reading you mentioned was low. Please check the current blood sugar now if possible. If it is still low, follow the prescribed low blood sugar treatment plan and seek prompt medical advice. Do not wait to recheck if serious symptoms develop. What is the latest reading, and how is the person feeling now?',
        )

    if category in ("high_glucose", "very_high_glucose"):
        return SafetyAdvice(
            urgency='urgent',
            reply_text='The blood sugar reading you mentioned was high. Please check the current reading and contact the healthcare team promptly. If there is vomiting, abdominal pain, confusion, or difficulty breathing, seek emergency medical care. What is the latest blood sugar reading?',
        )

    if category == "clarify_unit":
        return SafetyAdvice(
            urgency='clarification',
            reply_text='You mentioned a previous blood sugar reading. Was it measured in mg/dL or mmol/L? What is the current reading, and are there any symptoms now?',
        )

    if category == "verify_reading":
        return glucose_safety_decision(t)

    return SafetyAdvice(
        urgency='clarification',
        reply_text='Thank you for sharing the previous reading. That reading alone cannot establish the current blood sugar level. What is the latest reading, and are there any symptoms now?',
    )


def historical_glucose_safety_response(text: str) -> str | None:
    decision = historical_glucose_safety_decision(text)
    return decision.reply_text if decision else None



def classify_infant_age(text: str) -> str:
    """Identify preliminary infant age context from patient text."""

    t = (text or "").strip().lower()

    if not t:
        return "unknown"

    # Spoken ages use the same classifier and boundaries as numeric ages.
    months = "zero one two three four five six seven eight nine ten eleven twelve".split()
    t = re.sub(r"\b(" + "|".join(months) + r")(?=[ -]+months?[ -]+old\b)",
               lambda match: str(months.index(match[1])), t)
    age_pattern = re.compile(
        r"\b(\d{1,3}(?:\.\d+)?)"
        r"[\s-]*(days?|weeks?|months?|years?|yrs?)"
        r"[\s-]*old\b",
        re.I,
    )

    matches = list(age_pattern.finditer(t))

    # Multiple ages may refer to different people.
    if len(matches) > 1:
        return "ambiguous_age"

    if matches:
        value = float(matches[0].group(1))
        unit = matches[0].group(2)

        if unit.startswith("day"):
            days = value
        elif unit.startswith("week"):
            days = value * 7
        elif unit.startswith("month"):
            if value < 3:
                return "under_3_months"
            if value < 12:
                return "older_infant"
            return "not_infant"
        else:
            if value < 0.25:
                return "under_3_months"
            if value < 1:
                return "older_infant"
            return "not_infant"

        if days < 90:
            return "under_3_months"

        # Calendar-month boundaries cannot be inferred exactly.
        if days <= 92:
            return "ambiguous_age"

        if days < 365:
            return "older_infant"

        return "not_infant"

    if re.search(r"\bnewborn\b", t):
        return "under_3_months"

    if re.search(
        r"\b(?:under|below|less than|younger than)"
        r"\s+(?:3|three)\s+months?\b",
        t,
    ):
        return "under_3_months"

    if re.search(r"\b(?:baby|infant)\b", t):
        return "infant_age_unknown"

    return "unknown"



def extract_temperature_reading(text: str) -> tuple[float, str] | None:
    """Extract a temperature without guessing missing units."""

    t = (text or "").strip().lower()

    if not t:
        return None

    number = r"(?<![\w.])(\d{2,3}(?:\.\d+)?)(?![\w]|\.\d)"

    explicit_pattern = re.compile(
        number
        + r"\s*(?:degrees?\s*)?(?:\u00b0\s*)?"
        + r"(fahrenheit|celsius|f|c)\b",
        re.I,
    )

    explicit_matches = list(explicit_pattern.finditer(t))

    if len(explicit_matches) > 1:
        return None

    if explicit_matches:
        match = explicit_matches[0]
        value = float(match.group(1))
        unit = match.group(2)

        if unit in ("f", "fahrenheit"):
            return value, "F"

        return value, "C"

    # Accept unitless numbers only with a temperature label.
    labelled_pattern = re.compile(
        r"\b(?:body\s+temperature|temperature|temp|fever)"
        r"\s*(?:reading|level)?"
        r"\s*(?:is|was|of|at|:|=)?\s*"
        + number,
        re.I,
    )

    labelled_matches = list(labelled_pattern.finditer(t))

    if len(labelled_matches) != 1:
        return None

    match = labelled_matches[0]
    remaining = t[match.end():].lstrip()

    # Reject glucose, age, duration and other unrelated units.
    if re.match(
        r"(?:mg|mmol|days?|weeks?|months?|years?|"
        r"hours?|minutes?|kg|lbs?|percent)\b|%",
        remaining,
    ):
        return None

    return float(match.group(1)), "unknown"



def classify_temperature_reading(text: str) -> str:
    """Classify temperature readings for preliminary safety routing."""

    reading = extract_temperature_reading(text)

    if reading is None:
        return "reading_unavailable"

    value, unit = reading

    if unit == "unknown":
        return "clarify_unit"

    if unit == "F":
        value = (value - 32.0) * 5.0 / 9.0

    # Reduce floating-point errors at threshold boundaries.
    value = round(value, 6)

    # Extreme readings require verification and urgent assessment.
    if value < 25.0 or value > 45.0:
        return "critical_or_invalid_reading"

    if value < 35.0:
        return "dangerously_low_temperature"

    if value >= 40.0:
        return "very_high_temperature"

    if value >= 39.0:
        return "high_fever"

    if value >= 38.0:
        return "fever"

    if value < 36.0:
        return "low_temperature"

    return "below_fever_threshold"



def infant_fever_safety_decision(text: str) -> SafetyAdvice | None:
    """Provide preliminary infant temperature safety guidance."""

    t = (text or "").strip().lower()

    age = classify_infant_age(t)

    infant_context = age in (
        "under_3_months",
        "older_infant",
        "infant_age_unknown",
    )

    if age == "ambiguous_age":
        infant_context = bool(
            re.search(r"\b(?:baby|infant|newborn)\b", t)
        )

    if not infant_context:
        return None

    reading = extract_temperature_reading(t)
    category = classify_temperature_reading(t)

    fever_reported = _has_active_glucose_symptom(
        r"\b(?:fever|feverish|high temperature|"
        r"feels? (?:very )?hot|"
        r"feels? (?:very )?warm to the touch|"
        r"hot to the touch)\b",
        t,
    )

    urgent_symptoms = (
        r"\b(?:cannot breathe|can't breathe|cant breathe|"
        r"unable to breathe|not breathing|stopped breathing|"
        r"difficulty breathing|trouble breathing|"
        r"unconscious|not waking up|hard to wake|difficult to wake|difficulty waking|hard to rouse|difficult to rouse|cannot be awakened|cannot be woken|can't be woken|won't wake up|wont wake up|"
        r"seizure|convulsion|blue lips|"
        r"non-blanching rash|purple rash|"
        r"cannot wake up|can't wake up|cant wake up|"
        r"unable to wake|unresponsive|"
        r"breathing fast|fast breathing|"
        r"rapid breathing|grunting|"
        r"chest indrawing|ribs pulling in)\b"
    )

    if _has_active_glucose_symptom(urgent_symptoms, t):
        return SafetyAdvice(
            urgency='emergency',
            reply_text='Your baby may need emergency medical help. Please call 112 or 108 immediately. Do not delay emergency care to check the temperature or try home remedies.',
        )


    # Negative wording can itself describe an active warning sign.
    feeding_warning = (
        r"\b(?:not feeding|refusing feeds|"
        r"refusing to feed|cannot feed|"
        r"can't feed|unable to feed|"
        r"not drinking|poor feeding|"
        r"feeding poorly|no wet diapers|"
        r"no wet nappies|fewer wet diapers|"
        r"fewer wet nappies|not passing urine|"
        r"not urinating|very sleepy|"
        r"unusually sleepy|unusually drowsy|"
        r"very lethargic)\b"
    )

    if _has_active_glucose_symptom(feeding_warning, t):
        return SafetyAdvice(
            urgency='urgent',
            reply_text="Your baby's symptoms need urgent medical assessment. Poor feeding, unusual sleepiness or reduced urine can be warning signs in infants, even without fever. Please seek medical care now. If your baby is difficult to wake, cannot breathe normally, or becomes unresponsive, call 112 or 108 immediately. Do not delay care to check the temperature.",
        )

    if reading is None and not fever_reported:
        return None

    if category in (
        "dangerously_low_temperature",
        "critical_or_invalid_reading",
    ):
        return SafetyAdvice(
            urgency='emergency',
            reply_text='This temperature reading may indicate a serious medical problem. Seek emergency medical assessment for your baby now. Recheck the measurement if possible, but do not delay medical help.',
        )

    if age in (
        "under_3_months",
        "infant_age_unknown",
        "ambiguous_age",
    ):
        if fever_reported or category in (
            "fever",
            "high_fever",
            "very_high_temperature",
        ):
            if age == "under_3_months":
                return SafetyAdvice(
                    urgency="urgent",
                    reply_text="A temperature of 38?C (100.4?F) or higher in a baby under three months requires immediate medical assessment. If fever is suspected, go to the nearest emergency department now, even if the baby looks well. Do not delay care to confirm the temperature.",
                )
            return SafetyAdvice(
                urgency='urgent',
                reply_text='A fever in a baby younger than three months requires immediate medical assessment, even if the baby appears well. Please arrange urgent medical assessment now. How old is your baby exactly, and what is the latest temperature and measurement method? Do not delay medical care while answering.',
            )

        if category == "clarify_unit":
            return SafetyAdvice(
                urgency='clarification',
                reply_text="Please tell me your baby's exact age and whether the temperature is in Celsius or Fahrenheit. If your baby is younger than three months and has a suspected fever, seek immediate medical assessment without waiting for clarification.",
            )

        if category == "low_temperature":
            return SafetyAdvice(
                urgency='urgent',
                reply_text='A low temperature in a young baby can be a warning sign. Please seek urgent medical assessment and keep the baby comfortably warm.',
            )

    if age == "older_infant":
        if category in (
            "high_fever",
            "very_high_temperature",
            "low_temperature",
        ):
            return SafetyAdvice(
                urgency='urgent',
                reply_text="Your baby's temperature needs prompt medical assessment. Please contact a pediatric healthcare provider urgently. If your baby is difficult to wake, has breathing difficulty, or has a seizure, seek emergency help immediately.",
            )

        if fever_reported or category == "fever":
            return SafetyAdvice(
                urgency='advisory',
                reply_text="Please contact your baby's healthcare provider for advice. How old is your baby exactly? What is the latest temperature, and is your baby feeding normally and having wet diapers? Seek urgent care if your baby appears very unwell.",
            )

        if category == "clarify_unit":
            return SafetyAdvice(
                urgency='clarification',
                reply_text="Is your baby's temperature in Celsius or Fahrenheit? Please share the exact age, temperature and any other symptoms.",
            )

    return None


def infant_fever_safety_response(text: str) -> str | None:
    decision = infant_fever_safety_decision(text)
    return decision.reply_text if decision else None




@dataclass(frozen=True)
class PatientContext:
    patient: str
    text: str


def extract_patient_contexts(
    text: str,
) -> list[PatientContext]:
    """Separate explicitly identified patient statements."""

    t = (text or "").strip().lower()

    if not t:
        return []

    patient_pattern = re.compile(
        r"\b(?:my|our)\s+"
        r"(?:(?:\d{1,3}(?:\.\d+)?)"
        r"\s*[- ]?\s*"
        r"(?:days?|weeks?|months?|years?)"
        r"\s*[- ]?\s*old\s+)?"
        r"(?P<relative>mother|father|mom|dad|"
        r"baby|newborn|infant|child|son|daughter|"
        r"wife|husband|brother|sister|"
        r"grandmother|grandfather)\b"
        r"|"
        r"\b(?P<self>my\s+(?:blood\s+sugar|"
        r"blood\s+glucose|glucose|temperature)"
        r"|i\s+(?:have|am|feel|cannot|can|was)"
        r"|i'm)\b",
        re.I,
    )

    matches = list(patient_pattern.finditer(t))

    if not matches:
        return []

    aliases = {
        "mom": "mother",
        "dad": "father",
    }

    # Group explicitly repeated references to the
    # same patient while preserving their order.
    grouped = {}

    for index, match in enumerate(matches):

        relative = match.group("relative")

        if relative:
            patient = aliases.get(relative, relative)
        else:
            patient = "self"

        start = match.start()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(t)
        )

        segment = t[start:end].strip(" ,;.")

        segment = re.sub(
            r"\s+(?:and|but|while|whereas)\s*$",
            "",
            segment,
            flags=re.I,
        ).strip()

        if segment:
            grouped.setdefault(
                patient,
                [],
            ).append(segment)

    return [
        PatientContext(
            patient=patient,
            text=". ".join(segments),
        )
        for patient, segments in grouped.items()
    ]



def detect_patient_context_ambiguity(
    text: str,
) -> list[str]:
    """Identify potentially unsafe patient associations."""

    t = (text or "").strip().lower()

    if not t:
        return []

    reasons = []

    relative = (
        r"(?:mother|father|mom|dad|baby|newborn|"
        r"infant|child|son|daughter|wife|husband|"
        r"brother|sister|grandmother|grandfather)"
    )

    # 1. Shared references to different patients.
    shared_pattern = (
        r"\b(?:my|our)\s+"
        + relative
        + r"\s+(?:and|or|as well as)\s+"
        + r"(?:(?:my|our)\s+)?"
        + relative
        + r"\b"
    )

    if re.search(shared_pattern, t):
        reasons.append("shared_patient_reference")

    # 2. Multiple people with the same relationship.
    plural_pattern = (
        r"\b(?:my|our)\s+"
        r"(?:(?:two|three|four|both|all|\d+)\s+)?"
        r"(?:children|kids|babies|sons|daughters|"
        r"brothers|sisters|parents|twins|infants)\b"
    )

    if re.search(plural_pattern, t):
        reasons.append("plural_patient_reference")

    # 3. Distinct people with the same relationship.
    duplicate_pattern = (
        r"\b(?:my|our)\s+"
        r"(?:other|another|second|first|older|younger)"
        r"\s+"
        + relative
        + r"\b"
    )

    if re.search(duplicate_pattern, t):
        reasons.append("duplicate_relationship_reference")

    contexts = extract_patient_contexts(t)

    # 4. Pronouns can refer to another patient.
    if len(contexts) > 1:

        pronoun_text = re.sub(
            r"\b(?:both of them|both of us|"
            r"all of them|all of us|"
            r"one of them)\b",
            "",
            t,
        )

        if re.search(
            r"\b(?:he|she|they|him|her|them|"
            r"his|their|hers)\b",
            pronoun_text,
        ):
            reasons.append("ambiguous_pronoun_reference")

    # 5. Caregiver emotions are not automatically
    # evidence of a second medical patient.
    if any(c.patient != "self" for c in contexts):
        if re.search(
            r"\bi\s+(?:am|feel|was)\s+"
            r"(?:very\s+|really\s+)?"
            r"(?:worried|concerned|scared|afraid|"
            r"anxious|upset|confused about)\b",
            t,
        ) or re.search(
            r"\bi'm\s+(?:very\s+|really\s+)?"
            r"(?:worried|concerned|scared|afraid|"
            r"anxious|upset)\b",
            t,
        ):
            reasons.append("caregiver_emotional_context")

    # 6. Collective statements may have unclear ownership.
    if re.search(
        r"\b(?:both of them|both of us|"
        r"all of them|all of us|"
        r"one of them|the other person|"
        r"one of my children)\b",
        t,
    ):
        reasons.append("collective_patient_reference")


    # Additional relationship references without
    # an explicit possessive prefix.
    if contexts and re.search(
        r"\b(?:another|other|second)\s+"
        + relative
        + r"\b",
        t,
    ):
        reasons.append("duplicate_relationship_reference")

    # A new relative without "my" or "our".
    if contexts and re.search(
        r"\b(?:and|but|while|whereas)\s+"
        + relative
        + r"\s+(?:is|has|was|had|cannot|can)\b",
        t,
    ):
        reasons.append("unresolved_patient_reference")

    # An unidentified person with possible symptoms.
    if contexts and re.search(
        r"\b(?:someone|somebody|another person|"
        r"an unknown person)\s+"
        r"(?:is|has|was|had|cannot|can)\b",
        t,
    ):
        reasons.append("unresolved_patient_reference")

    return list(dict.fromkeys(reasons))


def detect_multiple_patient_context(text: str) -> bool:
    """Detect possible references to multiple patients."""

    t = (text or "").strip().lower()

    subjects = re.findall(
        r"\b(?:my|our)\s+"
        r"(?:\d+(?:\.\d+)?[\s-]*"
        r"(?:days?|weeks?|months?|years?)[\s-]*old\s+)?"
        r"(baby|infant|newborn|child|son|daughter|"
        r"wife|husband|mother|father|brother|sister)\b",
        t,
    )

    if len(set(subjects)) > 1:
        return True

    if len(extract_patient_contexts(t)) > 1:
        return True

    if subjects and re.search(
        r"\b(?:my temperature|my blood sugar|"
        r"my glucose|i have|i am|i had|i was|"
        r"i feel|i felt|i cannot|i also have)\b",
        t,
    ):
        return True

    return False


def multiple_patient_infant_safety_decision(
    text: str,
) -> SafetyAdvice | None:
    """Preserve infant safety when patient association is uncertain."""

    t = (text or "").strip().lower()

    if not detect_multiple_patient_context(t):
        return None

    if not re.search(r"\b(?:baby|infant|newborn)\b", t):
        return None

    urgent_pattern = (
        r"\b(?:cannot breathe|can't breathe|"
        r"not breathing|stopped breathing|"
        r"difficulty breathing|unconscious|"
        r"unresponsive|cannot wake up|"
        r"not waking up|seizure|blue lips|"
        r"purple rash|heavy bleeding)\b"
    )

    if _has_active_glucose_symptom(urgent_pattern, t):
        return SafetyAdvice(
            urgency='emergency',
            reply_text='One of the people you mentioned may need emergency medical help. Please call 112 or 108 immediately. Do not delay emergency care while clarifying who has each symptom.',
        )

    fever_context = _has_active_glucose_symptom(
        r"\b(?:fever|feverish|temperature|"
        r"feels? (?:very )?hot|not feeding|"
        r"poor feeding|no wet diapers)\b",
        t,
    )

    explicit_temperature = re.search(
        r"\b\d{2,3}(?:\.\d+)?\s*"
        r"(?:degrees?\s*)?(?:\u00b0\s*)?"
        r"(?:celsius|fahrenheit|c|f)\b",
        t,
    )

    if not fever_context and not explicit_temperature:
        return None

    return SafetyAdvice(
        urgency='clarification',
        reply_text="You mentioned more than one person, including a baby. I do not want to confuse their symptoms or readings. If the baby has a suspected fever and is younger than three months, seek immediate medical assessment. Poor feeding or unusual sleepiness also needs urgent medical attention. Please tell me the baby's exact age, temperature, measurement units and symptoms separately. Do not delay necessary medical care while answering.",
    )


def multiple_patient_infant_safety_response(text: str) -> str | None:
    decision = multiple_patient_infant_safety_decision(text)
    return decision.reply_text if decision else None



def chemical_eye_safety_response(text: str) -> str | None:
    """Detect reported direct chemical eye exposure."""

    t = (text or "").strip().lower()

    if not t:
        return None

    chemical = (
        r"\b(?:chemical|chemicals|acid|bleach|"
        r"detergent|soap|shampoo|cleaner|"
        r"cleaning liquid|cleaning solution|"
        r"toilet cleaner|floor cleaner|"
        r"sanitizer|sanitiser|pesticide|"
        r"battery acid|caustic soda|"
        r"paint thinner|solvent)\b"
    )

    eye = r"\b(?:eye|eyes)\b"

    patterns = [
        chemical
        + r"\s+(?:(?:has|had|was|accidentally)\s+)*"
        + r"(?:splashed|entered|went|got|fell|"
        + r"spilled|sprayed|leaked)\b"
        + r"[^.!?;\n]{0,45}"
        + eye,

        r"\b(?:got|get|splashed|spilled|sprayed)\s+"
        + r"(?:(?:some|a little|the)\s+)?"
        + chemical
        + r"\s+(?:in|into|on)\s+"
        + r"[^.!?;\n]{0,30}"
        + eye,

        chemical
        + r"\s+(?:in|into|on)\s+"
        + r"(?:(?:my|the|his|her|their|our)\s+)?"
        + eye,

        eye
        + r"\s+(?:(?:was|were|is|has been|"
        + r"have been)\s+)?"
        + r"(?:exposed to|came into contact with|"
        + r"got splashed with)\s+"
        + chemical,
    ]


    # Chemical exposure described using a later pronoun.
    patterns.append(
        chemical
        + r"\s*(?:,\s*)?"
        + r"(?:and|then)\s+"
        + r"(?:some(?: of it)?|it|a little)\s+"
        + r"(?:went|got|splashed|fell|entered)\b"
        + r"[^.!?;\n]{0,35}"
        + eye
    )

    negated_prefix = re.compile(
        r"\b(?:did not|didn't|do not|don't|never|not)"
        r"\s+(?:(?:accidentally|actually)\s+)?"
        r"(?:(?:get|got|spill|spilled|"
        r"splash|splashed|receive|received)\s+)?"
        r"(?:(?:any|some|the|a little)\s+)?$",
        re.I,
    )

    negated_destination = re.compile(
        r"\bnot\s+(?:in|into|on)\s+"
        r"(?:(?:my|the|his|her|their|our)\s+)?"
        r"(?:eye|eyes)\b",
        re.I,
    )

    negated_action = re.compile(
        r"\b(?:did not|didn't|do not|don't|"
        r"never|was not|wasn't|were not|"
        r"weren't|not)\s+"
        r"(?:get|got|enter|entered|splash|"
        r"splashed|exposed|spill|spilled|"
        r"come into contact)\b",
        re.I,
    )

    clauses = re.split(
        r"[.!?;\n]+|\b(?:but|however|although|yet)\b",
        t,
    )

    for clause in clauses:
        clause = clause.strip()

        if not clause:
            continue

        for pattern in patterns:
            for match in re.finditer(pattern, clause, re.I):

                prefix = clause[:match.start()]
                matched = match.group(0)

                if negated_action.search(matched):
                    continue

                if negated_prefix.search(prefix):
                    continue

                if negated_destination.search(matched):
                    continue

                if re.search(
                    r"\b(?:did not|didn't|never|not)\s*$",
                    prefix,
                ):
                    continue

                if _has_active_glucose_symptom(
                    re.escape(matched),
                    clause,
                ):
                    return EYE_CHEMICAL_SCRIPT

    return None


def evaluate_safety(text: str, topic: str | None = None) -> SafetyResult:
    t = (text or "").strip().lower()
    if not t:
        return SafetyResult()

    for pat in _SELF_HARM:
        if re.search(pat, t):
            return SafetyResult(True, True, "self_harm", SELF_HARM_SCRIPT, ["self_harm_risk"])

    chemical_reply = chemical_eye_safety_response(t)

    if chemical_reply:
        return SafetyResult(
            True,
            False,
            "eye_chemical",
            chemical_reply,
            ["chemical_eye_exposure"],
        )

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
