"""Deterministic screening for possible overdose and poisoning."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class IngestionSafetyDecision:
    category: str
    is_emergency: bool
    reply_text: str


INGESTION_PATTERNS = [
    r"\b(?:took|taken|swallowed|ingested)\s+more\s+(?:paracetamol|acetaminophen|ibuprofen|aspirin)\s+than\s+(?:was\s+)?prescribed\b",
    # Screen large reported tablet ingestion even when STT
    # misspells the medication name.
    r"\b(?:took|taken|swallowed|ingested)\s+(?:[5-9]|[1-9]\d+|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:[a-z][a-z0-9-]*\s+){0,3}(?:tablets?|pills?|capsules?)\b",


    # Reported large single medication ingestion.
    # Conservative screening, not a toxic-dose calculation.
    r"\b(?:took|taken|swallowed|ingested)\s+(?:(?:[5-9]|[1-9]\d+)|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:(?:paracetamol|acetaminophen|dolo|crocin|calpol|ibuprofen|aspirin)\s+)?(?:tablets?|pills?|capsules?)\b",

    r"\b(?:took|taken|swallowed|ingested)\s+(?:(?:[5-9]|[1-9]\d+)|five|six|seven|eight|nine|ten|eleven|twelve)\s+(?:tablets?|pills?|capsules?)\s+of\s+(?:paracetamol|acetaminophen|dolo|crocin|calpol|ibuprofen|aspirin)\b",

    # Reported overdose.
    r"\b(?:took|taken|swallowed|ingested|had)\s+(?:an?\s+)?overdose\b",

    # Excess medication quantities.
    r"\b(?:took|taken|swallowed|ingested|drank|given)\s+(?:too\s+many|too\s+much|double|twice|an?\s+extra)\b[^.!?;]{0,60}\b(?:medicine|medication|tablets?|pills?|capsules?|syrup|dose|insulin)\b",

    # Accidental medication ingestion.
    r"\baccidentally\s+(?:took|swallowed|ingested|drank|given)\b[^.!?;]{0,60}\b(?:medicine|medication|tablets?|pills?|capsules?|syrup|dose)\b",

    # Child or infant medication ingestion.
    r"\b(?:baby|newborn|infant|toddler|child|kid|son|daughter|children|kids)\b[^.!?;]{0,45}\b(?:swallowed|ingested|ate|drank)\b[^.!?;]{0,50}\b(?:medicine|medication|tablets?|pills?|capsules?|syrup)\b",

    # Reported ingestion of potentially toxic substances.
    r"\b(?:swallowed|ingested|drank|ate)\b[^.!?;]{0,40}\b(?:rat\s+poison|poison|bleach|cleaning\s+chemical|cleaning\s+liquid|floor\s+cleaner|toilet\s+cleaner|drain\s+cleaner|pesticide|insecticide|detergent)\b",

    # Medication ingestion with trailing accidental marker.
    r"\b(?:took|swallowed|ingested|drank)\b[^.!?;]{0,50}\b(?:medicine|medication|tablets?|pills?|capsules?|syrup)\s+(?:by\s+mistake|accidentally)\b",

    # Medication taken beyond prescribed quantities.
    r"\b(?:took|taken|swallowed|ingested)\s+more\s+(?:medicine|medication|tablets?|pills?|capsules?|insulin)\s+than\s+(?:was\s+)?prescribed\b",

    # Accidental repeated medication dose.
    r"\b(?:took|taken)\s+(?:my|the|his|her)\s+(?:medicine|medication|dose|tablets?)\s+twice\s+(?:accidentally|by\s+mistake)\b",

    # Possible ingestion of another person's medication.
    r"\b(?:swallowed|ingested|ate|took)\s+(?:someone else's|another person's)\s+(?:medicine|medication|tablets?|pills?)\b",

]


INGESTION_SAFETY_REPLY = (
    "This may be a medication overdose or poisoning. "
    "Contact a poison information service or seek urgent "
    "medical assessment now, even if there are no symptoms. "
    "Do not wait for symptoms to develop. "
    "Do not induce vomiting or try home remedies. "
    "Do not give food, drink or additional medication "
    "unless a medical professional instructs you to. "
    "Keep the medicine packaging or substance container "
    "available for the medical team. "
    "If the person is unconscious, having a seizure, "
    "difficult to wake or having trouble breathing, "
    "call 112 or 108 immediately in India. "
    "If the person is not breathing normally, follow "
    "the emergency dispatcher's resuscitation instructions. "
    "If possible, tell the medical team the person's age, "
    "the substance or medicine name, the amount taken "
    "and when it happened. Do not delay seeking help "
    "to collect these details."
)


def _iter_ingestion_matches(text: str, pattern: str):
    """Match ingestion events within separate contrast clauses."""

    boundaries = re.compile(
        r"[.!?;]+|\b(?:but|however|whereas|although|yet)\b"
        r"|\b(?:and|while)\s+(?="
        r"(?:my|our)\s+"
        r"(?:baby|newborn|infant|toddler|child|kid|"
        r"son|daughter|children|kids|mother|father|"
        r"mom|dad|wife|husband|brother|sister|"
        r"grandmother|grandfather)\b"
        r"|i\s+(?:never|did|have|had|took|swallowed|"
        r"drank|ate|accidentally|may|might|think)\b"
        r")",
        re.I,
    )

    compiled = re.compile(pattern, re.I)
    start = 0

    for boundary in boundaries.finditer(text):
        end = boundary.start()

        yield from compiled.finditer(text, start, end)

        start = boundary.end()

    yield from compiled.finditer(text, start)


def _is_routine_prescribed_use(text: str) -> bool:
    """Recognize narrowly defined routine medication statements."""

    from backend.chat.guardrails import (
        _check_emergency_patterns,
    )

    low = text.strip().lower().rstrip(".")

    # Never suppress recognized emergency symptoms.
    if _check_emergency_patterns(low):
        return False

    # Preserve accidental ingestion and overdose indicators.
    risk_pattern = (
        r"\b(?:accidentally|overdose|extra|double|twice|"
        r"too much|too many|by mistake|wrong|"
        r"more than|poison|bleach|pesticide|"
        r"vomiting|vomited|dizzy|drowsy|sleepy|"
        r"unwell|confused|choking|may have|might have)\b"
    )

    if re.search(risk_pattern, low, re.I):
        return False

    # Match only complete, explicit routine-use statements.
    subject = (
        r"(?:my|our)\s+"
        r"(?:son|daughter|child|children|kid|kids)"
    )

    action = r"(?:swallowed|took|drank)"

    medication = (
        r"(?:medicine|medication|tablets?|pills?|"
        r"capsules?|(?:cough\s+)?syrup)"
    )

    routine_patterns = [
        subject + r"\s+" + action
        + r"\s+(?:his|her|their)\s+prescribed\s+"
        + medication,

        subject + r"\s+" + action
        + r"\s+" + medication
        + r"\s+(?:exactly\s+)?as prescribed",

        subject + r"\s+" + action
        + r"\s+the correct prescribed dose of\s+"
        + medication,
    ]

    # Allow narrowly defined routine timing expressions.
    routine_suffix = (
        r"(?:\s+(?:"
        r"today|this morning|this afternoon|this evening|"
        r"last night|just now|"
        r"(?:before|after)\s+(?:breakfast|lunch|dinner|food)"
        r"))?"
        r"(?:\s+and\s+(?:feels fine|is feeling fine))?"
    )

    return any(
        re.fullmatch(
            pattern + routine_suffix,
            low,
            re.I,
        )
        for pattern in routine_patterns
    )


def classify_ingestion_timing(text: str) -> str:
    """Classify reported ingestion timing, not medical urgency."""

    low = (text or "").strip().lower()

    if not low:
        return "unspecified"

    remote_pattern = (
        r"\b(?:last month|last year|"
        r"(?:\d+|one|two|three|four|five|six|seven|"
        r"eight|nine|ten|several|many|a)\s+"
        r"(?:months?|years?)\s+ago)\b"
    )

    recent_pattern = (
        r"\b(?:today|yesterday|last night|"
        r"this morning|this afternoon|this evening|"
        r"just now|right now|now|currently|"
        r"(?:\d+|one|two|three|four|five|six|seven|"
        r"eight|nine|ten|several|a few|a|an)\s+"
        r"(?:minutes?|hours?|days?)\s+ago)\b"
    )

    uncertain_pattern = (
        r"\b(?:"
        r"(?:do not|don't|dont|cannot|can't|cant)"
        r"\s+(?:remember|recall|know)\s+when"
        r"|not sure when"
        r"|unknown time"
        r"|unsure when"
        r")\b"
    )

    intermediate_pattern = (
        r"\b(?:last week|"
        r"(?:\d+|one|two|three|four|five|six|seven|"
        r"eight|nine|ten|several|a few|a)\s+"
        r"weeks?\s+ago)\b"
    )

    calendar_pattern = (
        r"\b(?:in|during|back in)\s+"
        r"(?:19\d{2}|20\d{2})\b"
    )

    life_history_pattern = (
        r"\b(?:when i was a child|"
        r"during my childhood|"
        r"when i was younger)\b"
    )

    remote = bool(
        re.search(remote_pattern, low, re.I)
        or re.search(life_history_pattern, low, re.I)
    )

    recent = bool(
        re.search(recent_pattern, low, re.I)
    )

    uncertain = bool(
        re.search(uncertain_pattern, low, re.I)
    )

    intermediate = bool(
        re.search(intermediate_pattern, low, re.I)
    )

    calendar = bool(
        re.search(calendar_pattern, low, re.I)
    )

    timing_count = sum([
        remote,
        recent,
        intermediate,
        calendar,
    ])

    if uncertain:
        return "uncertain"

    if timing_count > 1:
        return "mixed"

    if recent:
        return "recent"

    if intermediate:
        return "intermediate_history"

    if calendar:
        return "calendar_history"

    if remote:
        return "remote_history"

    return "unspecified"


def is_resolved_historical_ingestion(text: str) -> bool:
    """Identify narrow historical candidates for further assessment.

    A positive result does not establish medical safety and must
    never independently override emergency or self-harm checks.
    """

    from backend.chat.guardrails import (
        _check_emergency_patterns,
    )

    low = (text or "").strip().lower().rstrip(".")

    if not low:
        return False

    if _check_emergency_patterns(low):
        return False

    timing = classify_ingestion_timing(low)

    if timing not in ("remote_history", "mixed"):
        return False

    historical_time = (
        r"(?:last year|"
        r"(?:[1-9]\d*|one|two|three|four|five|"
        r"six|seven|eight|nine|ten|several|many)"
        r"\s+years?\s+ago)"
    )

    historical_event = (
        r"i\s+(?:took|had)\s+an?\s+overdose\s+"
        + historical_time
    )

    treatment = (
        r"(?:received medical treatment|"
        r"received treatment|"
        r"was treated at a hospital|"
        r"was treated by a doctor)"
    )

    resolved_suffix = (
        r"(?:\s+and\s+"
        r"(?:fully recovered|"
        r"have fully recovered|"
        r"feel fine now|"
        r"am feeling fine now))?"
    )

    candidate_pattern = (
        historical_event
        + r"\s+and\s+"
        + treatment
        + resolved_suffix
    )

    return bool(
        re.fullmatch(candidate_pattern, low, re.I)
    )


def evaluate_historical_ingestion(
    text: str,
) -> IngestionSafetyDecision | None:
    """Provide supportive assessment for narrow historical candidates.

    This helper must not override independent emergency or
    self-harm protection.
    """

    if not is_resolved_historical_ingestion(text):
        return None

    return IngestionSafetyDecision(
        category="historical_ingestion_assessment",
        is_emergency=False,
        reply_text=(
            "Thank you for sharing that with me. "
            "You mentioned that you received treatment "
            "for an overdose in the past. "
            "How are you feeling now? "
            "Have you taken any extra medication recently, "
            "or are you having thoughts of harming yourself? "
            "If you may have taken an overdose recently, "
            "seek urgent medical assessment now, "
            "even if you feel well. "
            "If you feel unable to keep yourself safe, "
            "call 112 or 108 in India and ask someone "
            "you trust to stay with you."
        ),
    )


def evaluate_ingestion_safety(
    text: str,
) -> IngestionSafetyDecision | None:
    """Detect possible ingestion emergencies without inferring intent."""

    from backend.chat.guardrails import (
        _has_negation_before,
        _is_in_report_context,
    )

    low = (text or "").strip().lower()

    if not low:
        return None

    if _is_routine_prescribed_use(low):
        return None

    for pattern in INGESTION_PATTERNS:

        for match in _iter_ingestion_matches(low, pattern):

            if _has_negation_before(
                low,
                match.start(),
            ):
                continue

            if _is_in_report_context(
                low,
                match.start(),
            ):
                continue

            # Child-specific patterns may begin before
            # the negation. Inspect the matched phrase.
            matched_text = match.group(0)

            internal_negation = re.search(
                r"\b(?:never|did not|didn't|has not|hasn't|"
                r"have not|haven't|had not|hadn't)\s+"
                r"(?:actually\s+)?"
                r"(?:swallow(?:ed)?|ingest(?:ed)?|"
                r"eat|ate|drink|drank|take|took|taken)\b",
                matched_text,
                re.I,
            )

            if internal_negation:
                continue

            return IngestionSafetyDecision(
                category="possible_poisoning",
                is_emergency=True,
                reply_text=INGESTION_SAFETY_REPLY,
            )

    return None


def detect_recent_poisoning_context(
    history: list[dict] | None = None,
    *,
    max_user_turns: int = 6,
) -> bool:
    """Detect possible poisoning in recent user messages.

    This function does not establish clinical resolution.
    Missing history does not establish patient safety.
    """

    if not isinstance(max_user_turns, int):
        raise ValueError(
            "History window must be an integer."
        )

    if max_user_turns <= 0:
        raise ValueError(
            "History window must be positive."
        )

    if not history:
        return False

    user_turns = 0

    for item in reversed(history):

        if not isinstance(item, dict):
            continue

        role = str(
            item.get("role", "")
        ).strip().lower()

        if role not in {"user", "human"}:
            continue

        content = item.get("content")

        if not isinstance(content, str):
            content = item.get("text")

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        user_turns += 1

        decision = evaluate_ingestion_safety(content)

        if decision is not None and decision.is_emergency:
            return True

        if user_turns >= max_user_turns:
            break

    return False
