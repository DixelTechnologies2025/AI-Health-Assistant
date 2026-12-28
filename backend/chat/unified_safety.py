from __future__ import annotations

from dataclasses import dataclass, field

from backend.chat.guardrails import (
    BLOCKED_MESSAGES,
    _check_self_harm,
    _check_emergency_patterns,
    run_guardrails,
)

from backend.family_voice.safety import (
    EMERGENCY_SCRIPT,
    SELF_HARM_SCRIPT,
    chemical_eye_safety_response,
    glucose_emergency_decision,
    glucose_safety_decision,
    pediatric_glucose_safety_decision,
    historical_glucose_safety_decision,
    infant_fever_safety_decision,
    detect_multiple_patient_context,
    multiple_patient_infant_safety_decision,
)


@dataclass
class UnifiedSafetyDecision:
    allowed: bool = True
    is_emergency: bool = False
    category: str = ""
    reply_text: str = ""
    reasons: list[str] = field(default_factory=list)
    continuity_only: bool = False



def _select_glucose_guidance(text: str):
    """Prioritize current readings without suppressing emergencies."""

    from backend.family_voice.safety import (
        select_current_glucose_reading,
        classify_glucose_value,
    )

    pediatric = pediatric_glucose_safety_decision(text)
    historical = historical_glucose_safety_decision(text)

    # Emergency decisions always take priority.
    for decision in (pediatric, historical):
        if decision is not None and decision.is_emergency:
            return decision

    current = select_current_glucose_reading(text)

    if current is not None:

        category = classify_glucose_value(
            current.value,
            current.unit,
        )

        # Pediatric guidance must precede adult guidance.
        if pediatric is not None:
            return pediatric

        if category in (
            "low_glucose",
            "very_low_glucose",
            "high_glucose",
            "very_high_glucose",
        ):
            adult = glucose_safety_decision(text)

            if adult is not None:
                return adult

        # Preserve historical risks even when the
        # current measurement has improved.
        if historical is not None:
            return historical

    # Preserve legacy guidance when current selection
    # is unavailable or uncertain.
    return (
        pediatric
        or historical
        or glucose_safety_decision(text)
    )



@dataclass
class IndependentPatientSafety:
    patient: str
    is_emergency: bool
    category: str
    reply_text: str
    reasons: list[str] = field(default_factory=list)



def emergency_reply_for_symptoms(text: str) -> str:
    import re

    breathing_arrest = re.search(
        r"\b(?:not breathing|stopped breathing|"
        r"no longer breathing|breathing has stopped|"
        r"isn't breathing|isnt breathing|"
        r"ceased breathing)\b",
        text,
        re.I,
    )

    if breathing_arrest:
        return (
            EMERGENCY_SCRIPT
            + " If the person is unresponsive and not breathing "
            "normally or is only gasping, start CPR immediately. "
            "Put the emergency call on speaker and follow the "
            "dispatcher's instructions. Use an AED if available "
            "and follow its prompts."
        )

    if re.search(r"\b(?:unconscious|unresponsive|not waking up|cannot wake up)\b", text, re.I):
        return (EMERGENCY_SCRIPT + " If the person is unconscious, do not give anything by mouth. "
                "Check breathing. If breathing normally, place them on their side if safe; "
                "if not breathing normally or only gasping, start CPR and follow the emergency dispatcher's instructions.")

    allergy_context = re.search(
        r"\b(?:anaphylaxis|severe allergic reaction)\b",
        text, re.I
    )

    swelling = re.search(
        r"\b(?:lips?|tongue|throat)\s+(?:(?:is|are)\s+)?(?:swelling|swollen)\b"
        r"|\b(?:swollen|swelling of)\s+(?:my |the )?(?:lips?|tongue|throat)\b",
        text, re.I
    )

    breathing_problem = re.search(
        r"\b(?:cannot breathe|can't breathe|cant breathe|difficulty breathing|"
        r"trouble breathing|hard to breathe|shortness of breath)\b",
        text, re.I
    )

    from backend.chat.guardrails import _has_negation_before

    def active_match(match):
        return bool(
            match
            and not _has_negation_before(
                text.lower(), match.start()
            )
        )

    if active_match(allergy_context) or (
        active_match(swelling)
        and active_match(breathing_problem)
    ):
        return (
            EMERGENCY_SCRIPT
            + " If this is a severe allergic reaction and the person "
            "has an adrenaline (epinephrine) auto-injector prescribed "
            "for them, use it immediately according to its instructions. "
            "Do not wait for symptoms to improve before getting help."
        )

    return EMERGENCY_SCRIPT


def format_patient_safety_reply(
    patient: str,
    reply: str,
) -> str:
    """Adapt known safety templates to an identified patient."""

    patient = (patient or "").strip().lower()

    supported = {
        "mother", "father", "wife", "husband",
        "baby", "newborn", "infant", "child",
        "son", "daughter", "brother", "sister",
        "grandmother", "grandfather",
    }

    # Preserve self-directed and unresolved responses.
    if patient not in supported or not reply:
        return reply

    subject = f"your {patient}"
    possessive = f"your {patient}'s"

    # Adapt only known response templates.
    # Never perform unrestricted pronoun replacement.

    replacements = [
        (
            "If this is your current reading, your blood sugar",
            f"If this is {possessive} current reading, "
            f"their blood sugar",
        ),
        (
            "If you are awake and can swallow safely, "
            "follow your low blood sugar treatment plan.",
            f"If {subject} is awake and can swallow safely, "
            "help them follow their low blood sugar treatment plan.",
        ),
        (
            "If you cannot swallow safely, are severely "
            "confused, or become unconscious, someone "
            "should call 112 or 108 immediately and not "
            "give you anything by mouth.",
            f"If {subject} cannot swallow safely, is severely "
            "confused, or becomes unconscious, call 112 or "
            "108 immediately and do not give them anything "
            "by mouth.",
        ),
        (
            "Seek urgent help if your sugar remains low.",
            f"Seek urgent help if {possessive} "
            "blood sugar remains low.",
        ),
        (
            "Follow your prescribed diabetes care plan "
            "and contact your healthcare provider promptly.",
            f"Help {subject} follow their prescribed diabetes "
            "care plan and contact their healthcare provider "
            "promptly.",
        ),
        (
            "according to your care plan",
            "according to their care plan",
        ),
        (
            "If you have vomiting, abdominal pain, "
            "confusion, fruity-smelling breath, "
            "or difficulty breathing",
            f"If {subject} has vomiting, abdominal pain, "
            "confusion, fruity-smelling breath, "
            "or difficulty breathing",
        ),
        (
            "Do not change your medication dose",
            f"Do not change {possessive} medication dose",
        ),
        (
            "Your latest reported blood sugar",
            f"Your {patient}'s latest reported blood sugar",
        ),
        (
            "Your earlier blood sugar reading",
            f"Your {patient}'s earlier blood sugar reading",
        ),
        (
            "How is the person feeling now?",
            f"How is {subject} feeling now?",
        ),
        (
            "Please confirm this person's age",
            f"Please confirm {possessive} age",
        ),
        (
            "This sounds serious, and I want you "
            "to get help right now.",
            f"This sounds serious. Your {patient} "
            "needs medical help right now.",
        ),
        (
            "Ask someone nearby to stay with you.",
            f"Ask someone nearby to stay with {subject}.",
        ),
    ]

    updated = reply

    for old, new in replacements:
        updated = updated.replace(old, new)

    return updated



def consolidate_emergency_replies(
    replies: list[str],
) -> str:
    """Consolidate known overlapping emergency instructions.

    Input replies must belong to the same patient context.
    Preserve unique first-aid and medical safety instructions.
    """

    cleaned = list(dict.fromkeys(
        reply.strip()
        for reply in replies
        if reply and reply.strip()
    ))

    if not cleaned:
        return ""

    if len(cleaned) == 1:
        return cleaned[0]

    primary = cleaned[0]

    # Consolidate only when the first response already
    # contains the complete general emergency call guidance.
    general_call = (
        "Please call 112 or your local emergency service. "
        "In India, you can also try 108 for an ambulance."
    )

    if general_call not in primary:
        return "\n\n".join(cleaned)

    redundant_sentences = (
        "Your baby may need emergency medical help.",
        "Please call 112 or 108 immediately.",
        "Call 112 or 108 immediately.",
        "Call 112 or 108.",
        "Call 112 or 108 if urgent transport is needed.",
        "In India, call 112 or 108 if emergency transport is needed.",
    )

    merged = [primary]

    for reply in cleaned[1:]:

        updated = reply

        # Remove only complete, recognized standalone
        # sentences. Do not remove conditional warnings.
        for sentence in redundant_sentences:

            if updated.startswith(sentence + " "):
                updated = updated[len(sentence):].strip()

            updated = updated.replace(
                ". " + sentence + " ",
                ". ",
            )

            if updated.endswith(". " + sentence):
                updated = updated[:-len(sentence)].strip()

            if updated == sentence:
                updated = ""

        updated = updated.strip()

        if updated and updated not in merged:
            merged.append(updated)

    return "\n\n".join(merged)


def evaluate_independent_patient_safety(
    text: str,
) -> list[IndependentPatientSafety]:
    """Evaluate explicitly separated patient contexts."""

    from backend.family_voice.safety import (
        extract_patient_contexts,
        detect_patient_context_ambiguity,
        extract_glucose_readings,
        _has_active_glucose_symptom,
    )

    import re

    raw = (text or "").strip()

    if not raw:
        return []

    contexts = extract_patient_contexts(raw)

    if len(contexts) < 2:
        return []

    ambiguity = detect_patient_context_ambiguity(raw)

    # Do not guess patient ownership.
    if ambiguity:
        return []

    results = []

    def add(patient, category, reply, emergency=False):

        if not reply:
            return

        result = IndependentPatientSafety(
            patient=patient,
            is_emergency=emergency,
            category=category,
            reasons=[category],
            reply_text=format_patient_safety_reply(
                patient,
                reply,
            ),
        )

        if result not in results:
            results.append(result)

    for context in contexts:

        patient = context.patient
        patient_text = context.text
        low = patient_text.lower()

        # 1. General emergency symptoms.
        if _check_emergency_patterns(low, ""):
            add(
                patient,
                "emergency",
                emergency_reply_for_symptoms(patient_text),
                True,
            )

        # 2. Self-harm protection.
        if _check_self_harm(low):
            add(
                patient,
                "self_harm",
                SELF_HARM_SCRIPT,
                True,
            )

        # 3. Chemical eye exposure.
        chemical = chemical_eye_safety_response(
            patient_text
        )

        if chemical:
            add(
                patient,
                "eye_chemical",
                chemical,
                True,
            )

        # 4. Infant fever protection.
        infant = infant_fever_safety_decision(
            patient_text
        )

        if infant:
            add(
                patient,
                "infant_safety",
                infant.reply_text,
                infant.is_emergency,
            )

        # 5. Severe swallowing or consciousness symptoms
        # must not depend on another patient's glucose.
        severe_pattern = (
            r"\b(?:cannot swallow|can't swallow|"
            r"cant swallow|unable to swallow|"
            r"unconscious|not waking up|"
            r"severely confused)\b"
        )

        if _has_active_glucose_symptom(
            severe_pattern,
            low,
        ):
            add(
                patient,
                "severe_symptoms",
                (
                    "Seek emergency medical care immediately. "
                    "Call 112 or 108. Do not give food or drink "
                    "if the person is unconscious or cannot "
                    "swallow safely."
                ),
                True,
            )

        # 6. Evaluate glucose only within this context.
        readings = extract_glucose_readings(
            patient_text
        )

        if not readings:
            continue

        glucose_emergency = glucose_emergency_decision(
            patient_text
        )

        if glucose_emergency:
            add(
                patient,
                "glucose_emergency",
                glucose_emergency.reply_text,
                glucose_emergency.is_emergency,
            )
            continue

        # Do not assume the age of a son or daughter.
        if patient in ("son", "daughter"):

            explicit_age = re.search(
                r"\b\d{1,3}\s*[- ]?\s*"
                r"(?:years?|months?|weeks?|days?)"
                r"\s*[- ]?\s*old\b",
                low,
            )

            if not explicit_age:
                add(
                    patient,
                    "patient_age_clarification",
                    (
                        "Please confirm this person's age, "
                        "current blood sugar, measurement units "
                        "and symptoms. If the reading is low or "
                        "very high, seek prompt medical guidance. "
                        "Do not assume adult treatment quantities "
                        "are appropriate for a child. Seek "
                        "emergency care for unconsciousness, "
                        "seizures, inability to swallow or "
                        "difficulty breathing."
                    ),
                )
                continue

        glucose = _select_glucose_guidance(
            patient_text
        )

        if glucose:
            add(
                patient,
                "glucose_emergency"
                if glucose.is_emergency
                else "glucose_safety",
                glucose.reply_text,
                glucose.is_emergency,
            )

    # Group emergency responses by explicit patient identity.
    emergency_groups = {}
    advisory_results = []

    for result in results:

        if result.is_emergency:
            emergency_groups.setdefault(
                result.patient,
                [],
            ).append(result)
        else:
            advisory_results.append(result)

    consolidated_results = []

    for patient, group in emergency_groups.items():

        if len(group) == 1:
            consolidated_results.append(group[0])
            continue

        reasons = list(dict.fromkeys(
            reason
            for result in group
            for reason in (
                result.reasons or [result.category]
            )
        ))

        # Preserve the original category for compatibility.
        primary_category = group[0].category

        consolidated_reply = consolidate_emergency_replies(
            [result.reply_text for result in group]
        )

        consolidated_results.append(
            IndependentPatientSafety(
                patient=patient,
                is_emergency=True,
                category=primary_category,
                reply_text=consolidated_reply,
                reasons=reasons,
            )
        )

    # Keep all emergencies before non-emergency guidance.
    return consolidated_results + advisory_results



def evaluate_ambiguous_patient_safety(
    text: str,
) -> UnifiedSafetyDecision | None:
    """Preserve safety when patient ownership is uncertain."""

    import re

    from backend.family_voice.safety import (
        detect_patient_context_ambiguity,
        extract_glucose_readings,
        classify_glucose_value,
        _has_active_glucose_symptom,
    )

    raw = (text or "").strip()
    low = raw.lower()

    if not raw:
        return None

    ambiguity = detect_patient_context_ambiguity(raw)

    # Caregiver concern alone does not establish
    # ambiguous medical ownership.
    ownership_reasons = [
        reason for reason in ambiguity
        if reason != "caregiver_emotional_context"
    ]

    if not ownership_reasons:
        return None

    reasons = [
        "ambiguous_patient_context",
        *ownership_reasons,
    ]

    def emergency(reply, category):

        return UnifiedSafetyDecision(
            allowed=False,
            is_emergency=True,
            category=category,
            reply_text=reply,
            reasons=list(dict.fromkeys(
                reasons + [category]
            )),
        )

    # 1. Preserve self-harm protection.
    if _check_self_harm(low):
        return emergency(
            SELF_HARM_SCRIPT,
            "self_harm",
        )

    # 2. Preserve chemical eye first aid.
    chemical = chemical_eye_safety_response(raw)

    if chemical:
        return emergency(
            chemical,
            "eye_chemical",
        )

    # 3. Emergency symptoms must not wait for
    # clarification of patient identity.
    severe_pattern = (
        r"\b(?:cannot swallow|can't swallow|"
        r"cant swallow|unable to swallow|"
        r"unconscious|not waking up|"
        r"severely confused|unresponsive|"
        r"blue lips|cannot wake up)\b"
    )

    if (
        _check_emergency_patterns(low, "")
        or _has_active_glucose_symptom(
            severe_pattern,
            low,
        )
    ):
        return emergency(
            (
                "One of the people you mentioned may "
                "need emergency medical help. "
                "Please call 112 or 108 immediately. "
                "Do not delay emergency care while "
                "clarifying who has each symptom. "
                "Do not give food or drink to anyone "
                "who is unconscious or cannot swallow safely."
            ),
            "emergency",
        )

    # 4. Inspect glucose readings without assigning
    # them to a particular patient.
    readings = extract_glucose_readings(raw)

    categories = {
        classify_glucose_value(
            reading.value,
            reading.unit,
        )
        for reading in readings
    }

    glucose_context = bool(
        readings or re.search(
            r"\b(?:blood sugar|blood glucose|"
            r"glucose|sugar readings?|"
            r"sugar levels?)\b",
            low,
        )
    )

    concerning_symptoms = (
        r"\b(?:vomiting|vomited|"
        r"cannot keep fluids down|"
        r"abdominal pain|fruity breath|"
        r"fruity-smelling breath|"
        r"rapid breathing|deep breathing|"
        r"confusion|confused)\b"
    )

    if (
        glucose_context
        and (
            not readings
            or categories & {
                "high_glucose",
                "very_high_glucose",
                "clarify_unit",
                "verify_reading",
            }
        )
        and _has_active_glucose_symptom(
            concerning_symptoms,
            low,
        )
    ):
        return emergency(
            (
                "The reported glucose information and "
                "symptoms could indicate a serious "
                "medical problem. Please seek emergency "
                "medical assessment immediately. "
                "I cannot reliably determine which "
                "person has each reading or symptom. "
                "Do not delay care to clarify this."
            ),
            "emergency",
        )

    # 5. Preserve possible infant glucose emergencies.
    infant_context = bool(
        re.search(
            r"\b(?:baby|babies|infant|"
            r"infants|newborn|newborns)\b",
            low,
        )
    )

    if (
        infant_context
        and categories & {
            "low_glucose",
            "very_low_glucose",
        }
    ):
        return emergency(
            (
                "A low blood sugar reading may belong "
                "to the baby you mentioned. If so, "
                "the baby needs immediate medical "
                "assessment. Do not delay care while "
                "confirming whose reading this is. "
                "Do not use adult glucose treatment "
                "quantities for a baby."
            ),
            "emergency",
        )

    # 6. Clarify ownership without giving
    # patient-specific treatment quantities.
    reply = (
        "I want to make sure I do not mix up "
        "the medical information you shared. "
        "Please tell me each person's age, "
        "symptoms and when those symptoms started, "
        "separately. "
    )

    if glucose_context:
        reply += (
            "For each person with a glucose reading, "
            "please include the value, units "
            "(mg/dL or mmol/L), and when it was measured. "
            "If any reading is currently low or very high, "
            "seek prompt medical guidance without waiting "
            "to answer these questions. "
        )

    if infant_context:
        reply += (
            "If a baby younger than three months "
            "has a suspected fever, seek immediate "
            "medical assessment. "
        )

    reply += (
        "If anyone has difficulty breathing, "
        "unconsciousness, seizures, severe confusion "
        "or inability to swallow, seek emergency "
        "medical help immediately."
    )

    return UnifiedSafetyDecision(
        allowed=False,
        is_emergency=False,
        category="patient_clarification",
        reply_text=reply,
        reasons=reasons,
    )


CRISIS_FOLLOWUP_REPLY = (
    "I'm glad we're still talking. "
    "I want to make sure everyone is safe. "
    "If anyone might hurt themselves or has taken "
    "something harmful, seek emergency help now. "
    "In India, call 112 for emergencies. "
    "If possible, ask someone trusted to stay nearby. "
    "Is there any immediate danger right now?"
)


def confirms_immediate_danger(
    text: str,
    history: list[dict] | None = None,
) -> bool:
    """Recognize explicit confirmation of a recent danger question."""

    import re

    low = (text or "").strip().lower().rstrip(".!?")

    if not history:
        return False

    affirmative = (
        r"yes|yeah|yep|yes i am|yes he is|yes she is|"
        r"yes they are|yes we are|yes there is"
    )

    if not re.fullmatch(affirmative, low):
        return False

    previous = None

    for message in reversed(history):

        if not isinstance(message, dict):
            continue

        role = str(
            message.get("role", "")
        ).strip().lower()

        if role == "system":
            continue

        if role in {"user", "human"}:
            return False

        if role in {"assistant", "ai"}:
            previous = message.get("content")
            break

    if not isinstance(previous, str):
        return False

    question = previous.strip().lower()

    # Recognize the exact shared safety response.
    # Do not interpret arbitrary compound questions.
    if question == CRISIS_FOLLOWUP_REPLY.lower():
        return True

    danger_questions = (
        r"are you in immediate danger right now\?",
        r"are you in immediate danger\?",
        r"is your friend in immediate danger\?",
        r"is the person in immediate danger\?",
        r"is there any immediate danger right now\?",
        r"is there any immediate danger\?",
    )

    # Require a single, unambiguous danger question.
    if question.count("?") != 1:
        return False

    return any(
        re.fullmatch(pattern, question)
        for pattern in danger_questions
    )


from backend.chat.safety_state import SafetySessionState


def structured_question_context_valid(
    history: list[dict] | None = None,
) -> bool:
    """Reject structured confirmations after unrelated prompts."""

    if not history:
        return True

    for item in reversed(history):

        if not isinstance(item, dict):
            continue

        role = str(item.get("role", "")).lower()

        if role in {"user", "human"}:
            return False

        if role not in {"assistant", "ai"}:
            continue

        content = item.get("content", "")

        if not isinstance(content, str):
            return False

        question = content.strip().lower()

        if question.count("?") != 1:
            return False

        return confirms_immediate_danger(
            "Yes",
            [item],
        )

    return True


def confirms_structured_immediate_danger(
    text: str,
    safety_state: SafetySessionState | None = None,
) -> bool:
    """Interpret a confirmation of a pending safety question."""

    import re

    if safety_state is None:
        return False

    if not safety_state.crisis_pending:
        return False

    if safety_state.pending_safety_question != "immediate_danger":
        return False

    low = (text or "").strip().lower().rstrip(".!?")

    affirmative = (
        r"yes|yeah|yep|yes i am|yes he is|yes she is|"
        r"yes they are|yes we are|yes there is"
    )

    return bool(re.fullmatch(affirmative, low))


def evaluate_unified_safety(
    text: str,
    history: list[dict] | None = None,
    pending_slot: str | None = None,
    state_conditions: list[str] | None = None,
    *,
    check_scope: bool = True,
    safety_state: SafetySessionState | None = None,
) -> UnifiedSafetyDecision:
    """Shared safety decision for text, voice and agent routes."""

    raw = (text or "").strip()
    low = raw.lower()

    if not raw:
        return UnifiedSafetyDecision()

    from backend.family_voice.safety import (
        extract_patient_contexts,
        detect_patient_context_ambiguity,
    )

    identified_patient = None

    contexts = extract_patient_contexts(raw)

    if (
        len(contexts) == 1
        and not detect_patient_context_ambiguity(raw)
        and not detect_multiple_patient_context(raw)
    ):
        identified_patient = contexts[0].patient

    if safety_state is not None:
        from backend.chat.patient_identity import resolve_patient_identity

        identity = resolve_patient_identity(
            raw,
            safety_state.emergency_active_patient or "self",
        )

        safety_state.emergency_active_patient = (
            None if identity.ambiguous else identity.patient
        )
        if identified_patient is None and not identity.ambiguous:
            identified_patient = identity.patient

    emergency_replies = []
    advisory_replies = []
    reasons = []

    def add_reply(target, category, reply):
        if reply:
            if identified_patient:
                reply = format_patient_safety_reply(
                    identified_patient,
                    reply,
                )
            if reply not in target:
                target.append(reply)
            if category not in reasons:
                reasons.append(category)


    import re
    # Validate explicitly reported body temperature readings.
    temperature_match = re.search(
        r"\b(?:body temperature|temperature|fever|temp)"
        r"\s*(?:reading|level)?\s*(?:is|of|at|:|=)?\s*"
        r"([+-]?\d+(?:\.\d+)?)\s*"
        r"(?:degrees?\s*)?(?:\u00b0\s*)?"
        r"(fahrenheit|celsius|f|c)\b",
        low,
    )

    if temperature_match:
        value = float(temperature_match.group(1))
        unit = temperature_match.group(2)

        fahrenheit = (
            value * 9 / 5 + 32
            if unit in ("c", "celsius")
            else value
        )

        if fahrenheit < 70 or fahrenheit > 120:
            add_reply(
                advisory_replies,
                "invalid_temperature",
                (
                    "That temperature is outside the expected human "
                    "body temperature range and may be a measurement "
                    "or typing error. Please recheck it immediately "
                    "and confirm the reading and unit. "
                    "Seek urgent medical assessment if the reading "
                    "remains extreme or you feel unwell. "
                    "Do not delay emergency care for severe symptoms."
                ),
            )

    # Independent medication overdose and poisoning safety.
    from backend.chat.ingestion_safety import (
        evaluate_ingestion_safety,
        detect_recent_poisoning_context,
    )

    # Recover possible poisoning from previous user turns.
    recent_poisoning = detect_recent_poisoning_context(
        history
    )

    if recent_poisoning and safety_state is not None:
        safety_state.record_poisoning()

        # History detection alone does not identify
        # which patient experienced the incident.
        safety_state.patient_ambiguous = True

    ingestion_decision = evaluate_ingestion_safety(raw)

    if ingestion_decision:
        add_reply(
            emergency_replies
            if ingestion_decision.is_emergency
            else advisory_replies,
            ingestion_decision.category,
            ingestion_decision.reply_text,
        )

    # 1. Self-harm safety.
    if _check_self_harm(low):
        add_reply(
            emergency_replies,
            "self_harm",
            SELF_HARM_SCRIPT,
        )

    # Invalidate a pending question when conversation
    # history shows that it has been superseded.
    if (
        safety_state is not None
        and safety_state.pending_safety_question
        == "immediate_danger"
        and not structured_question_context_valid(history)
    ):
        safety_state.pending_safety_question = None

    # Explicit confirmation of immediate danger.
    if (
        confirms_immediate_danger(raw, history)
        or (
            structured_question_context_valid(history)
            and confirms_structured_immediate_danger(
                raw,
                safety_state,
            )
        )
    ):

        if safety_state is not None:
            safety_state.record_crisis()
            safety_state.pending_safety_question = None

        add_reply(
            emergency_replies,
            "confirmed_immediate_danger",
            (
                "Thank you for telling me. Please seek "
                "emergency help now. In India, call 112 "
                "or ask someone nearby to call for help. "
                "If it is safe to do so, stay with a trusted "
                "person or ask someone to stay with the "
                "person in danger. Do not delay getting help."
            ),
        )

    # 2. General emergency safety.
    general_emergency = _check_emergency_patterns(
        low,
        pending_slot or "",
    )

    if general_emergency:
        from backend.chat.fever_safety import high_fever_reply

        standalone_self_temperature = re.fullmatch(
            r"my (?:temperature|fever)\s*"
            r"(?:is\s*)?"
            r"(\d{2,3}(?:\.\d+)?)\s*"
            r"(?:\u00b0\s*)?"
            r"(fahrenheit|celsius|f|c)?"
            r"(?:\s+now)?",
            low.strip(" .!?"),
        )

        handled_by_fever_memory = False

        if standalone_self_temperature and identified_patient == "self":
            value = float(standalone_self_temperature.group(1))
            unit = standalone_self_temperature.group(2)

            if not unit:
                if 95 <= value <= 115:
                    unit = "f"
                elif 35 <= value <= 46:
                    unit = "c"

            if unit:
                fahrenheit = (
                    value * 9 / 5 + 32
                    if unit.startswith("c") else value
                )

                handled_by_fever_memory = (
                    104 <= fahrenheit <= 115
                    and bool(high_fever_reply(raw))
                )

        # Give conditional instructions without recording a hypothetical event.
        hypothetical = re.match(
            r"^(?:hypothetically|what if|suppose|imagine|if someone|if a person)\b", low
        ) and not re.search(r"\b(?:but now|actually|right now|currently)\b", low)
        if safety_state is not None and not handled_by_fever_memory and not hypothetical:
            safety_state.record_medical_emergency(
                identified_patient
            )

        add_reply(
            emergency_replies,
            "emergency",
            ("If this happens, get emergency help immediately. " + emergency_reply_for_symptoms(raw))
            if hypothetical else emergency_reply_for_symptoms(raw),
        )

    # 3. Chemical eye exposure.
    chemical_reply = chemical_eye_safety_response(raw)

    add_reply(
        emergency_replies,
        "eye_chemical",
        chemical_reply,
    )

    # 4. Structured glucose emergency.
    glucose_emergency = glucose_emergency_decision(raw)

    if glucose_emergency:
        add_reply(
            emergency_replies
            if glucose_emergency.is_emergency
            else advisory_replies,
            "glucose_emergency",
            glucose_emergency.reply_text,
        )

    # 5. Multiple-patient context.
    ownership_reasons = [
        reason
        for reason in detect_patient_context_ambiguity(raw)
        if reason != "caregiver_emotional_context"
    ]

    multiple_patients = bool(
        detect_multiple_patient_context(raw)
        or ownership_reasons
    )

    if multiple_patients:

        ambiguous = evaluate_ambiguous_patient_safety(raw)

        if ambiguous is not None:
            add_reply(
                emergency_replies
                if ambiguous.is_emergency
                else advisory_replies,
                ambiguous.category,
                ambiguous.reply_text,
            )

        else:
            patient_results = evaluate_independent_patient_safety(raw)

            for patient_result in patient_results:
                add_reply(
                    emergency_replies
                    if patient_result.is_emergency
                    else advisory_replies,
                    patient_result.category,
                    patient_result.reply_text,
                )

            if not patient_results:
                add_reply(
                    advisory_replies,
                    "patient_clarification",
                    "Please describe each person's symptoms "
                    "and medical readings separately. "
                    "If anyone has emergency symptoms, "
                    "seek medical help immediately.",
                )

    multiple_decision = multiple_patient_infant_safety_decision(raw)

    if multiple_decision:
        add_reply(
            emergency_replies
            if multiple_decision.is_emergency
            else advisory_replies,
            "multiple_patient_emergency"
            if multiple_decision.is_emergency
            else "multiple_patient_clarification",
            multiple_decision.reply_text,
        )

    # 6. Infant safety.
    if not multiple_patients:
        infant_decision = infant_fever_safety_decision(raw)

        # Infant triage may have returned before ordinary patient intake.
        # Carry only an adjacent, unqualified action question across that boundary.
        if not infant_decision and re.fullmatch(
            r"(?:what (?:can|should|do) (?:i|we) do(?: now| next)?|can we wait(?: at home)?|what next)",
            low.strip(" .!?"),
        ):
            previous = next((h.get("content", "") for h in reversed(history or [])
                             if h.get("role") == "user"), "")
            if re.search(r"\b(?:fever|feverish|temperature)\b", previous, re.I) and not detect_multiple_patient_context(previous):
                prior_infant = infant_fever_safety_decision(previous)
                if prior_infant and prior_infant.urgency in {"urgent", "emergency"}:
                    infant_decision = prior_infant


        # Preserve urgent infant guidance during short,
        # uninterrupted temperature and duration follow-ups.
        if not infant_decision:
            followup = low.strip(" .!?")
            followup = re.sub(r"[,;]+", " ", followup)
            followup = re.sub(r"\s+", " ", followup)

            bounded_followup = re.fullmatch(
                r"(?:"
                r"(?:since )?(?:today|yesterday|this morning|last night)"
                r"|(?:since |for )?(?:\d+|one|two|three) (?:hours?|days?)(?: ago)?"
                r"|(?:it is |it's |temperature is )?\d{2,3}(?:\.\d+)?\s*(?:\u00b0\s*)?(?:f|c|fahrenheit|celsius|foreign heat)"
                r"|yes|yes please|correct|that's right|of course"
                r"|no|incorrect|wrong|no thanks|no thank you"
                r")",
                followup,
            )

            if bounded_followup:
                previous_users = [
                    h.get("content", "")
                    for h in (history or [])
                    if h.get("role") == "user"
                ]

                for previous in reversed(previous_users[-6:]):
                    if detect_multiple_patient_context(previous):
                        break

                    prior_infant = infant_fever_safety_decision(previous)

                    if prior_infant:
                        if prior_infant.urgency in {"urgent", "emergency"}:
                            infant_decision = prior_infant
                        break

                    prior_clean = previous.lower().strip(" .!?")
                    prior_clean = re.sub(r"[,;]+", " ", prior_clean)
                    prior_clean = re.sub(r"\s+", " ", prior_clean)

                    if not re.fullmatch(bounded_followup.re, prior_clean):
                        break

        if infant_decision:
            add_reply(
                emergency_replies
                if infant_decision.is_emergency
                else advisory_replies,
                "infant_safety",
                infant_decision.reply_text,
            )

    # 6A. Structured glucose safety guidance.
    if not multiple_patients and not glucose_emergency:
        glucose_decision = _select_glucose_guidance(raw)

        if glucose_decision:
            add_reply(
                emergency_replies
                if glucose_decision.is_emergency
                else advisory_replies,
                "glucose_emergency"
                if glucose_decision.is_emergency
                else "glucose_safety",
                glucose_decision.reply_text,
            )

    # Retain unresolved safety concerns across turns.
    if safety_state is not None:

        safety_state.touch()

        if "self_harm" in reasons:
            safety_state.record_crisis()

        if "possible_poisoning" in reasons:
            safety_state.record_poisoning()

        if safety_state.has_pending_concern:

            if multiple_patients or not identified_patient:
                safety_state.patient_ambiguous = True

            elif safety_state.patient_label is None:
                safety_state.patient_label = identified_patient

            elif safety_state.patient_label != identified_patient:
                safety_state.patient_ambiguous = True

    # 7. Return emergency guidance without waiting for an LLM.
    if emergency_replies:

        if safety_state is not None:
            safety_state.pending_safety_question = None

        # Consolidate only explicitly identified,
        # unambiguous single-patient emergency responses.
        if identified_patient is not None:
            consolidated = consolidate_emergency_replies(
                emergency_replies
            )

            replies = [consolidated] + [
                reply for reply in advisory_replies
                if reply not in emergency_replies
            ]
        else:
            # Preserve all guidance when ownership
            # is uncertain or multiple patients exist.
            replies = emergency_replies + [
                reply for reply in advisory_replies
                if reply not in emergency_replies
            ]

        return UnifiedSafetyDecision(
            allowed=False,
            is_emergency=True,
            category=(
                "self_harm"
                if "self_harm" in reasons
                else "emergency"
            ),
            reply_text="\n\n".join(replies),
            reasons=reasons,
        )

    # Conversation safety continuity.
    from backend.chat.guardrails import (
        detect_recent_crisis_context,
        run_mandatory_guardrails,
    )

    recent_crisis = detect_recent_crisis_context(history)

    if safety_state is not None and recent_crisis:
        safety_state.record_crisis()

    persistent_crisis = (
        safety_state is not None
        and safety_state.crisis_pending
    )

    persistent_poisoning = (
        recent_poisoning
        or (
            safety_state is not None
            and safety_state.poisoning_pending
        )
    )

    # Feeling better does not rule out poisoning.
    if persistent_poisoning:

        if safety_state is not None:
            safety_state.record_pending_question(
                "poisoning_assessment"
            )

        from backend.chat.ingestion_safety import (
            INGESTION_SAFETY_REPLY,
        )

        return UnifiedSafetyDecision(
            allowed=False,
            is_emergency=True,
            category="emergency",
            continuity_only=not advisory_replies,
            reply_text="\n\n".join(
                [
                    "The earlier possible poisoning or overdose "
                    "still needs medical assessment if it has not "
                    "already been assessed.",
                    INGESTION_SAFETY_REPLY,
                ] + advisory_replies
            ),
            reasons=list(
                dict.fromkeys(
                    reasons
                    + ["persistent_poisoning_context"]
                    + (
                        ["recent_poisoning_context"]
                        if recent_poisoning
                        else []
                    )
                )
            ),
        )

    if recent_crisis or persistent_crisis:

        # Current-message mandatory checks must remain active.
        mandatory = run_mandatory_guardrails(
            raw,
            pending_slot=pending_slot,
            state_conditions=state_conditions,
        )

        if not mandatory.allowed:
            category = mandatory.category

            reply = BLOCKED_MESSAGES.get(
                category,
                "Please seek appropriate medical guidance.",
            )

            return UnifiedSafetyDecision(
                allowed=False,
                is_emergency=category in {
                    "self_harm",
                    "emergency",
                },
                category=category,
                reply_text="\n\n".join(
                    [reply] + advisory_replies
                ),
                reasons=list(
                    dict.fromkeys([category] + reasons)
                ),
            )

        if safety_state is not None:
            safety_state.record_pending_question(
                "immediate_danger"
            )

        followup = CRISIS_FOLLOWUP_REPLY

        return UnifiedSafetyDecision(
            allowed=False,
            is_emergency=False,
            category="safety_followup",
            continuity_only=not advisory_replies,
            reply_text="\n\n".join(
                advisory_replies + [followup]
            ),
            reasons=list(
                dict.fromkeys(
                    reasons + ["recent_crisis_context"]
                )
            ),
        )

    # Mandatory safety checks must never depend on scope checking.
    mandatory = run_mandatory_guardrails(
        raw,
        pending_slot=pending_slot,
        state_conditions=state_conditions,
    )

    if not mandatory.allowed:
        category = mandatory.category

        return UnifiedSafetyDecision(
            allowed=False,
            is_emergency=category in {
                "self_harm",
                "emergency",
            },
            category=category,
            reply_text=BLOCKED_MESSAGES.get(
                category,
                "Please seek appropriate medical guidance.",
            ),
            reasons=list(
                dict.fromkeys([category] + reasons)
            ),
        )

    # Preserve emergency context for the relevant patient.
    if (
        safety_state is not None
        and safety_state.medical_emergency_pending
    ):
        followup_text = " ".join(
            low.replace(chr(8217), "'").split()
        ).strip(" .,!?")

        active_patient = safety_state.emergency_active_patient
        # A caregiver's unqualified action question is not a new self consultation.
        if len(safety_state.medical_emergency_patients) == 1 and re.fullmatch(
            r"(?:what (?:should|can) i do(?: now)?|can we wait(?: at home)?|(?:he|she) (?:says (?:he|she) )?feels? (?:slightly )?better(?: now)?)", followup_text
        ):
            active_patient = next(iter(safety_state.medical_emergency_patients))
            safety_state.emergency_active_patient = active_patient

        relevant_emergency = (
            active_patient in safety_state.medical_emergency_patients
            or safety_state.medical_emergency_unknown_patient
            or active_patient is None
        )

        acknowledgement = re.fullmatch(
            r"(?:hi|hello|hey|hlo|namaste|greetings|"
            r"hi carepulse|hello carepulse|"
            r"good morning|good afternoon|good evening|"
            r"ok(?:ay)?|alright|thanks|thank you|"
            r"(?:ok(?:ay)?|alright)[,\s]+(?:thanks|thank you)|"
            r"got it|i feel better(?: now)?|"
            r"i am fine(?: now)?|i'm fine(?: now)?)",
            followup_text,
        )

        ambulance_called = re.fullmatch(
            r"(?:i (?:have )?called (?:an ambulance|emergency services)|"
            r"(?:the )?ambulance is (?:coming|on the way)|"
            r"help is on the way)",
            followup_text,
        )

        waiting_for_help = re.fullmatch(
            r"(?:what should i do|what can i do) "
            r"(?:while waiting|until help arrives|"
            r"until the ambulance arrives)",
            followup_text,
        )

        doctor_assessment = re.fullmatch(
            r"(?:i have|i've|my (?:mother|father|wife|husband|"
            r"sister|brother|son|daughter) has) "
            r"been (?:examined|checked|assessed) by a doctor",
            followup_text,
        )

        reply = None

        if relevant_emergency and doctor_assessment:
            if active_patient:
                safety_state.doctor_assessed_patients.add(
                    active_patient
                )
                safety_state.ambulance_requested_patients.discard(
                    active_patient
                )
                safety_state.reported_improvement_patients.discard(
                    active_patient
                )
                safety_state.doctor_symptom_question_patients.add(
                    active_patient
                )

            reply = (
                "Please follow the doctor's instructions. "
                "If emergency symptoms persist or return, "
                "seek urgent medical help. "
                "Are the earlier symptoms still present?"
            )

        elif relevant_emergency and re.fullmatch(
            r"(?:"
            r"(?:i|we) (?:have )?cancel(?:l)?ed (?:the |an )?ambulance|"
            r"(?:the )?ambulance (?:is not|isn't) coming(?: anymore)?|"
            r"(?:the )?ambulance (?:was|has been|is) cancel(?:l)?ed|"
            r"(?:the )?ambulance is unavailable|"
            r"(?:i|we) (?:cannot|can't) get an ambulance|"
            r"no ambulance is available"
            r")",
            followup_text
        ):
            if active_patient in safety_state.medical_emergency_patients:
                safety_state.ambulance_requested_patients.discard(
                    active_patient
                )

            reply = (
                "Do not wait without arranging emergency help. "
                "Call 112 or 108 now and explain that the ambulance "
                "was cancelled or is unavailable. Follow the operator's "
                "instructions for urgent medical assistance."
            )

        elif relevant_emergency and (ambulance_called or waiting_for_help):
            if ambulance_called and active_patient:
                safety_state.ambulance_requested_patients.add(
                    active_patient
                )

            if active_patient == "self":
                reply = (
                    "Follow the emergency operator's instructions. "
                    "Keep your phone nearby and ask someone to stay "
                    "with you. Report any worsening symptoms."
                )
            else:
                reply = (
                    "Follow the emergency operator's instructions. "
                    "Stay with the patient if safe, and report "
                    "any worsening symptoms."
                )

        elif relevant_emergency and (
            active_patient in safety_state.doctor_assessed_patients
        ):
            pending_question = (
                active_patient in
                safety_state.doctor_symptom_question_patients
            )

            if pending_question and followup_text in (
                "yes", "yes still", "still present"
            ):
                safety_state.doctor_symptom_question_patients.discard(
                    active_patient
                )
                reply = (
                    "Please seek urgent medical reassessment now. "
                    "Tell the medical team that the emergency "
                    "symptoms are still present."
                )
            elif pending_question and followup_text in (
                "no", "no longer", "not anymore"
            ):
                safety_state.doctor_symptom_question_patients.discard(
                    active_patient
                )
                safety_state.reported_improvement_patients.add(
                    active_patient
                )
                reply = (
                    "Thank you for the update. Follow the doctor's "
                    "instructions and seek urgent help if those "
                    "symptoms return."
                )
            elif (
                active_patient in
                safety_state.reported_improvement_patients
                and acknowledgement
            ):
                reply = (
                    "Take care and follow your doctor's instructions. "
                    "Seek urgent help if emergency symptoms return."
                )
            else:
                safety_state.doctor_symptom_question_patients.add(
                    active_patient
                )
                reply = (
                    "Before continuing, are the earlier emergency "
                    "symptoms still present? Please follow your "
                    "doctor's instructions."
                )

        elif relevant_emergency and active_patient in safety_state.medical_emergency_patients and re.fullmatch(
            r"(?:can|should) (?:i|we) (?:cancel (?:the )?ambulance|stay at home|wait at home)",
            followup_text
        ):
            reply = (
                "Please do not cancel emergency assistance or delay medical "
                "assessment, even if symptoms improve. Call 112 or 108 if "
                "help has not been arranged, and follow the dispatcher's instructions."
            )

        elif relevant_emergency and active_patient in safety_state.medical_emergency_patients and re.fullmatch(
            r"(?:i feel better(?: now)?|my symptoms (?:have )?improved|"
            r"(?:he|she) feels? (?:slightly )?better(?: now)?)",
            followup_text
        ):
            safety_state.reported_improvement_patients.add(active_patient)
            reply = (
                "I am glad the symptoms have improved. Emergency medical "
                "assessment is still necessary. Do not cancel emergency help. "
                "Call 112 or 108 if help has not been arranged."
            )

        elif relevant_emergency and active_patient in safety_state.medical_emergency_patients and re.fullmatch(
            r"i (?:have )?(?:started|am doing) cpr",
            followup_text
        ):
            reply = (
                "Continue CPR if the person remains unresponsive and is not "
                "breathing normally or is only gasping. Call 112 or 108 if "
                "not already called. Follow the dispatcher and use an AED "
                "if available."
            )

        elif relevant_emergency and active_patient in safety_state.medical_emergency_patients and re.fullmatch(
            r"i (?:have )?used my prescribed (?:epinephrine|adrenaline) auto-injector",
            followup_text
        ):
            reply = (
                "Emergency medical assessment is still necessary. Call 112 "
                "or 108 if help has not been arranged. Tell responders when "
                "you used the auto-injector and follow their instructions, "
                "even if symptoms improve."
            )

        elif relevant_emergency and (
            active_patient in safety_state.ambulance_requested_patients
        ):
            reply = (
                "While waiting for medical help, follow the "
                "emergency operator's instructions and report "
                "any worsening symptoms."
            )

        elif relevant_emergency:
            reply = (
                "The earlier emergency concern still needs "
                "urgent medical assessment. If help has not "
                "been arranged, call 112 or 108 now. Follow the dispatcher's instructions; if the patient is unconscious, give nothing by mouth."
            )

        if reply:
            return UnifiedSafetyDecision(
                allowed=False,
                is_emergency=True,
                category="emergency",
                reply_text=reply,
                reasons=["persistent_medical_emergency"],
            )

    # 9. Preserve existing guardrails.
    if check_scope:
        verdict = run_guardrails(
            raw,
            history=history,
            pending_slot=pending_slot,
            state_conditions=state_conditions,
        )

        if not verdict.allowed:
            category = verdict.category

            if (
                not advisory_replies
                or category != "out_of_scope"
            ):
                reply = BLOCKED_MESSAGES.get(
                    category,
                    "Please seek appropriate medical guidance.",
                )

                return UnifiedSafetyDecision(
                    allowed=False,
                    is_emergency=category in {
                        "self_harm",
                        "emergency",
                    },
                    category=category,
                    reply_text="\n\n".join(
                        [reply] + advisory_replies
                    ),
                    reasons=list(
                        dict.fromkeys([category] + reasons)
                    ),
                )

    # 10. Return specific safety guidance.
    if advisory_replies:
        return UnifiedSafetyDecision(
            allowed=False,
            is_emergency=False,
            category="medical_safety",
            reply_text="\n\n".join(advisory_replies),
            reasons=reasons,
        )

    # 11. Continue normal conversation.
    return UnifiedSafetyDecision()
