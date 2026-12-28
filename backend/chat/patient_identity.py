"""Shared patient identity resolution for routine conversations."""

import re
from dataclasses import dataclass

from backend.family_voice.safety import (
    extract_patient_contexts,
    detect_patient_context_ambiguity,
)
from backend.chat.dialog_state import detect_patient_relation


@dataclass(frozen=True)
class PatientIdentity:
    patient: str | None
    ambiguous: bool = False
    reason: str = ""


def resolve_patient_identity(
    text: str,
    active_patient: str = "self",
) -> PatientIdentity:

    t = (text or "").lower().replace(chr(8217), "'").strip()

    if re.fullmatch(r"(?:what (?:should|can|could) i do(?: now| next)?|can we wait(?: at home)?) [ ]*", t.rstrip(" ?!." ) + " "):
        return PatientIdentity(active_patient or "self")

    if active_patient != "self" and re.fullmatch(
        r"(?:can|may|should|could) i (?:give|offer|feed) (?:some )?(?:honey|water|milk|medicine)[.?!]*", t
    ):
        return PatientIdentity(active_patient, False, "caregiver_followup")

    contexts = extract_patient_contexts(t)
    reasons = detect_patient_context_ambiguity(t)

    ownership_reasons = [
        reason for reason in reasons
        if reason != "caregiver_emotional_context"
    ]

    if ownership_reasons:
        return PatientIdentity(
            None, True, ", ".join(ownership_reasons)
        )

    if "caregiver_emotional_context" in reasons:
        return PatientIdentity(
            None, True, "caregiver_and_patient_context"
        )

    if len(contexts) > 1:
        return PatientIdentity(
            None, True, "multiple_patients"
        )

    if len(contexts) == 1:
        patient = contexts[0].patient

        if patient != "self" and re.search(
            r"\bi\s+(?:do not|don't|dont|no longer|did not|have not)\b",
            t,
        ):
            return PatientIdentity(
                None, True, "mixed_patient_statement"
            )

        return PatientIdentity(patient)

    # Keep caregiver questions attached to the active patient.
    if active_patient and active_patient != "self":
        clean_question = t.rstrip(" ?!.")

        caregiver_action = re.fullmatch(
            r"what (?:should|can|could) i do"
            r"(?: now| next| to help)?",
            clean_question,
        )

        caregiver_reference = re.fullmatch(
            r"(?:how|what) (?:can|should|could) i "
            r"(?:help|give|feed|care for|support) "
            r"(?:him|her)(?: now)?",
            clean_question,
        )

        if caregiver_action:
            return PatientIdentity(
                active_patient, False, "caregiver_followup"
            )

        if caregiver_reference:
            female_relations = {
                "mother", "wife", "sister",
                "daughter", "grandmother",
            }
            male_relations = {
                "father", "husband", "brother",
                "son", "grandfather",
            }

            if (
                active_patient in female_relations
                and re.search(r"\bhim\b", clean_question)
            ) or (
                active_patient in male_relations
                and re.search(r"\bher\b", clean_question)
            ):
                return PatientIdentity(
                    None, True, "conflicting_patient_reference"
                )

            return PatientIdentity(
                active_patient, False, "caregiver_followup"
            )

    # Recognize first-person questions before retaining patient context.
    if re.search(
        r"\b(?:should|can|could|may|must|do|did|am|will|would)\s+i\b",
        t,
    ):
        return PatientIdentity("self")

    relation = detect_patient_relation(t)

    if relation:
        return PatientIdentity(relation)

    if re.search(
        r"\bi\s+(?:do not|don't|dont|no longer|"
        r"should|have|had|feel|felt|am|was)\b"
        r"|\bmy\s+(?:temperature|temp|fever|"
        r"headache|blood sugar|blood pressure|"
        r"glucose|symptoms|pain|reading)\b",
        t,
    ):
        return PatientIdentity("self")

    if re.search(
        r"\b(?:he|she|his|her|him|they|their|them)\b",
        t,
    ):
        if active_patient == "self":
            return PatientIdentity(
                None, True, "unresolved_pronoun"
            )

        if re.search(r"\b(?:they|their|them)\b", t):
            return PatientIdentity(
                None, True, "unresolved_collective_pronoun"
            )

        if (
            active_patient in {"mother", "wife", "sister", "daughter", "grandmother"}
            and re.search(r"\b(?:he|his|him)\b", t)
        ) or (
            active_patient in {"father", "husband", "brother", "son", "grandfather"}
            and re.search(r"\b(?:she|her)\b", t)
        ):
            return PatientIdentity(
                None, True, "conflicting_patient_reference"
            )

    return PatientIdentity(
        active_patient or "self",
        False,
        "retained_context",
    )


def patient_response_instruction(patient: str) -> str:
    if patient == "self":
        return (
            "The user is the patient. Address the user directly."
        )

    return (
        f"The patient is the user's {patient}, not the user. "
        f"Refer to the patient as your {patient}. "
        "Address the user as a caregiver. "
        "Ask questions about the patient's symptoms and readings. "
        "Do not attribute the patient's condition to the caregiver. "
        "Do not mix facts from different patients."
    )


def patient_intake_question(question: str, patient: str) -> str:
    import re

    if not patient or patient == "self":
        return question

    subject = f"your {patient}"
    possessive = subject + "'s"

    rules = [
        (r"\bWhere exactly are you feeling the headache\b", f"Where exactly is {possessive} headache"),
        (r"\bdo you have\b", f"does {subject} have"),
        (r"\bDo you have\b", f"Does {subject} have"),
        (r"\bDo you also have\b", f"Does {subject} also have"),
        (r"\bAre you having\b", f"Is {subject} having"),
        (r"\bAre you feeling\b", f"Is {subject} feeling"),
        (r"\bDid you\b", f"Did {subject}"),
        (r"\bdid you\b", f"did {subject}"),
        (r"\byour\b", possessive),
    ]

    # Replace possessives before inserting patient references.
    for pattern, replacement in reversed(rules):
        question = re.sub(pattern, replacement, question)

    question = question.replace(
        "Is the pain on one side",
        f"Is {possessive} pain on one side",
    )

    return question
