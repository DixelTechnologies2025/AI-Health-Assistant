"""Patient-specific consultation memory."""

from dataclasses import dataclass, field
from backend.chat.dialog_state import DialogState


@dataclass
class PatientMemory:
    active_patient: str = "self"
    patients: dict[str, DialogState] = field(
        default_factory=dict
    )

    def get_patient(self, patient: str) -> DialogState:
        key = patient.strip().lower()

        if not key:
            raise ValueError("Patient identity is required")

        if key not in self.patients:
            self.patients[key] = DialogState()

        return self.patients[key]

    def switch_patient(self, patient: str) -> DialogState:
        state = self.get_patient(patient)
        self.active_patient = patient.strip().lower()
        return state

    def current(self) -> DialogState:
        return self.get_patient(self.active_patient)


from threading import RLock
from backend.chat.patient_identity import resolve_patient_identity

_SESSION_PATIENT_MEMORY: dict[str, PatientMemory] = {}
_MEMORY_LOCK = RLock()


def select_patient_state(
    session_id: str,
    text: str,
    name: str | None = None,
):
    """Resolve patient ownership before modifying consultation state."""

    if not session_id or session_id == "default":
        raise ValueError("An explicit session ID is required")

    with _MEMORY_LOCK:
        memory = _SESSION_PATIENT_MEMORY.setdefault(
            session_id, PatientMemory()
        )

        identity = resolve_patient_identity(
            text, memory.active_patient
        )

        if identity.ambiguous or not identity.patient:
            return identity, None

        state = memory.switch_patient(identity.patient)
        state.active_patient_identity = identity.patient

        if name and identity.patient == 'self':
            state.name = name

        return identity, state


def clear_patient_memory(session_id: str) -> bool:
    with _MEMORY_LOCK:
        return _SESSION_PATIENT_MEMORY.pop(
            session_id, None
        ) is not None


def get_patient_session_snapshot(session_id: str):
    """Read the shared patient state without creating or switching patients."""
    from copy import deepcopy
    from backend.chat.patient_history import get_patient_history

    with _MEMORY_LOCK:
        memory = _SESSION_PATIENT_MEMORY.get(session_id)

        if memory is None:
            return None

        patient = memory.active_patient
        state = memory.patients.get(patient)

        if state is None:
            return None

        facts = deepcopy(state.facts or {})
        facts["_patient_identity"] = patient

        return {
            "patient": patient,
            "topic": state.topic or "",
            "facts": facts,
            "turns": [
                {
                    "role": item["role"],
                    "text": item["content"],
                }
                for item in get_patient_history(session_id, patient)
            ],
        }


def remember_emergency_fever(
    session_id, text, reply, name=None
):
    """Save explicit current self-reported high fever safely."""
    import re
    from backend.chat.fever_safety import high_fever_reply
    from backend.chat.patient_history import append_patient_turn

    clean = text.lower().strip()

    match = re.fullmatch(
        r"(?:i have (?:a )?fever|my fever|my temperature)"
        r"\s*(?:(?:is|its|it's|it is|of)\s*)?"
        r"(\d{2,3}(?:\.\d+)?)\s*"
        r"(?:\u00b0\s*)?"
        r"(fahrenheit|celsius|f|c)?"
        r"(?:\s+(?:now|suggest food|suggest home remedy|"
        r"what should i eat|what should i do))?",
        clean.rstrip(" .!?"),
    )

    if not match:
        return False

    value = float(match.group(1))
    unit = match.group(2)

    if not unit:
        if 95 <= value <= 115:
            unit = "f"
        elif 35 <= value <= 46:
            unit = "c"
        else:
            return False

    unit = unit[0].upper()
    reading = f"{value:g}{unit}"
    fahrenheit = value * 9 / 5 + 32 if unit == "C" else value

    if not 104 <= fahrenheit <= 115:
        return False

    if not high_fever_reply(
        "temperature " + reading,
        topic="fever",
        pending="temp",
    ):
        return False

    with _MEMORY_LOCK:
        identity, state = select_patient_state(
            session_id, "I have fever", name=name
        )

        if state is None or identity.patient != "self":
            return False

        if state.topic != "fever":
            state.facts = {}

        state.topic = "fever"
        state.facts["temp"] = reading
        state.facts["_high_fever_alert"] = True
        state.facts.pop("_temp_correction", None)
        state.stage = "done"
        state.pending = None
        state.next_question = ""

        append_patient_turn(
            session_id, identity.patient, text, reply
        )

    return True


def get_active_patient_state(session_id: str):
    """Read the active patient state without creating or switching patients."""
    from copy import deepcopy

    with _MEMORY_LOCK:
        memory = _SESSION_PATIENT_MEMORY.get(session_id)

        if memory is None:
            return None

        state = memory.patients.get(memory.active_patient)
        return deepcopy(state) if state is not None else None
