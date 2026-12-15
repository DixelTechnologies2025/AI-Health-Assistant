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
