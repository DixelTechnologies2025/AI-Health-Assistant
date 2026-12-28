"""Common in-memory consultation reset for text and voice."""

from backend.chat.consultation_history import (
    clear_consultation_history,
)
from backend.chat.patient_memory import clear_patient_memory
from backend.chat.patient_history import clear_patient_history
from backend.chat.conversation_state import reset_state
from backend.chat.dialog_state import _STATES


def reset_consultation_context(session_id: str) -> dict:
    """Clear consultation context without resolving emergencies."""

    if (
        not isinstance(session_id, str)
        or not session_id.strip()
        or session_id.strip() in ("default", "default_session")
    ):
        raise ValueError("A unique session ID is required")

    session_id = session_id.strip()

    history_cleared = clear_consultation_history(session_id)

    reset_state(session_id)
    reset_state(f"fv:{session_id}")

    clear_patient_memory(session_id)
    clear_patient_history(session_id)

    clear_patient_memory(f"fv:{session_id}")
    clear_patient_history(f"fv:{session_id}")

    _STATES.pop(session_id, None)
    _STATES.pop(f"fv:{session_id}", None)

    return {
        "ok": True,
        "session_id": session_id,
        "history_cleared": history_cleared,
        "safety_state_preserved": True,
        "scope": "in_memory_consultation_context",
    }
