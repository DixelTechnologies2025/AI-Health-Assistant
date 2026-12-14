from threading import RLock

_HISTORY: dict[str, dict[str, list[dict[str, str]]]] = {}
_LOCK = RLock()
MAX_HISTORY = 40


def _validate_keys(session_id, patient):
    if not session_id or session_id == "default":
        raise ValueError("A unique session ID is required")

    patient = patient.strip().lower()

    if not patient:
        raise ValueError("Patient identity is required")

    return session_id, patient


def get_patient_history(session_id, patient):
    session_id, patient = _validate_keys(session_id, patient)

    with _LOCK:
        messages = _HISTORY.get(session_id, {}).get(patient, [])
        return [dict(message) for message in messages]


def append_patient_turn(
    session_id, patient, user_text, assistant_text
):
    session_id, patient = _validate_keys(session_id, patient)

    with _LOCK:
        patients = _HISTORY.setdefault(session_id, {})
        messages = patients.setdefault(patient, [])

        messages.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ])

        del messages[:-MAX_HISTORY]


def clear_patient_history(session_id):
    with _LOCK:
        return _HISTORY.pop(session_id, None) is not None
