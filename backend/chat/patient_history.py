from threading import RLock

_HISTORY: dict[str, dict[str, list[dict[str, str]]]] = {}
_LOCK = RLock()
MAX_HISTORY = 40
_CONDITIONS = {}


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
        conditions = _CONDITIONS.pop(session_id, None)
        return _HISTORY.pop(session_id, None) is not None or conditions is not None


def update_reported_conditions(session_id, patient, text):
    """Record explicit reported diabetes history, not inferred diagnoses."""
    import re
    session_id, patient = _validate_keys(session_id, patient)
    q = text.lower().replace(chr(8217), "'").strip(" .!")
    subject = r"(?:i|my (?:mother|father|wife|husband|son|daughter|brother|sister|child)|he|she)"
    condition = r"(?:(type [12]) )?diabetes"
    positive = re.fullmatch(r"(?:actually,? )?" + subject + r" (?:also )?(?:have|has) " + condition, q)
    negative = re.fullmatch(r"(?:actually,? )?" + subject + r" (?:do not|don't|does not|doesn't) have " + condition, q)
    if not (positive or negative):
        return None
    with _LOCK:
        records = _CONDITIONS.setdefault(session_id, {})
        if negative:
            records.pop(patient, None)
            return "removed"
        kind = positive.group(1)
        records[patient] = (kind.capitalize() + " diabetes") if kind else records.get(patient, "Diabetes")
        return records[patient]


def get_reported_conditions(session_id, patient):
    session_id, patient = _validate_keys(session_id, patient)
    with _LOCK:
        value = _CONDITIONS.get(session_id, {}).get(patient)
        return [value] if value else []
