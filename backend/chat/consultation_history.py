"""Common chronological history for text and voice consultations."""

from threading import RLock

_HISTORY: dict[str, list[dict[str, str]]] = {}
_LOCK = RLock()
MAX_HISTORY = 40


def _validate_session(session_id):
    if (
        not isinstance(session_id, str)
        or not session_id.strip()
        or session_id.strip() in ("default", "default_session")
    ):
        raise ValueError("A unique session ID is required")

    return session_id.strip()


def get_consultation_history(session_id):
    session_id = _validate_session(session_id)

    with _LOCK:
        return [
            dict(message)
            for message in _HISTORY.get(session_id, [])
        ]


def append_consultation_turn(
    session_id,
    user_text,
    assistant_text,
):
    session_id = _validate_session(session_id)

    if not isinstance(user_text, str) or not user_text.strip():
        return

    if not isinstance(assistant_text, str) or not assistant_text.strip():
        return

    with _LOCK:
        messages = _HISTORY.setdefault(session_id, [])

        messages.extend([
            {
                "role": "user",
                "content": user_text,
            },
            {
                "role": "assistant",
                "content": assistant_text,
            },
        ])

        del messages[:-MAX_HISTORY]


def clear_consultation_history(session_id):
    session_id = _validate_session(session_id)

    with _LOCK:
        return _HISTORY.pop(session_id, None) is not None
