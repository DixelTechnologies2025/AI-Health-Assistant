
"""Shared historical consultation recovery."""

import time
import re


def build_previous_consultation_reply(
    session, user_name="", now=None
):
    if not isinstance(session, dict):
        return None

    facts = session.get("facts") or {}

    if facts.get("_patient_identity") != "self":
        return None

    current_time = time.time() if now is None else now

    try:
        age = current_time - float(session["updated_at"])
    except (KeyError, TypeError, ValueError):
        return None

    if age < 0 or age > 7 * 86400:
        return None

    if session.get("topic") != "fever":
        return None

    if facts.get("_resolved"):
        return None

    temp = str(facts.get("temp") or "").strip()
    assoc = str(facts.get("assoc") or "").strip()

    name = str(user_name or "").strip().title()
    greeting = f"Hi, {name}!" if name else "Hi!"

    details = "a fever"

    if re.fullmatch(r"[0-9]{2,3}(?:[.][0-9]+)?F", temp):
        details += " of " + temp[:-1] + chr(176) + "F"

    if assoc.lower() in (
        "body pain and chills",
        "body pains and chills",
        "chills",
        "body pain",
        "sore throat",
    ):
        details += " with " + assoc.lower()

    return (
        f"{greeting} Last time, you mentioned {details}. "
        "How are you feeling today? "
        "Has your temperature come down?"
    )


def recovery_context(session, consent_granted=False, now=None):
    """Return historical context only when recovery memory is permitted."""
    if consent_granted is not True:
        return None

    if not build_previous_consultation_reply(session, now=now):
        return None

    facts = session["facts"]

    return {
        "topic": session["topic"],
        "previous_temperature": facts.get("temp"),
        "previous_symptoms": facts.get("assoc"),
        "previous_duration": facts.get("since"),
        "recorded_at": session["updated_at"],
    }


def is_recovery_greeting(text):
    clean = re.sub(r"[.!?]+$", "", str(text).strip().lower())

    return clean in {
        "hi", "hello", "hey", "hlo", "namaste",
        "hi carepulse", "hello carepulse",
        "good morning", "good afternoon", "good evening",
    }



def load_shared_recovery_session(
    auth_token,
    user_id,
    session_id,
    text,
    history=None,
    db_path=None,
):
    """Load consented historical consultation for the shared engine."""

    from backend.chat.account_memory import (
        authenticate_token,
        get_recovery_preference,
        get_recent_chat_session,
    )

    if not auth_token or not user_id or not session_id:
        return None

    if history or not is_recovery_greeting(text):
        return None

    authenticated_uid = authenticate_token(
        auth_token, db_path=db_path
    )

    if not authenticated_uid:
        return None

    if str(authenticated_uid) != str(user_id):
        return None

    if not get_recovery_preference(
        auth_token, db_path=db_path
    ):
        return None

    previous = get_recent_chat_session(
        authenticated_uid,
        exclude_session_id=session_id,
        db_path=db_path,
    )

    if not isinstance(previous, dict):
        return None

    if str(previous.get("user_id") or "") != str(authenticated_uid):
        return None

    if not recovery_context(
        previous, consent_granted=True
    ):
        return None

    return previous
