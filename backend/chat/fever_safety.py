
"""Context-aware fever escalation for shared conversation routes."""

import re


def high_fever_reply(text, topic=None, pending=None):
    clean = str(text or "").strip().lower()
    clean = clean.replace(chr(8217), "'")
    clean = clean.rstrip(".!")

    if re.search(
        r"\b(yesterday|last night|last week|previously|used to|was|had|if|what|why|normal|not|no)\b",
        clean,
    ):
        return None

    pattern = (
        r"(?:(?:my )?(?:fever|temperature|temp)"
        r"(?: is| reached| increased to| went up to)?\s*"
        r"|it's\s+|it is\s+|now\s+)?"
        r"(\d{2,3}(?:\.\d+)?)"
        r"\s*(?:\u00b0\s*)?"
        r"(fahrenheit|celsius|f|c)?"
        r"(?:\s+now)?"
    )

    match = re.fullmatch(pattern, clean)

    if not match:
        return None

    value = float(match.group(1))
    unit = match.group(2)

    labelled = bool(
        re.search(r"\b(fever|temperature|temp)\b", clean)
    )

    if not labelled and topic != "fever":
        return None

    if not unit:
        if pending != "temp" and not labelled:
            return None

        if 95 <= value <= 115:
            unit = "f"
        elif 35 <= value <= 46:
            unit = "c"
        else:
            return None

    fahrenheit = (
        value * 9 / 5 + 32
        if unit in ("c", "celsius")
        else value
    )

    if fahrenheit < 103:
        return None

    if fahrenheit >= 104:
        return (
            "That is a very high temperature. "
            "Please seek urgent medical assessment now. "
            "If there is confusion, difficulty breathing, "
            "a seizure, or difficulty staying awake, "
            "call emergency services immediately."
        )

    return (
        "That is a high fever. Please contact a doctor "
        "promptly today. Rest and sip fluids if you can. "
        "Seek emergency help if severe symptoms develop."
    )


def clarify_temperature(text, state):
    """Retain an unconfirmed reading separately from the patient's measured facts."""
    q = text.lower().strip(" .?!")
    if state.topic != "fever" or state.facts.get("_temp_correction") or state.facts.get("_high_fever_alert"):
        return text, None
    m = re.fullmatch(r"(?:(?:my )?(?:temperature|temp|fever)(?: is)? |it is |it's )?(\d{2,3}(?:\.\d+)?)(?: degrees?)?", q)
    pending = state.facts.get("_unconfirmed_temp")
    if m:
        pending = state.facts["_unconfirmed_temp"] = m[1]
    if pending:
        unit = re.fullmatch(r"(?:it is |it's |degrees? )?(fahrenheit|celsius|f|c)", q)
        if unit:
            scale = unit[1][0]
            fahrenheit = float(pending) if scale == "f" else float(pending) * 1.8 + 32
            if not 70 <= fahrenheit <= 120:
                return text, "That reading is outside the expected range. Please recheck the number and unit immediately and seek urgent care if unwell."
            state.facts.pop("_unconfirmed_temp")
            return pending + " " + unit[1], None
        if re.search(r"\d\s*\u00b0?\s*(?:fahrenheit|celsius|f|c)\b", q):
            state.facts.pop("_unconfirmed_temp")
        elif m or re.search(r"what .*do|is .*high|should .*doctor", q):
            warning = high_fever_reply("temperature " + pending, topic="fever")
            if warning and not m:
                return text, "Please check the unit and contact a clinician promptly if this is a high reading. Seek emergency help for confusion or trouble breathing."
            if warning:
                scale = "Fahrenheit" if float(pending) >= 95 else "Celsius"
                return text, f"Please confirm whether the thermometer shows Celsius or Fahrenheit. If it reads {pending} {scale}, " + warning[0].lower() + warning[1:]
            return text, "Is that reading in Celsius or Fahrenheit?"
    return text, None


def interpret_temperature(text, state, history=None):
    low = (text or "").strip().lower()
    if not re.search(r"\b(?:is this high|is my temperature high|is that a fever|what does this temperature mean)\b", low):
        return None
    facts = getattr(state, "facts", None) or {}
    temp_str = str(facts.get("temp") or facts.get("temperature") or "")
    if not temp_str and history:
        for msg in reversed(history):
            if msg.get("role") == "user":
                m_hist = re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*(?:°\s*)?([cf])\b", str(msg.get("content", "")), re.I)
                if m_hist:
                    temp_str = f"{m_hist.group(1)} {m_hist.group(2).upper()}"
                    break
    if not temp_str:
        return None
    m_c = re.search(r"(\d{2}(?:\.\d+)?)\s*(?:°\s*)?c\b", temp_str, re.I)
    if m_c:
        c_val = float(m_c.group(1))
        f_val = round(c_val * 9.0 / 5.0 + 32.0, 1)
        return f"{c_val:g}°C ({f_val:.1f}°F) is a fever. Rest, stay hydrated within any fluid limits, and seek medical attention if it rises or symptoms worsen."
    m_f = re.search(r"(\d{2,3}(?:\.\d+)?)\s*(?:°\s*)?f\b", temp_str, re.I)
    if m_f:
        f_val = float(m_f.group(1))
        return f"{f_val:g}°F is a fever. Rest, stay hydrated within any fluid limits, and seek medical attention if it rises or symptoms worsen."
    return None
