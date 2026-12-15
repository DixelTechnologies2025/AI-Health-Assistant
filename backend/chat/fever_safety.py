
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
