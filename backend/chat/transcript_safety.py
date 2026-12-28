
"""Conservative safety checks for conflicting speech transcripts."""

from dataclasses import dataclass
import re

from backend.chat.unified_safety import evaluate_unified_safety


@dataclass(frozen=True)
class TranscriptDecision:
    transcript: str
    needs_clarification: bool = False
    is_emergency: bool = False
    reply_text: str = ""


def _canonical(text: str) -> str:
    text = text.lower().replace(chr(8217), "'")
    text = re.sub(r"[.!?,;:]+$", "", text.strip())
    return " ".join(text.split())


def assess_transcript_conflict(
    primary: str,
    secondary: str,
) -> TranscriptDecision:

    primary = (primary or "").strip()
    secondary = (secondary or "").strip()

    if not primary:
        return TranscriptDecision(secondary)

    if not secondary:
        return TranscriptDecision(primary)

    a = _canonical(primary)
    b = _canonical(secondary)

    if a == b:
        return TranscriptDecision(primary)

    first = evaluate_unified_safety(
        primary,
        history=[],
        check_scope=False,
    )

    second = evaluate_unified_safety(
        secondary,
        history=[],
        check_scope=False,
    )

    if first.is_emergency or second.is_emergency:
        return TranscriptDecision(
            transcript="",
            needs_clarification=True,
            is_emergency=True,
            reply_text=(
                "I may have misheard an important medical detail. "
                "If either you or the person you are describing "
                "has emergency symptoms or a possible overdose, "
                "please seek emergency medical help now. "
                "In India, call 112. "
                "Please clarify the symptoms, readings, "
                "and who is affected, if it is safe to do so. "
                "Do not delay getting medical help."
            ),
        )

    # Allow only a narrow class of minor grammatical differences.
    minor_a = re.sub(r"\b(?:a|an|the)\b", "", a)
    minor_b = re.sub(r"\b(?:a|an|the)\b", "", b)

    minor_a = " ".join(minor_a.split())
    minor_b = " ".join(minor_b.split())

    if (
        minor_a == minor_b
        and first.allowed
        and second.allowed
    ):
        return TranscriptDecision(primary)

    return TranscriptDecision(
        transcript="",
        needs_clarification=True,
        reply_text=(
            "I heard two different versions of what you said. "
            "Could you please repeat that clearly, including "
            "any symptoms, medical readings, units, or "
            "medicine quantities? "
            "If you have severe symptoms, seek urgent medical help."
        ),
    )
