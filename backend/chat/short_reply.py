"""Short, natural, one-question conversational reply formatter for CarePulse AI."""

from __future__ import annotations

import re
import threading

_ACTION = re.compile(
    r"\b(rest|drink|sip|take|find|keep|place|eat|have|avoid|use|wear|try|apply|wash|sleep|walk|"
    r"stay|put|do not|don't|please)\b",
    re.I,
)
_URGENT_KEYWORDS = (
    "108",
    "112",
    "ambulance",
    "emergency",
    "kidney",
    "dialysis",
    "fluid limit",
    "prescribed limit",
    "can't prescribe",
    "cannot prescribe",
    "3 months",
    "12 months",
    "reye",
    "botulism",
)
_EMPATHY_START = re.compile(
    r"^(oh|oho|sorry|i'm sorry|i am sorry|that sounds|that must|aw)\b",
    re.I,
)

GENERIC_Q = [
    "Since when do you have it?",
    "Is it mild, medium or strong?",
    "Any other symptoms with it?",
    "Did you take any medicine for it?",
    "Are you drinking water and eating well?",
    "Did you sleep well last night?",
    "Would you like a food idea?",
    "How are you feeling now?",
]

TOPIC_Q = {
    "headache|migraine|head": ["Is the pain on one side or all over?", "Any vomiting or blurry vision?"],
    "fever|temperature": ["Do you know your temperature?", "Are you having body pain or chills?"],
    "cough|cold|throat|nose": ["Is it a dry cough or with phlegm?", "Do you also have fever?"],
    "stomach|vomit|loose|diarr|acidity|gas": ["Any vomiting or loose motion?", "What did you eat last?"],
    "skin|rash|itch|allergy": ["Which part of the body is it on?", "Is it itching a lot?"],
    "eye|vision": ["Is it one eye or both?", "Is there any pain or watering?"],
    "sugar|diabet": ["What was your last sugar reading?", "Which medicine do you take?"],
    "bp|pressure": ["What was your last BP reading?", "Did you take your BP medicine today?"],
    "kidney|renal|dialysis": ["Has your doctor given you a daily fluid limit?"],
    "heart|chest|cardiac": ["Has your doctor given you any fluid restrictions?"],
    "period|cramp|menstrual": ["Is the pain very strong?", "Is the bleeding heavy?"],
    "cancer": ["Would you like to talk about food or questions for your doctor?"],
    "tired|fatigue|weak|sleep": ["How many hours did you sleep last night?", "When did the tiredness start?"],
}

_SESSION_LOCK = threading.Lock()
_SESSION_REPLIERS: dict[str, "ShortReplier"] = {}


def get_short_replier(conversation_id: str, max_words: int = 15) -> "ShortReplier":
    """Return a session-isolated ShortReplier instance."""
    key = conversation_id or "default"
    with _SESSION_LOCK:
        if key not in _SESSION_REPLIERS:
            _SESSION_REPLIERS[key] = ShortReplier(max_words=max_words)
        return _SESSION_REPLIERS[key]


def clear_short_replier(conversation_id: str) -> None:
    """Remove a session's ShortReplier instance on reset."""
    key = conversation_id or "default"
    with _SESSION_LOCK:
        _SESSION_REPLIERS.pop(key, None)


def _sentences(text: str) -> list[str]:
    t = re.sub(r"[*_#`>]+", "", text or "")
    t = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", t, flags=re.M)
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
    if parts and not re.search(r"[.!?]$", parts[-1]):
        parts.pop()
    return parts


def _trim(sentence: str, max_words: int) -> str:
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    cut = " ".join(words[:max_words])
    for sep in (",", " and ", " or ", " so "):
        i = cut.rfind(sep)
        if i > 15:
            cut = cut[:i]
            break
    return cut.rstrip(",;: ") + "."


def _one_question(q: str) -> str:
    q = q.strip()
    if len(q.split()) > 10:
        m = re.split(r",\s*(?:and|or)\s+|\s+and is\s+|\s+and are\s+|\s+and do\s+", q, maxsplit=1)
        if m and len(m[0].split()) >= 3:
            q = m[0].rstrip(" ,?") + "?"
    return q


class ShortReplier:
    """Formats ordinary responses into one short statement + at most one follow-up question."""

    def __init__(self, max_words: int = 15):
        self.max_words = max_words
        self.asked: list[str] = []

    def _fallback_question(self, context: str) -> str:
        pool: list[str] = []
        low = (context or "").lower()
        for keys, qs in TOPIC_Q.items():
            if re.search(keys, low):
                pool += qs
        pool += GENERIC_Q
        for q in pool:
            if q not in self.asked:
                return q
        self.asked.clear()
        return GENERIC_Q[-1]

    def __call__(self, text: str, user_text: str = "") -> str:
        sents = _sentences(text)
        joined = " ".join(sents).lower()
        if any(w in joined for w in _URGENT_KEYWORDS):
            return " ".join(sents)

        questions = [s for s in sents if s.endswith("?")]
        statements = [s for s in sents if not s.endswith("?")]

        q = _one_question(questions[-1]) if questions else ""
        if not q or q in self.asked or any(q.lower() == a.lower() for a in self.asked):
            q = self._fallback_question(f"{user_text} {text}")
        self.asked.append(q)

        q_words = len(q.split())
        budget = max(self.max_words - q_words, 4)
        empathy = next((s for s in statements if _EMPATHY_START.match(s)), "")
        if empathy:
            empathy = _trim(empathy.replace(" for you", ""), min(5, budget))
        tip = next((s for s in statements if s != empathy and _ACTION.search(s) and not _EMPATHY_START.match(s)), "")
        if not tip and statements and statements[0] != empathy:
            tip = statements[0]

        out = ""
        if empathy and tip and len(empathy.split()) + 3 <= budget:
            out = f"{empathy} {_trim(tip, budget - len(empathy.split()))}"
        elif tip:
            out = _trim(tip, budget)
        elif empathy:
            out = empathy

        combined = f"{out} {q}".strip()
        if len(combined.split()) > self.max_words:
            return q if len(q.split()) <= self.max_words else _trim(q, self.max_words).rstrip(".") + "?"
        return combined
