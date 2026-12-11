"""Unified conversational greeting, emotional check-in, continuity, and voice-control matcher."""
from __future__ import annotations

import re
from typing import Any, List, Optional


_SYMPTOM_OR_URGENT_RE = re.compile(
    r"\b(?:fever|headache|headche|cough|cold|stomach|pain|hurt|hurts|dizzy|dizziness|"
    r"breathing|breath|vomit|vomiting|nausea|rash|allergy|gastric|acidity|diarrhea|"
    r"not\s+feeling\s+well|unwell|sick|ill|tablet|medicine|dosage|paracetamol|emergency)\b",
    re.I,
)


def _clean(text: str) -> str:
    s = (text or "").strip()
    # Collapse 3+ repeated letters (e.g., Hiiiii -> Hii, Hellooo -> Helloo)
    s = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", s)
    return s


def _strip_punct(s: str) -> str:
    return re.sub(r"[!.?,;:\s]+$", "", s.strip()).lower()


def _has_prior_assistant_turn(history: Optional[List[dict]]) -> bool:
    if not history:
        return False
    return any((m.get("role") == "assistant" and (m.get("content") or "").strip()) for m in history)


def _last_assistant_reply(history: Optional[List[dict]]) -> str:
    if not history:
        return ""
    for m in reversed(history):
        if m.get("role") == "assistant" and (m.get("content") or "").strip():
            return m["content"].strip()
    return ""


def _summarize_session(history: Optional[List[dict]], state: Any = None) -> str:
    symptoms = []
    if state is not None:
        topic = getattr(state, "active_topic", None) or getattr(state, "topic", None)
        if topic:
            symptoms.append(str(topic))
        for k in ("symptoms", "reported_symptoms"):
            vals = getattr(state, k, None)
            if isinstance(vals, (list, tuple, set)):
                symptoms.extend(str(v) for v in vals if v)
    user_msgs = [
        m.get("content", "").strip()
        for m in (history or [])
        if m.get("role") == "user" and (m.get("content") or "").strip()
    ]
    uniq_symp = list(dict.fromkeys(s.strip() for s in symptoms if s and s.strip()))
    if uniq_symp:
        return f"In our current conversation, you mentioned {', '.join(uniq_symp)}. How would you like to continue?"
    if len(user_msgs) > 1:
        recent = "; ".join(user_msgs[-3:-1])
        return f"So far in this chat, we were talking about: {recent}. What would you like to focus on next?"
    return "We just started chatting, so we haven't covered any health details yet. What's on your mind?"


def match_conversational_greeting(
    text: str,
    history: Optional[List[dict]] = None,
    state: Any = None,
) -> Optional[tuple[str, bool]]:
    """
    Returns (reply_text, clear_symptom_state) if `text` is a greeting, casual/emotional check-in,
    continuity prompt, or voice-control utterance. Returns None for clinical/symptom inputs.
    """
    raw = _clean(text)
    if not raw:
        return None

    low = _strip_punct(raw)

    # Never intercept actual symptom or medical queries (Category 4 clinical items)
    if _SYMPTOM_OR_URGENT_RE.search(low):
        return None

    prior_chat = _has_prior_assistant_turn(history)

    # --- Category 7: Voice-specific control & clarification commands ---
    if re.match(r"^(?:can\s+you\s+)?repeat(?:\s+that|\s+please)?$", low):
        prev = _last_assistant_reply(history)
        if prev:
            return prev, False
        return "I haven't said anything yet — how can I help you today?", False

    if re.match(r"^(?:no,?\s*)?(?:that'?s|that\s+is)\s+not\s+what\s+i\s+said$", low):
        return "I'm sorry I misunderstood that. Could you please say it again or clarify what you meant?", False

    if re.match(r"^(?:wait(?:,\s*wait)?,?\s*)?(?:listen\s+to\s+me|let\s+me\s+finish(?:\s+first)?|hold\s+on)$", low):
        return "I'm listening — go ahead and finish.", False

    if re.match(r"^(?:stop\s+talking|be\s+quiet|shut\s+up|stop)$", low):
        return "Okay, I've stopped. Let me know whenever you're ready.", False

    if re.match(r"^speak\s+slowly(?:,\s*please|\s+please)?$", low):
        return "Sure, I will speak more slowly and clearly. How can I help you?", False

    # --- Category 6: Continuity, memory, reset, thanks, goodbye ---
    if re.match(r"^(?:let'?s\s+start\s+(?:again|over)|start\s+(?:again|over)|reset\s+chat)$", low):
        return "Would you like to clear our current conversation and start fresh?", False

    if re.match(r"^do\s+you\s+remember\s+me$", low):
        if prior_chat:
            return f"I only have context from our current session. {_summarize_session(history, state)}", False
        return "I don't have saved personal memories from past sessions, only what you share with me right here. How can I help today?", False

    if re.match(r"^what\s+(?:were\s+we|are\s+we)\s+talking\s+about$", low):
        return _summarize_session(history, state), False

    if re.match(r"^(?:thank\s+you|thanks|thank\s+u|thx|ty)(?:\s+so\s+much|\s+asha)?$", low):
        return "You're welcome! Take care.", False

    if re.match(r"^(?:bye+|goodbye|see\s+you|take\s+care)(?:\s+asha)?$", low):
        return "Bye! Take care of yourself.", True

    if re.match(r"^(?:hello\s+again|hi\s+again|hey\s+again)$", low):
        return "Welcome back! What's on your mind?", False

    if re.match(r"^are\s+you\s+there\s+again$", low):
        return "Yes, I'm still here. How can I help?", False

    # --- Category 7/1: Combined greeting + question ("Hi, can you hear me?", "Hiiii, how are you?", "Good morning, how are you doing today?") ---
    if re.match(r"^(?:hi+|hello+|hey+)(?:,\s*|\s+)can\s+you\s+hear\s+me$", low):
        return "Yes, I'm listening and can hear you clearly. Go ahead.", False

    if re.match(r"^(?:hi+|hello+|hey+)(?:,\s*|\s+)how\s+are\s+you(?:\s+doing(?:\s+today)?)?$", low):
        return "I'm doing well, thank you! How are you feeling today?", False

    if re.match(r"^good\s+morning(?:,\s*|\s+)how\s+are\s+you(?:\s+doing(?:\s+today)?)?$", low):
        if prior_chat:
            return "Good morning! I'm doing well — how are you feeling right now?", False
        return "Good morning! I'm doing well, thank you. How are you feeling today?", False

    # Repeated greeting ("Hello, hello, hello!") -> single warm greeting
    if re.match(r"^(?:hello|hi|hey)(?:[,\s]+(?:hello|hi|hey)){1,4}$", low):
        return "Hello! I'm right here. How are you feeling today?", False

    # --- Category 1: Basic greetings (including repeat mid-conversation awareness) ---
    if re.match(r"^(?:hi+|hlo+|hello+|hey+)(?:\s+(?:asha|aasha|ashaa))?$", low):
        if prior_chat:
            return "I'm still right here with you. What would you like to talk about next?", False
        if low.startswith("hey"):
            return "Hey! How are you doing today?", False
        if low.startswith("hello"):
            return "Hello! How are you feeling today?", False
        return "Hi! How are you feeling today?", False

    if re.match(r"^(?:hi+|hii+)\s+dear$", low):
        return "Hi! How are you today?", False

    if re.match(r"^hi+\s+there$", low):
        return "Hi there! How are you today?", False

    if re.match(r"^hello+\s+there$", low):
        return "Hello! How can I help you today?", False

    if re.match(r"^hey+\s+buddy$", low):
        return "Hey! How are you doing?", False

    if re.match(r"^good\s+morning(?:\s+asha)?$", low):
        if prior_chat:
            return "Good morning! Let's pick up right where we left off — how are you feeling?", False
        return "Good morning! How are you feeling today?", False

    if re.match(r"^good\s+afternoon(?:\s+asha)?$", low):
        if prior_chat:
            return "Good afternoon! How are you feeling right now?", False
        return "Good afternoon! How are you doing?", False

    if re.match(r"^good\s+evening(?:\s+asha)?$", low):
        if prior_chat:
            return "Good evening! How are you feeling right now?", False
        return "Good evening! How are you feeling today?", False

    if re.match(r"^good\s+night(?:\s+asha)?$", low):
        return "Good night! Take care and sleep well.", True

    # --- Category 2: Casual greetings ---
    if re.match(r"^(?:what'?s\s+up|wassup|sup)$", low):
        return "Not much! How are you feeling today?", False

    if re.match(r"^how\s+are\s+you(?:\s+doing|\s+today)?$", low):
        return "I'm here and ready to help. How are you?", False

    if re.match(r"^how'?s\s+it\s+going$", low):
        return "Going well! How are you feeling?", False

    if re.match(r"^how\s+are\s+things$", low):
        return "I'm here with you. How are things on your side?", False

    if re.match(r"^are\s+you\s+there$", low):
        return "Yes, I'm here. What's going on?", False

    if re.match(r"^anyone\s+there$", low):
        return "Yes, I'm listening. Tell me what's happening.", False

    if re.match(r"^can\s+you\s+hear\s+me$", low):
        return "Yes, I can hear you. Go ahead.", False

    if re.match(r"^let'?s\s+talk$", low):
        return "Of course! What's on your mind?", False

    if re.match(r"^are\s+you\s+ready$", low):
        return "Absolutely. What would you like to talk about?", False

    # --- Category 3: Greetings with emotions ---
    if re.match(r"^(?:i'?m|i\s+am|iam)\s+happy(?:\s+today)?$", low):
        return "That's lovely! What made you happy?", False

    if re.match(r"^(?:i'?m|i\s+am|iam)\s+sad$", low):
        return "I'm sorry you're feeling down. Want to tell me about it?", False

    if re.match(r"^(?:i'?m|i\s+am|iam)\s+stressed(?:\s+out)?$", low):
        return "That sounds difficult. Take a breath. What's troubling you?", False

    if re.match(r"^(?:i'?m|i\s+am|iam)\s+tired$", low):
        return "Sounds like you need some rest. Was it a long day?", False

    if re.match(r"^(?:i'?m|i\s+am|iam)\s+bored$", low):
        return "Let's have a little chat. How has your day been?", False

    if re.match(r"^(?:i'?m|i\s+am|iam)\s+(?:feeling\s+)?lonely$", low):
        return "I'm here to listen. What's been happening?", False

    if re.match(r"^(?:i'?m|i\s+am|iam)\s+not\s+feeling\s+good$", low):
        return "I'm sorry. What's bothering you?", False

    if re.match(r"^today\s+was\s+(?:terrible|awful|bad|rough)$", low):
        return "I'm sorry you had a rough day. Want to talk about it?", False

    # --- Category 4 (Positive well-being portion) ---
    if re.match(r"^(?:yeah,?\s*|yes,?\s*|ok(?:ay)?,?\s*)?(?:i'?m|i\s+am|iam)\s+(?:doing\s+)?(?:very\s+|pretty\s+)?(?:fine|well|good|great|better)$", low):
        return "Glad to hear that!", True

    if re.match(r"^(?:yeah,?\s*|yes,?\s*|ok(?:ay)?,?\s*)?(?:i'?m|i\s+am|iam)\s+(?:okay|ok|alright)$", low):
        return "That's good. How can I help?", True

    # --- Category 5: Short and confusing messages ---
    if re.match(r"^hm+$", low):
        return "Take your time. What's on your mind?", False

    if re.match(r"^hm+\s+ok(?:ay)?$", low):
        return "Alright, take care.", False

    if re.match(r"^ok(?:ay)?$", low):
        return "Alright. I'm here if you need me.", False

    if re.match(r"^(?:yeah|yes)$", low):
        return "Okay! Go ahead.", False

    if re.match(r"^yup$", low):
        return "Got it!", False

    if re.match(r"^nothing(?:\s+much|\s+else)?$", low):
        return "That's okay. I'm here whenever you want to talk.", False

    return None
