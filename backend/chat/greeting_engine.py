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


def _active_topic_label(state: Any) -> str:
    if state is None:
        return ""
    topic = (getattr(state, "active_topic", None) or getattr(state, "topic", None) or "").strip()
    return topic.replace("_", " ")


def _has_active_triage_question(state: Any) -> bool:
    if state is None:
        return False
    for attr in ("pending_slot", "pending", "next_question"):
        val = getattr(state, attr, None)
        if isinstance(val, str) and val.strip():
            return True
    return False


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


def match_safe_social_turn(text: str, history=None, state=None):
    """Only complete social utterances; never consume clinical or slot answers."""
    low = _strip_punct(_clean(text)).replace(chr(8217), "'")
    low = re.sub(r"\s+", " ", low)
    prefix = r"(?:hi+|hlo+|hello+|hey+|good morning|good afternoon|good evening|namaste|namaskaram|namaskar)"
    low = re.sub(r"^" + prefix + r"[!?,.;:]+\s*", "", low) if re.match(r"^" + prefix + r"[!?,.;:]+\s*\S", low) else low
    # Match complete social intents, not substrings of clinical messages.
    low = re.sub(r"\bwhat is up\b", "what's up", low)
    low = re.sub(r"\bit has been a while\b", "it's been a while", low)
    low = re.sub(r"\bhow is everything\b", "how's everything", low)
    if re.fullmatch(r"(?:how are you(?: doing)?(?: today)?|how is it going|how's it going)", low):
        return "I'm here and ready to chat. How are you?", False
    if re.fullmatch(r"(?:what's up|are you busy|are you available|can you help me)", low):
        return "I'm here to help. What's on your mind?", False
    if low == "what are your limitations":
        return "I can offer health guidance, but I cannot diagnose conditions or prescribe medicines.", False
    if re.fullmatch(r"(?:that helped|that was helpful|thanks for your help)", low):
        return "I'm glad it helped! Take care.", False
    if re.fullmatch(r"(?:talk later|talk to you later|catch you later)", low):
        return "Sure, take care!", False
    if re.fullmatch(r"(?:i feel|i am|i'm) (?:feeling )?overwhelmed", low):
        return "That sounds difficult. What's weighing on you right now?", False
    if re.fullmatch(r"(?:i need someone to listen|i just need to talk)", low):
        return "I'm here to listen. Share whatever you're comfortable with.", False
    for emotion, reply in (
        ("lonely", "I'm sorry you're feeling lonely. Would you like to talk?"),
        ("stressed(?: out)?", "That sounds stressful. What's been weighing on you?"),
        ("sad", "I'm sorry you're feeling sad. What's been happening?"),
        ("worried", "That sounds unsettling. What's worrying you?"),
    ):
        if re.fullmatch(r"(?:i feel|i am|i'm) (?:feeling )?" + emotion, low):
            return reply, False
    name = str(getattr(state, "name", "") or "").strip().title()
    if re.fullmatch(r"(?:can you tell me my profile name|what is my profile name|please use my profile name|can you greet me by my name)", low):
        if state is not None:
            state.preferred_name = ""
        return (f"Your profile name is {name}." if name else "I don't have a verified profile name."), False
    alias = re.fullmatch(r"please call me ([a-z][a-z -]{0,29})(?: in this conversation)?", low)
    if alias and state is not None and not _SYMPTOM_OR_URGENT_RE.search(alias[1]):
        preferred = alias[1].removesuffix(" in this conversation").strip().title()
        state.preferred_name = preferred
        return f"Of course, I'll call you {preferred} in this conversation.", False
    confirm = re.fullmatch(r"is my name ([a-z][a-z -]{0,29})", low)
    if confirm:
        return (f"Your profile name is {name}." if name else "I don't have a verified profile name."), False
    if re.fullmatch(r"(?:do you remember me|do you know my medical history)", low):
        return "I can use details you've shared in this consultation, but I won't assume your medical history.", False
    if re.fullmatch(r"(?:what's going on|how's your day going|how have you been|it's been a while|how's everything|how are things)", low):
        return "I'm here and ready to chat. How are things with you?", False
    if re.fullmatch(r"(?:can we talk|i need help|can you help me understand my symptoms|what can i help you with|what can i do for you|what seems to be the problem)", low):
        return "Of course. What's on your mind?", False
    if re.fullmatch(r"(?:i had a busy day|i feel stressed today|i am worried about my health|i'm worried about my health)", low):
        return "That sounds like a lot to handle. Would you like to talk about it?", False
    if low in ("నమస్తే", "నమస్కారం", "నమస్తే ఎలా ఉన్నావు?", "నమస్తే ఎలా ఉన్నావు", "నువ్వు ఎలా ఉన్నావు", "ela unnaru", "ela unnav"):
        return "Namaste! Meeru ela unnaru?", False
    if low in ("नमस्ते", "आप कैसे हैं"):
        return "Hello! How are you doing?", False
    if re.fullmatch(r"(?:are you (?:a doctor|a real person|human|real)|are you an ai|who are you|what(?:'s| is) your name|what can you do|how can you help(?: me)?)", low):
        return "I'm CarePulse AI, not a doctor or a human. I can help you understand health concerns and safe next steps.", False
    if re.fullmatch(r"(?:hi |hello |hey )?doctor", low):
        return "Hi! I'm CarePulse AI, your AI health assistant, not a doctor.", False
    if re.fullmatch(r"(?:thanks|thank you) for helping(?: me)?", low):
        return "You're welcome! Take care.", False
    if re.fullmatch(r"(?:long time no see|nice to meet you)", low):
        return "It's nice to chat with you! How have you been?", False
    if re.fullmatch(r"(?:i feel|i am|i'm) (?:feeling )?(?:stressed(?: out)?|lonely|sad|worried)|(?:i had a bad day|today was a bad day)", low):
        return "I'm sorry things are difficult right now. Would you like to talk about it?", False
    if re.fullmatch(r"(?:namaste|namaskaram|namaskar|ela unnaru|ela unnav|bagunnara|bagunnava|kaise ho|kaise hain)", low):
        return "Hello! How are you feeling today?", False
    if re.fullmatch(r"(?:greetings|morning|afternoon|evening|helo|helloo|hey assistant|hello carepulse|hey asha|hey there|hi :\)|hi :|\U0001F44B|hi+|hello+|hey+|hlo+|good morning|good afternoon|good evening|good night|how are you(?: doing)?(?: today)?|what are you (?:doing(?: now)?|up to)|what's up|how's it going|how(?: was| is|'s) your day|are you there|can you hear me|thank you(?: so much)?|thanks(?: a lot)?|bye|goodbye|see you later)", low):
        return match_conversational_greeting(low, history, state)
    return None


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

    low = low.replace(chr(8217), "'")
    low = re.sub(r"\s+", " ", low)

    # Normalize separators only after a greeting.
    # Keep the original medical input unchanged.
    low = re.sub(
        r"^(hi+|hlo+|hello+|hey+|good morning|good afternoon|good evening)[!?,.;:]+\s*",
        r"\1, ",
        low,
    ).strip()

    # Normalize complete greeting aliases only.
    greeting_aliases = {
        "greetings": "hello",
        "morning": "good morning",
        "afternoon": "good afternoon",
        "evening": "good evening",
        "helo": "hello",
        "helloo": "hello",
        "hey assistant": "hey",
        "hello carepulse": "hello",
        "hey asha": "hey",
        "hey there": "hey",
        "hi :)": "hi",
        "hi :": "hi",
        "\U0001F44B": "hi",
    }

    low = greeting_aliases.get(low, low)

    low = re.sub(
        r"^(?:and|okay|ok|well)[,\s]+(?=good night$|good morning$|good evening$|good afternoon$|bye$)",
        "",
        low,
    )


    # Never intercept actual symptom or medical queries (Category 4 clinical items)
    if _SYMPTOM_OR_URGENT_RE.search(low):
        return None

    prior_chat = _has_prior_assistant_turn(history)

    # Personalized, context-aware basic greetings.
    basic = re.fullmatch(
        r"(hi+|hlo+|hello+|hey+|good morning|good afternoon|good evening|good night)",
        low,
    )

    if basic:
        name = str(getattr(state, "name", "") or "").strip()
        name = name.split()[0] if name else ""

        if not name.isalpha() or len(name) > 40:
            name = ""

        name = name.capitalize() if name.islower() else name
        name_bit = f", {name}" if name and not prior_chat else ""
        kind = basic.group(1)

        if kind == "good night":
            return f"Good night{name_bit}. Take care and rest well.", False

        if kind == "good morning":
            return f"Good morning{name_bit}! How are you feeling this morning?", False

        if kind == "good afternoon":
            return f"Good afternoon{name_bit}! How has your day been so far?", False

        if kind == "good evening":
            return f"Good evening{name_bit}! How are things with you today?", False

        if prior_chat:
            previous = _last_assistant_reply(history).lower()

            if "nice to hear from you" in previous:
                return "Hey! What's on your mind today?", False

            return "Hi again! It's nice to hear from you.", False

        if kind.startswith("hello"):
            return f"Hello{name_bit}! How are you today?", False

        if kind.startswith("hey"):
            return f"Hey{name_bit}! How are things going?", False

        return f"Hi{name_bit}! How are you feeling today?", False


    # --- Category 8 / Section 6: Negative & frustrated conversations (typo/punctuation tolerant, context-preserving) ---
    _clean_neg = re.sub(r"[^a-z0-9'\s]", " ", low)
    _clean_neg = re.sub(r"\s+", " ", _clean_neg).strip()
    _topic_lbl = _active_topic_label(state)
    _topic_ctx = f" about your {_topic_lbl}" if _topic_lbl else ""

    if re.search(r"^(no\s+)?(pls|please)?\s*stop(\s+now)?$", _clean_neg) or re.search(r"\bno\s+(pls|please)\s+stop\b", _clean_neg):
        return f"Of course. I will stop asking questions. Let me know anytime if you need help{_topic_ctx}.", False
    if re.search(r"\b(stop|no\s+more|don'?t|dont|quit|enough)\b.*\b(asking|ask|questions?)\b", _clean_neg):
        return f"Of course. I won't ask more questions. I'll share what I can{_topic_ctx} based on what you've already told me.", False
    if re.search(r"\b(useless|not\s+helpful|isnt\s+helpful|isn'?t\s+helpful|not\s+helping|isnt\s+helping|isn'?t\s+helping|waste\s+of\s+time|bad\s+answer|wrong\s+answer|don'?t\s+like\s+this|dont\s+like\s+this)\b", _clean_neg):
        return f"I'm sorry that wasn't helpful. Let me try a different approach and answer your question{_topic_ctx} more directly.", False
    if re.search(r"\b(keep\s+repeating|repeating\s+yourself|stop\s+repeating|same\s+thing\s+again|repeating\s+again)\b", _clean_neg):
        return f"I'm sorry for repeating myself. I still have your details{_topic_ctx}—tell me what you'd like me to focus on next.", False
    if re.search(r"\b(not\s+understanding|don'?t\s+understand|dont\s+understand|didn'?t\s+understand|didnt\s+understand|not\s+listening)\b", _clean_neg):
        return f"I'm sorry I missed that. I remember what you've shared{_topic_ctx}—let me know what specific part you want me to address.", False
    if re.search(r"\b(leave\s+me\s+alone|go\s+away|shut\s+up)\b", _clean_neg):
        return "Of course, I'll give you space. I'm here whenever you want to talk again.", True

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

    # --- Category 9: Thank you and appreciation tests ---
    if re.match(r"^thank\s+you\s+so\s+much$", low):
        return "Anytime! I'm glad I could help.", False
    if re.match(r"^thank\s+you\s+for\s+helping(?:\s+me)?$", low):
        return "You're always welcome.", False
    if re.match(r"^thank\s+you$", low):
        return "You're very welcome! Take care.", False
    if re.match(r"^thanks\s+dear$", low):
        return "You're welcome! Take care of yourself.", False
    if re.match(r"^thanks\s+a\s+lot$", low):
        return "Happy to help!", False
    if re.match(r"^thanks\s+mom$", low):
        return "You're welcome, dear. Take care.", False
    if re.match(r"^(?:thanks|thank\s+u|thx|ty)(?:\s+asha)?$", low):
        return "You're welcome!", False
    if re.match(r"^that'?s\s+helpful$", low):
        return "I'm glad that helped!", False
    if re.match(r"^very\s+helpful$", low):
        return "That's lovely to hear!", False
    if re.match(r"^you\s+helped\s+me\s+a\s+lot$", low):
        return "I'm happy I could help.", False
    if re.match(r"^i\s+appreciate\s+(?:your\s+)?help$", low):
        return "That means a lot. Take care!", False
    if re.match(r"^you'?re\s+the\s+best$", low):
        return "That's so kind of you!", False
    if re.match(r"^love\s+your\s+help$", low):
        return "I'm glad I could be here for you.", False
    if re.match(r"^god\s+bless\s+you$", low):
        return "Thank you! Wishing you well too.", False

    # --- Category 10: You're welcome responses ---
    if re.match(r"^welcome$", low):
        return "Thank you!", False
    if re.match(r"^(?:you'?re|you\s+are)\s+welcome$", low):
        return "That's kind of you.", False
    if re.match(r"^no\s+problem$", low):
        return "Glad to help!", False
    if re.match(r"^(?:it'?s|it\s+is)\s+okay$", low):
        return "Alright, take care.", False
    if re.match(r"^don'?t\s+mention\s+it$", low):
        return "You're very kind!", False
    if re.match(r"^anytime$", low):
        return "Thank you!", False
    if re.match(r"^my\s+pleasure$", low):
        return "I'm glad we talked.", False

    # --- Category 11: Apologies and forgiveness ---
    if re.match(r"^sorry\s+for\s+disturbing(?:\s+you)?$", low):
        return "You're not disturbing me. I'm here to help.", False
    if re.match(r"^sorry,?\s+i\s+made\s+a\s+mistake$", low):
        return "That's okay. It happens!", False
    if re.match(r"^sorry$", low):
        return "It's okay. What's on your mind?", False
    if re.match(r"^(?:i'?m|i\s+am|iam)\s+sorry$", low):
        return "No worries.", False
    if re.match(r"^(?:please\s+)?forgive\s+me$", low):
        return "It's alright. Let's move forward.", False
    if re.match(r"^my\s+mistake$", low):
        return "No problem.", False
    if re.match(r"^i\s+didn'?t\s+mean\s+that$", low):
        return "That's okay. I understand.", False
    if re.match(r"^are\s+you\s+angry(?:\s+with\s+me)?$", low):
        return "Not at all. I'm here to help.", False

    # --- Category 12: Compliments and affection ---
    if re.match(r"^(?:you'?re|you\s+are)\s+so\s+kind$", low):
        return "That's sweet of you to say!", False
    if re.match(r"^(?:you'?re|you\s+are)\s+amazing$", low):
        return "Thank you! That's very kind.", False
    if re.match(r"^(?:you'?re|you\s+are)\s+intelligent$", low):
        return "Thank you! I'm glad I could help.", False
    if re.match(r"^i\s+like\s+you$", low):
        return "That's sweet! I'm happy to chat with you.", False
    if re.match(r"^(?:you'?re|you\s+are)\s+like\s+my\s+mother$", low):
        return "That's a lovely compliment. I'm glad you feel comfortable talking with me.", False
    if re.match(r"^i\s+missed\s+you$", low):
        return "Welcome back! It's nice to chat again.", False
    if re.match(r"^(?:you'?re|you\s+are)\s+my\s+best\s+friend$", low):
        return "I'm glad you feel comfortable sharing things with me.", False
    if re.match(r"^(?:you'?re|you\s+are)\s+caring$", low):
        return "Thank you! I always aim to respond with care.", False
    if re.match(r"^i\s+love\s+you$", low):
        return "That's very sweet of you!", False

    # --- Category 13: Goodbye and closing conversations ---
    if re.match(r"^(?:ok(?:ay)?\s+)?bye(?:\s+asha)?$", low):
        return "Bye! Take care.", True
    if re.match(r"^goodbye(?:\s+asha)?$", low):
        return "Goodbye! Stay well.", True
    if re.match(r"^see\s+you\s+later$", low):
        return "See you later!", True
    if re.match(r"^talk\s+to\s+you\s+tomorrow$", low):
        return "Sure! Have a good day.", True
    if re.match(r"^good\s+night(?:\s+asha)?$", low):
        return "Good night! Sleep well.", True
    if re.match(r"^take\s+care$", low):
        return "You too! Take care.", True
    if re.match(r"^see\s+you\s+soon$", low):
        return "See you soon!", True
    if re.match(r"^(?:i'?m|i\s+am|iam)\s+going\s+to\s+sleep$", low):
        return "Sleep well. Rest peacefully.", True
    if re.match(r"^that'?s\s+all\s+for\s+today$", low):
        return "Alright. Take care and have a restful day.", True

    # --- Category 14: Funny and playful interactions ---
    if re.match(r"^(?:you'?re|you\s+are)\s+funny$", low):
        return "Glad I made you smile!", False
    if re.match(r"^make\s+me\s+laugh$", low):
        return "I'll try! Why did the computer go to the doctor? It had a virus!", False
    if re.match(r"^are\s+you\s+sleeping$", low):
        return "Not sleeping! I'm here whenever you need me.", False
    if re.match(r"^wake\s+up$", low):
        return "I'm here! What's happening?", False
    if re.match(r"^(?:you'?re|you\s+are)\s+lazy$", low):
        return "Haha, I'll try to keep up!", False
    if re.match(r"^(?:i'?m|i\s+am|iam)\s+joking$", low):
        return "Haha, you got me!", False
    if re.match(r"^just\s+kidding$", low):
        return "I see!", False
    if re.match(r"^don'?t\s+be\s+serious$", low):
        return "Okay, let's keep it light!", False

    # --- Category 7/1: Combined greeting + question ("Hi, can you hear me?", "Hiiii, how are you?", "Good morning, how are you doing today?") ---
    if re.match(r"^(?:hi+|hello+|hey+)(?:,\s*|\s+)can\s+you\s+hear\s+me$", low):
        return "Yes, I'm listening and can hear you clearly. Go ahead.", False

    if re.match(r"^(?:hi+|hello+|hey+)(?:,\s*|\s+)how\s+are\s+you(?:\s+doing(?:\s+today)?)?$", low):
        return "I'm doing well, thank you! How are you feeling today?", False

    if re.match(r"^good\s+morning(?:,\s*|\s+)how\s+are\s+you(?:\s+doing(?:\s+today)?)?$", low):
        if prior_chat:
            return "Good morning! I'm doing well — how are you feeling right now?", False
        return "Good morning! I'm doing well, thank you. How are you feeling today?", False

    # Combined afternoon and evening greetings.
    combined = re.fullmatch(
        r"(good afternoon|good evening)[, ]+"
        r"how are you(?: doing)?(?: today)?",
        low,
    )

    if combined:
        greeting = combined.group(1).capitalize()
        return (
            f"{greeting}! I'm here and ready to help. "
            "How are you feeling today?",
            False,
        )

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

    if re.fullmatch(
        r"(?:what are you doing(?: now)?|what do you do|what are you up to)",
        low,
    ):
        return "I'm here chatting with you and happy to help. How's your day going?", False

    if re.fullmatch(
        r"(?:how was your day|how is your day|how's your day)",
        low,
    ):
        return "I'm here and ready to chat. How has your day been?", False

    if re.fullmatch(
        r"(?:bye|goodbye|see you later|see you soon|talk to you tomorrow)",
        low,
    ):
        return "Bye! Take care of yourself.", False

    if re.match(r"^(?:what'?s\s+up|wassup|sup)$", low):
        return "Not much! How are you feeling today?", False

    if re.match(r"^how\s+are\s+you(?:\s+doing)?(?:\s+today)?$", low):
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

    # --- Category 5: Short and confusing messages (only when NOT answering a pending triage question) ---
    if _has_active_triage_question(state):
        return None
    if re.match(r"^hm+$", low):
        return "Take your time. What's on your mind?", False

    if re.match(r"^hm+\s+ok(?:ay)?$", low):
        return "Alright, take care.", False

    if re.match(r"^ok(?:ay)?$", low):
        return "Alright. I'm here if you need me.", False

    if re.match(r"^(?:yeah|yes)$", low):
        if state is not None and getattr(state, "active_topic", None):
            return None
        return "Okay! Go ahead.", False

    if re.match(r"^yup$", low):
        return "Got it!", False

    if re.match(r"^nothing(?:\s+much|\s+else)?$", low):
        return "That's okay. I'm here whenever you want to talk.", False

    return None
