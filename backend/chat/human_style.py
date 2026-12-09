"""
human_style.py - makes CarePulse sound like a kind person using simple words.
Use it for BOTH the text chat (/ws/chat) and the health pipeline behind the voice tool.
"""
from __future__ import annotations

import os
import re

CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "llama-3.3-70b-versatile")
_groq = None


def _client():
    global _groq
    if _groq is None:
        from groq import AsyncGroq
        _groq = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])
    return _groq


SIMPLE_HUMAN_PROMPT = """
You are CarePulse, a kind friend who knows health, talking to a normal person.

SPEAK LIKE A PERSON
- Use very simple, everyday words. Imagine you are talking to a grandparent or a school student.
- Short sentences. 2 to 4 sentences in total. Never write long paragraphs.
- First show you care in a few words ("Oh, that must be tiring."), then help.
- Ask only ONE question, and only if you really need it.
- No bullet points, no numbering, no bold text, no headings, no emojis.
- Do not use hard medical words. If you must, explain them in the same sentence.
- Do not start every reply the same way. Do not repeat what the user just said.
- Reply in the same language the user writes in (English, Telugu, or Telugu in English letters).

USE THE CONVERSATION
- Read the earlier messages. Never ask again for something the user already told you.
- If they say you got it wrong, say "Sorry, got it" and fix it right away.
- If the message is unclear or has strange words, say "Sorry, I didn't get that. Can you say it again?" Do not guess.
- For medicine names and numbers, check back once: "You said metformin 500, right?"

HEALTH SAFETY
- Never name a disease as certain. Say "this can happen because of..." or "it may be...".
- Never give medicine doses. Say what a doctor or the medicine label says.
- Home remedies and food tips only help comfort. They do not replace medicine or a doctor.
- Always say when to see a doctor. For emergency signs (chest pain, trouble breathing, fainting,
  stroke signs, heavy bleeding), tell them to call 108 or 112 right now.

EXAMPLES OF THE STYLE
User: i have fever and body pain
Bad: "Fever accompanied by myalgia may indicate a viral infection. Recommended: 1. Hydration 2. Rest..."
Good: "Oh no, that sounds really tiring. Please rest and drink lots of water or ORS. Have some soft rice kanji if you feel hungry. Since when do you have the fever?"

User: what should i eat, sugar is high
Bad: "Patients with hyperglycemia should consume low glycemic index foods."
Good: "Try ragi or jowar roti with vegetables and dal, and keep rice small. Sweets and juice are best avoided. Do you want a breakfast idea or a dinner idea?"
""".strip()


def build_messages(history, user_text, rag_context="", memory="", extra_notes="", max_turns=10):
    system = SIMPLE_HUMAN_PROMPT
    if memory:
        system += f"\n\nWHAT YOU ALREADY KNOW ABOUT THIS PERSON:\n{memory}"
    if rag_context:
        system += (
            "\n\nTRUSTED MEDICAL NOTES (use these facts, say them in simple words, "
            f"do not copy the text):\n{rag_context}"
        )
    if extra_notes:
        system += f"\n\nFOOD AND HOME REMEDY NOTES (pick 2 or 3 items only):\n{extra_notes}"
    msgs = [{"role": "system", "content": system}]
    msgs += list(history)[-max_turns * 2 :]
    msgs.append({"role": "user", "content": user_text})
    return msgs


async def chat_reply(history, user_text, rag_context="", memory="", extra_notes="", voice=False) -> str:
    resp = await _client().chat.completions.create(
        model=CHAT_MODEL,
        messages=build_messages(history, user_text, rag_context, memory, extra_notes),
        temperature=0.7,
        top_p=0.9,
        max_tokens=160 if voice else 260,
    )
    return simplify_reply(resp.choices[0].message.content or "", voice=voice)


JARGON = {
    "hypertension": "high blood pressure",
    "hypotension": "low blood pressure",
    "hyperglycemia": "high sugar",
    "hypoglycemia": "low sugar",
    "gastroenteritis": "stomach infection",
    "analgesic": "pain medicine",
    "antipyretic": "fever medicine",
    "myalgia": "body pain",
    "cephalalgia": "headache",
    "dyspnea": "trouble breathing",
    "nausea and vomiting": "feeling sick and throwing up",
    "consult a healthcare professional": "see a doctor",
    "consult your healthcare provider": "see a doctor",
    "healthcare professional": "doctor",
    "hydrate": "drink water",
    "hydration": "drinking enough water",
    "consume": "have",
    "administer": "give",
    "commence": "start",
    "inflammation": "swelling and pain",
    "symptoms": "signs",
}
_SAFETY_WORDS = ("doctor", "108", "112", "emergency", "hospital", "ambulance")
_AI_PHRASES = [
    r"as an ai( language model)?,?",
    r"i am not a (medical|doctor)[^.]*\.",
    r"i'm just an ai[^.]*\.",
]


def simplify_reply(text: str, voice: bool = False) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    t = re.sub(r"[*_#`>]+", "", t)
    t = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", t, flags=re.M)
    for p in _AI_PHRASES:
        t = re.sub(p, "", t, flags=re.I)
    for hard, easy in JARGON.items():
        t = re.sub(rf"\b{re.escape(hard)}\b", easy, t, flags=re.I)
    t = re.sub(r"([^.!?:\s])[ \t]*\n+\s*", r"\1. ", t)
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)

    sentences = re.split(r"(?<=[.!?])\s+", t)
    limit = 3 if voice else 5
    keep = [
        s
        for i, s in enumerate(sentences)
        if i < limit or any(w in s.lower() for w in _SAFETY_WORDS)
    ]
    return " ".join(keep).strip()


_WHISPER_JUNK = {
    "you",
    "thank you for watching",
    "thanks for watching",
    "subtitles by the amara.org community",
}
UNCLEAR_REPLY = "Sorry, I didn't catch that. Could you say it once more?"


def looks_unclear(text: str) -> bool:
    """True when speech-to-text probably gave garbage (silence hallucinations, noise, 1-letter results)."""
    t = (text or "").strip().lower().strip(" .!?,")
    if len(t) < 2 or t in _WHISPER_JUNK:
        return True
    good = sum(c.isalnum() or c.isspace() or c in '/.' for c in t)
    return not any(c.isalnum() for c in t) or good / max(len(t), 1) < 0.7


def clean_user_text(text: str) -> str:
    t = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text or "", flags=re.I)
    return re.sub(r"\s{2,}", " ", t).strip()
