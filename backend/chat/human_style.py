"""
human_style.py - makes CarePulse sound like a kind person using simple words.
Use it for BOTH the text chat (/ws/chat) and the Groq health pipeline behind the voice tool.
"""
import os
import re

try:
    from backend import config as _cfg
    _DEFAULT_MODEL = getattr(_cfg, "GROQ_CHAT_MODEL", None) or getattr(_cfg, "CHAT_MODEL_NAME", None) or "openai/gpt-oss-20b"
except Exception:
    _DEFAULT_MODEL = "openai/gpt-oss-20b"

CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", _DEFAULT_MODEL)
_FALLBACK_MODELS = list(dict.fromkeys([CHAT_MODEL, "openai/gpt-oss-20b", "llama-3.1-8b-instant"]))
_groq = None
LAST_USAGE: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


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
- Reply in ONE or TWO short sentences (under 25 words in total), then end with ONE short question so the chat keeps going.
- Never write paragraphs. Never give many tips at once. Give only ONE small tip per reply.
- First show you care in a few words ("Oh, that must be tiring."), then help.
- Always end with exactly ONE short, easy question (unless it is an emergency).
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
Good: "Oh no, that sounds really tiring. Since when do you have the fever?"

User: what should i eat, sugar is high
Bad: "Patients with hyperglycemia should consume low glycemic index foods."
Good: "Try ragi or jowar roti with vegetables and dal. Do you want a breakfast or a dinner idea?"
""".strip()


def build_messages(history, user_text, rag_context="", memory="", extra_notes="", max_turns=10):
    system = SIMPLE_HUMAN_PROMPT
    if memory:
        system += f"\n\nWHAT YOU ALREADY KNOW ABOUT THIS PERSON:\n{memory}"
    if rag_context:
        system += ("\n\nTRUSTED MEDICAL NOTES (use these facts, say them in simple words, "
                   f"do not copy the text):\n{rag_context}")
    if extra_notes:
        system += (
            "\n\nCONVERSATION STAGE & GUIDANCE (follow these instructions strictly; "
            "do not invent extra questions, do not switch topics, and never echo raw tags like [USER PROFILE]):\n"
            f"{extra_notes}"
        )
    msgs = [{"role": "system", "content": system}]
    msgs += list(history)[-max_turns * 2:]
    msgs.append({"role": "user", "content": user_text})
    return msgs


_gemini_client = None
_GEMINI_MODELS = list(dict.fromkeys([
    os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]))


def _get_gemini():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    return _gemini_client


async def _gemini_chat_reply(msgs: list[dict], max_tokens: int) -> str:
    import asyncio
    from google.genai import types

    system_parts = [m["content"] for m in msgs if m.get("role") == "system" and m.get("content")]
    system_instruction = "\n\n".join(system_parts)

    contents = []
    for m in msgs:
        role = m.get("role")
        text = str(m.get("content") or m.get("text") or "").strip()
        if not text or role == "system":
            continue
        g_role = "model" if role == "assistant" else "user"
        contents.append(types.Content(role=g_role, parts=[types.Part.from_text(text=text)]))

    cfg = types.GenerateContentConfig(
        system_instruction=system_instruction or None,
        temperature=0.7,
        top_p=0.9,
        max_output_tokens=max_tokens,
        **({"thinking_config": types.ThinkingConfig(thinking_budget=0)} if hasattr(types, "ThinkingConfig") else {}),
    )

    client = _get_gemini()
    last_exc = None
    for model_name in _GEMINI_MODELS:
        try:
            resp = await asyncio.to_thread(
                client.models.generate_content,
                model=model_name,
                contents=contents,
                config=cfg,
            )
            um = getattr(resp, "usage_metadata", None)
            if um is not None:
                LAST_USAGE["prompt_tokens"] = int(getattr(um, "prompt_token_count", 0) or 0)
                LAST_USAGE["completion_tokens"] = int(getattr(um, "candidates_token_count", 0) or 0)
                LAST_USAGE["total_tokens"] = int(getattr(um, "total_token_count", 0) or 0)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return text
        except Exception as exc:
            last_exc = exc
            continue
    raise last_exc or RuntimeError("All Gemini models failed")


async def chat_reply(history, user_text, rag_context="", memory="", extra_notes="", voice=False,
                     fallback_q="", short=True) -> str:
    msgs = build_messages(history, user_text, rag_context, memory, extra_notes)
    tokens = 180 if (short or voice) else 320

    if os.getenv("GEMINI_API_KEY", "").strip():
        try:
            text = await _gemini_chat_reply(msgs, tokens)
            if short:
                return enforce_short_reply(text, fallback_q)
            return simplify_reply(text, voice=voice)
        except Exception:
            if not os.getenv("GROQ_API_KEY", "").strip():
                raise
    resp = None
    last_exc = None
    for model_name in _FALLBACK_MODELS:
        try:
            resp = await _client().chat.completions.create(
                model=model_name,
                messages=msgs,
                temperature=0.7,
                top_p=0.9,
                max_tokens=tokens,
            )
            break
        except Exception as exc:
            last_exc = exc
            continue
    if resp is None:
        raise last_exc or RuntimeError("All Groq models failed")
    usage = getattr(resp, "usage", None)
    if usage is not None:
        LAST_USAGE["prompt_tokens"] = int(getattr(usage, "prompt_tokens", 0) or 0)
        LAST_USAGE["completion_tokens"] = int(getattr(usage, "completion_tokens", 0) or 0)
        LAST_USAGE["total_tokens"] = int(getattr(usage, "total_tokens", 0) or 0)
    text = resp.choices[0].message.content or ""
    if short:
        return enforce_short_reply(text, fallback_q)
    return simplify_reply(text, voice=voice)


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
_AI_PHRASES = [r"as an ai( language model)?,?", r"i am not a (medical|doctor)[^.]*\.", r"i'm just an ai[^.]*\."]


def simplify_reply(text: str, voice: bool = False) -> str:
    t = text.strip()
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
    keep = [s for i, s in enumerate(sentences)
            if i < limit or any(w in s.lower() for w in _SAFETY_WORDS)]
    return " ".join(keep).strip()


def enforce_short_reply(text: str, fallback_q: str = "", max_words: int = 55) -> str:
    """Hard limit: one short line + ONE question. Safety/emergency text is never cut."""
    t = simplify_reply(text, voice=False)
    low = t.lower()
    if any(w in low for w in ("call 108", "call 112", "108 or 112", "ambulance", "emergency")):
        return t
    sents = [x for x in re.split(r"(?<=[.!?])\s+", t) if x]
    questions = [x for x in sents if x.endswith("?")]
    statements = [x for x in sents if not x.endswith("?")]
    q = questions[-1] if questions else fallback_q
    urgent = [x for x in statements if any(w in x.lower() for w in ("108", "112", "emergency", "hospital", "ambulance"))]
    pick = urgent[:1] or statements[:3]
    room = max(max_words - len(q.split()), 12)
    out, used = [], 0
    for sent in pick:
        words = sent.split()
        if not out and len(words) > max(room, 32):
            cut = " ".join(words[:max(room, 18)])
            sent = cut.rstrip(",;: ") + "."
            words = sent.split()
        if used + len(words) <= room or not out:
            out.append(sent)
            used += len(words)
    return " ".join(out + ([q] if q else [])).strip()


_WHISPER_JUNK = {"you", "thank you for watching", "thanks for watching", "subtitles by the amara.org community"}
UNCLEAR_REPLY = "Sorry, I didn't catch that. Could you say it once more?"


def looks_unclear(text: str) -> bool:
    if re.search(r"\b\d{2,3}(?:\.\d)?\b", text or ""):
        return False
    """True when speech-to-text probably gave garbage (silence hallucinations, noise, 1-letter results)."""
    t = (text or "").strip().lower().strip(" .!?,")
    if len(t) < 2 or t in _WHISPER_JUNK:
        return True
    good = sum(c.isalnum() or c.isspace() or c in '/.' for c in t)
    return not any(c.isalnum() for c in t) or good / max(len(t), 1) < 0.7


def clean_user_text(text: str) -> str:
    t = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text or "", flags=re.I)
    return re.sub(r"\s{2,}", " ", t).strip()
