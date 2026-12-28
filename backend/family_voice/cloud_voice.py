"""
cloud_voice.py - Natural ChatGPT/Gemini-style Voice Conversation for CarePulse AI
with Whisper silence-hallucination filtering, user-name personalization, and safety checks.
"""
from __future__ import annotations

import asyncio
import base64
import os
import re

import httpx

from backend.chat.dialog_state import OFF_SCOPE_REPLY, WANTS_LAST_SUMMARY, get_state, prepare_turn
from backend.chat.human_style import chat_reply, simplify_reply
from backend.chat.voice_live import (
    VOICE_SYSTEM_PROMPT,
    _run_pipeline_sync,
    detect_emergency,
    guidance_for,
)
from backend.family_voice.safety import EMERGENCY_SCRIPT

_LANG_TO_ISO = {"simple english": "en", "english": "en", "telugu": "te", "hindi": "hi"}
_LANG_TO_EDGE_VOICE = {
    "simple english": "en-IN-NeerjaNeural",
    "english": "en-IN-NeerjaNeural",
    "telugu": "te-IN-ShrutiNeural",
    "hindi": "hi-IN-SwaraNeural",
}

# Common Whisper hallucinations on silence / background noise / speaker bleed
_WHISPER_HALLUCINATIONS = {
    "thanks for watching",
    "thanks for watching.",
    "you",
    "you.",
    "the end",
    "the end.",
    "subtitle by",
    "subtitles by",
    "amara.org",
    "mbc",
}


def is_whisper_hallucination(text: str) -> bool:
    if re.search(r"\b\d{2,3}(?:\.\d)?\b", text or ""):
        return False
    clean = re.sub(r"\s+", " ", (text or "").strip().lower())
    if not clean:
        return True
    bare = re.sub(r"[^\w\s]", "", clean).strip()
    if clean in _WHISPER_HALLUCINATIONS or bare in _WHISPER_HALLUCINATIONS:
        return True
    # Repeated single word like "you you you" or "thank you thank you"
    words = bare.split()
    if len(words) >= 3 and len(set(words)) == 1:
        return True
    return False


_GROQ_HTTP_CLIENT: httpx.AsyncClient | None = None


def _get_groq_http_client() -> httpx.AsyncClient:
    global _GROQ_HTTP_CLIENT
    if _GROQ_HTTP_CLIENT is None or _GROQ_HTTP_CLIENT.is_closed:
        _GROQ_HTTP_CLIENT = httpx.AsyncClient(
            timeout=12.0,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
    return _GROQ_HTTP_CLIENT


_STT_COOLDOWN: dict[str, float] = {}


async def transcribe_with_groq(audio_bytes: bytes, filename: str, language: str = "simple English") -> str:
    """
    Transcribes audio via Groq Whisper without keyword-stuffing prompts (which cause echo hallucinations)
    and rejects low-confidence / high no_speech_prob silence segments.
    """
    if not audio_bytes or len(audio_bytes) < 1200:
        return ""

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured on Render.")

    iso = _LANG_TO_ISO.get(language.lower().strip(), "en")
    fname = filename or "speech.webm"
    low_fn = fname.lower()
    mime = (
        "audio/wav" if low_fn.endswith(".wav")
        else "audio/mp4" if low_fn.endswith((".m4a", ".mp4"))
        else "audio/ogg" if low_fn.endswith(".ogg")
        else "audio/mpeg" if low_fn.endswith(".mp3")
        else "audio/webm"
    )
    import asyncio
    import time
    import logging

    client = _get_groq_http_client()
    logger = logging.getLogger(__name__)
    resp = None

    for attempt in range(2):
        for model in ("whisper-large-v3-turbo", "whisper-large-v3"):
            if _STT_COOLDOWN.get(model, 0) > time.monotonic():
                continue

            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                data={
                    "model": model,
                    "language": iso,
                    "response_format": "verbose_json",
                    "temperature": "0.0",
                },
                files={"file": (fname, audio_bytes, mime)},
            )

            if resp.status_code == 429:
                try:
                    retry_after = max(1.0, float(resp.headers.get("retry-after", "60")))
                except (ValueError, TypeError):
                    retry_after = 60.0

                _STT_COOLDOWN[model] = time.monotonic() + retry_after
                logger.warning(
                    "[GROQ STT] Rate limited: model=%s cooldown=%s",
                    model, retry_after
                )
                continue

            resp.raise_for_status()
            logger.info("[GROQ STT] Success: model=%s", model)
            break
        else:
            if attempt == 0:
                now = time.monotonic()
                waits = [max(0.0, _STT_COOLDOWN.get(m, 0.0) - now) for m in ("whisper-large-v3-turbo", "whisper-large-v3")]
                min_wait = min(waits) if waits else 60.0
                if 0.0 < min_wait <= 20.0:
                    logger.info("[GROQ STT] Bounded async backoff: sleeping %.2fs", min_wait + 0.25)
                    await asyncio.sleep(min_wait + 0.25)
                    continue
            raise RuntimeError("All speech recognition models are cooling down.")
        break

    payload = resp.json()

    segments = payload.get("segments") or []
    if segments:
        kept_parts: list[str] = []
        for seg in segments:
            no_speech = float(seg.get("no_speech_prob") or 0.0)
            avg_logprob = float(seg.get("avg_logprob") or 0.0)
            seg_text = (seg.get("text") or "").strip()
            if no_speech > 0.72 or avg_logprob < -1.35:
                continue
            if seg_text and not is_whisper_hallucination(seg_text):
                kept_parts.append(seg_text)
        text = " ".join(kept_parts).strip()
    else:
        text = (payload.get("text") or "").strip()

    import logging
    logging.getLogger(__name__).info(
        "[GROQ STT] segments=%s accepted_chars=%s",
        len(segments), len(text)
    )
    if is_whisper_hallucination(text):
        logging.getLogger(__name__).info(
            "[GROQ STT] Transcript rejected by hallucination filter"
        )
        return ""
    from backend.chat.intent_understanding import normalize_spoken_health_text
    return normalize_spoken_health_text(text)


CHATGPT_VOICE_STYLE = """
NATURAL CONVERSATIONAL VOICE MODE (like ChatGPT Voice / Gemini Live):
- Speak warmly and naturally in 1 or 2 short sentences, normally 15 to 35 words.
- Follow the same concise response policy as text chat.
- Allow longer answers when medically necessary or explicitly requested.
- Address the user naturally by their first name occasionally (not every single turn) so it feels personal and caring.
- Answer EVERY part of what the user just asked in one cohesive, natural response (for example, if they ask about food, water, and meat during a fever, address soft foods, fluids/water, and why heavy meat is best avoided until recovery).
- Remember all facts already shared in this conversation and NEVER ask a question the user already answered (for example, if they already said when it started or their temperature, never ask again).
- Do NOT append a mechanical or unrelated follow-up question at the end of every turn. Only ask ONE gentle, context-relevant question when essential information is missing or medical reassessment is necessary.
- Plain spoken sentences only: zero markdown, zero bullet points, zero emojis, zero medical jargon.
""".strip()


def clean_conversational_voice(text: str, facts: dict) -> str:
    """Preserve complete medical guidance in text and voice."""

    reply = simplify_reply(text or "", voice=True).strip()

    if not reply:
        return (
            "I couldn't prepare a reliable answer. "
            "Could you please repeat your question?"
        )

    return reply


def _deterministic_session_recap(
    turns: list[dict[str, str]],
    topic: str = "",
    facts: dict | None = None,
    user_name: str = "",
) -> str:
    """Guaranteed natural 3-sentence recap if the LLM returns empty or hits a limit."""
    who = f" {user_name}" if user_name else ""
    clean_topic = (topic or "health concern").replace("_", " ")
    f = facts or {}
    parts = []
    if f.get("temp") and str(f["temp"]).lower() not in {"not known", "none", "unknown"}:
        parts.append(f"around {f['temp']}")
    if f.get("since") and str(f["since"]).lower() not in {"not known", "none", "unknown"}:
        parts.append(str(f["since"]))
    if f.get("reading") and str(f["reading"]).lower() not in {"not known", "none", "unknown"}:
        parts.append(f"reading {f['reading']}")
    detail_clause = f" ({', '.join(parts)})" if parts else ""

    last_ai = next(
        (t.get("text", "").strip() for t in reversed(turns) if t.get("role") != "user" and t.get("text")),
        "",
    )
    is_generic = not last_ai or any(k in last_ai.lower() for k in ("right here with you", "can't prescribe", "emergency services", "kiran (1800"))
    if is_generic:
        advice_sentence = " We discussed resting well, drinking plenty of fluids, and keeping meals light."
    else:
        trimmed = last_ai.split("?")[0].strip().rstrip(".")
        advice_sentence = f" Earlier, we covered {trimmed[0].lower() + trimmed[1:]}." if len(trimmed) > 8 else " We discussed rest, hydration, and light home-care steps."

    return (
        f"Last time{who}, we talked about your {clean_topic}{detail_clause}."
        f"{advice_sentence} How are you feeling now?"
    )


async def summarize_session_turns(
    turns: list[dict[str, str]],
    topic: str = "",
    facts: dict | None = None,
    user_name: str = "",
    language: str = "simple English",
) -> str:
    """Generate a warm 3-4 sentence recap of a saved chat session."""
    if not turns:
        who = f" {user_name}" if user_name else ""
        return f"We don't have a saved chat from earlier yet{who}. Tell me how you're feeling today and I'll keep track from here."

    transcript_lines = []
    for t in turns[-10:]:
        role = "User" if t.get("role") == "user" else "CarePulse AI"
        txt = (t.get("text") or "").strip()
        if txt:
            transcript_lines.append(f"{role}: {txt[:240]}")

    facts_str = ", ".join(
        f"{k}: {v}" for k, v in (facts or {}).items()
        if v and str(v).lower() not in {"not known", "none", "unknown"}
    )
    lean_system = (
        "You are CarePulse AI, a warm health assistant. Summarize the previous health chat in 3 to 4 plain, "
        "caring spoken sentences (45 to 80 words). Mention the symptom/topic, key details, and the main care or food "
        "advice given, and end with one gentle check-in question. No bullet points, no markdown, no disclaimers."
        + (f" Address the user as {user_name}." if user_name else "")
        + (f" Reply in {language}." if language else "")
    )
    user_prompt = (
        f"Topic: {topic or 'general health'}\n"
        f"Recorded details: {facts_str or 'none'}\n"
        "Conversation:\n" + "\n".join(transcript_lines)
    )
    try:
        raw = await chat_reply(
            [],
            user_prompt,
            system_override=lean_system,
            voice=True,
            short=False,
        )
        cleaned = simplify_reply(raw, voice=True).strip()
        if cleaned and len(cleaned.split()) >= 8:
            return cleaned
    except Exception:
        pass
    return _deterministic_session_recap(turns, topic=topic, facts=facts, user_name=user_name)


async def generate_voice_turn_reply(
    raw_text: str,
    session_id: str,
    history: list[dict[str, str]],
    user_name: str = "",
    memory: str = "",
    language: str = "simple English",
    last_session: dict | None = None,
    user_age=None,
) -> tuple[str, str, str | None, bool]:
    """Voice adapter for the shared conversation engine."""
    from backend.chat.shared_conversation import generate_shared_reply

    return await generate_shared_reply(
        raw_text=raw_text,
        session_id=session_id,
        history=history,
        user_name=user_name,
        memory=memory,
        language=language,
        last_session=last_session,
        user_age=user_age,
    )


from collections import OrderedDict as _OrderedDict

_TTS_MP3_CACHE: "_OrderedDict[tuple[str, str], str]" = _OrderedDict()
_TTS_MP3_CACHE_MAX = 256


async def synthesize_cloud_mp3_base64(spoken_text: str, language: str = "simple English") -> str:
    """Cached wrapper around edge-tts MP3 synthesis for instant playback on repeated/deterministic turns."""
    key = ((language or "simple English").lower().strip(), (spoken_text or "").strip())
    if not key[1]:
        return ""
    cached = _TTS_MP3_CACHE.get(key)
    if cached is not None:
        _TTS_MP3_CACHE.move_to_end(key)
        return cached
    audio_b64 = await _synthesize_cloud_mp3_uncached(spoken_text, language=language)
    if audio_b64:
        _TTS_MP3_CACHE[key] = audio_b64
        if len(_TTS_MP3_CACHE) > _TTS_MP3_CACHE_MAX:
            _TTS_MP3_CACHE.popitem(last=False)
    return audio_b64


async def _synthesize_cloud_mp3_uncached(spoken_text: str, language: str = "simple English") -> str:
    """Generates MP3 audio in memory on Linux Render via edge-tts without disk persistence."""
    try:
        import edge_tts

        voice = _LANG_TO_EDGE_VOICE.get(language.lower().strip(), "en-IN-NeerjaNeural")
        low_sp = (spoken_text or "").lower()
        if any(w in low_sp for w in ("108", "112", "hospital", "emergency", "right away")):
            rate, pitch, volume = "+3%", "+3Hz", "+5%"
        elif any(w in low_sp for w in ("sorry", "rest", "comfortable", "take care", "here with you", "oh no")):
            rate, pitch, volume = "-3%", "+2Hz", "+2%"
        else:
            rate, pitch, volume = "-1%", "+2Hz", "+3%"
        prosody_text = re.sub(r"([.!?])\s+", r"\1  ", (spoken_text or "").strip())
        comm = edge_tts.Communicate(prosody_text, voice=voice, rate=rate, pitch=pitch, volume=volume)
        chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        if chunks:
            return base64.b64encode(b"".join(chunks)).decode("ascii")
    except Exception:
        pass
    return ""
