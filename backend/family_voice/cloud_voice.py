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

from backend.chat.dialog_state import OFF_SCOPE_REPLY, get_state, prepare_turn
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
    "thank you",
    "thank you.",
    "thanks",
    "thanks.",
    "thank you very much",
    "thank you very much.",
    "thanks for watching",
    "thanks for watching.",
    "bye",
    "bye.",
    "goodbye",
    "goodbye.",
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
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data={
                "model": "whisper-large-v3-turbo",
                "language": iso,
                "response_format": "verbose_json",
                "temperature": "0.0",
            },
            files={"file": (filename or "speech.webm", audio_bytes, "audio/webm")},
        )
        resp.raise_for_status()
        payload = resp.json()

    segments = payload.get("segments") or []
    if segments:
        kept_parts: list[str] = []
        for seg in segments:
            no_speech = float(seg.get("no_speech_prob") or 0.0)
            avg_logprob = float(seg.get("avg_logprob") or 0.0)
            seg_text = (seg.get("text") or "").strip()
            if no_speech > 0.62 or avg_logprob < -1.15:
                continue
            if seg_text and not is_whisper_hallucination(seg_text):
                kept_parts.append(seg_text)
        text = " ".join(kept_parts).strip()
    else:
        text = (payload.get("text") or "").strip()

    if is_whisper_hallucination(text):
        return ""
    return text


CHATGPT_VOICE_STYLE = """
NATURAL CONVERSATIONAL VOICE MODE (like ChatGPT Voice / Gemini Live):
- Speak warmly, naturally, and fluidly in 3 to 5 connected spoken sentences (45 to 85 words).
- Address the user naturally by their first name occasionally (not every single turn) so it feels personal and caring.
- Answer EVERY part of what the user just asked in one cohesive, natural response (for example, if they ask about food, water, and meat during a fever, address soft foods, fluids/water, and why heavy meat is best avoided until recovery).
- Remember all facts already shared in this conversation and NEVER ask a question the user already answered (for example, if they already said when it started or their temperature, never ask again).
- Do NOT append a mechanical or unrelated follow-up question at the end of every turn. Only ask ONE gentle, context-relevant question if you truly need a missing detail or want to check how they're feeling.
- Plain spoken sentences only: zero markdown, zero bullet points, zero emojis, zero medical jargon.
""".strip()


def clean_conversational_voice(text: str, facts: dict) -> str:
    t = simplify_reply(text or "", voice=True)
    if not t:
        return "I'm right here with you. How are you feeling now?"
    t = re.sub(r"^don'?t worry[.,!\s]*", "", t, flags=re.I).strip()
    if t:
        t = t[0].upper() + t[1:]

    # Strip any sentence that re-asks a fact we already know (e.g. "when did the fever start?")
    sentences = re.split(r"(?<=[.!?])\s+", t)
    filtered: list[str] = []
    for s in sentences:
        low = s.lower()
        if "since" in facts and any(p in low for p in ("when did", "since when", "how long have you had")):
            continue
        if "temp" in facts and any(p in low for p in ("your temperature", "what is the temp", "checked your temp")):
            continue
        filtered.append(s)

    out = " ".join(filtered).strip() or t
    # Keep at most 1 question mark
    if out.count("?") > 1:
        parts = [p.strip().rstrip(".") for p in out.split("?") if p.strip()]
        out = ". ".join(parts[:-1] + [parts[-1] + "?"])
    return out


async def generate_voice_turn_reply(
    raw_text: str,
    session_id: str,
    history: list[dict[str, str]],
    user_name: str = "",
    memory: str = "",
    language: str = "simple English",
) -> tuple[str, str, str | None, bool]:
    """
    Natural multi-turn conversational voice engine:
    emergency check -> dialog_state memory & normalization -> ChromaDB RAG + ChatGPT/Gemini-style LLM reply.
    """
    if detect_emergency(raw_text):
        return raw_text, EMERGENCY_SCRIPT, "emergency", True

    st = get_state(f"fv:{session_id}", name=user_name or None)
    norm, dialog_notes, in_scope = prepare_turn(raw_text, st)

    if not in_scope:
        name_bit = f" {st.name}" if st.name else ""
        reply = f"I'm here to help with your health, symptoms, food, or home remedies{name_bit}. How are you feeling right now?"
        return norm, reply, st.topic, False

    food_notes = guidance_for(f"{st.context} {norm}", memory, force_meals=True)
    lang_note = (
        f"Reply in {language} (Telugu in Roman letters if Telugu) using warm, simple everyday words."
        if language.lower().strip() not in ("", "simple english", "english")
        else ""
    )
    name_note = f"User's first name: {st.name}. Use it naturally once in a while." if st.name else ""

    # Replace rigid 2-sentence template instructions with natural conversational instructions
    relaxed_notes = re.sub(r"STYLE:.*?medical jargon\.", "", dialog_notes, flags=re.S).strip()
    if st.next_question and st.pending:
        relaxed_notes += f"\nMissing detail to ask naturally at the end: {st.next_question}"
    else:
        relaxed_notes += "\nAll key details are known—respond naturally and thoroughly without forcing an unnecessary question."

    extra_prompt = "\n\n".join(
        x for x in (VOICE_SYSTEM_PROMPT, CHATGPT_VOICE_STYLE, name_note, lang_note, relaxed_notes, food_notes) if x
    )

    llm_history = [
        {"role": "assistant" if h.get("role") in ("assistant", "model") else "user", "content": h.get("text", "")}
        for h in history[-12:]
        if h.get("text")
    ]

    rag_ctx = ""
    if st.topic and st.topic != "general":
        try:
            rag_ctx = await asyncio.to_thread(
                _run_pipeline_sync, f"fv:{session_id}", norm, llm_history, CHATGPT_VOICE_STYLE
            )
        except Exception:
            rag_ctx = ""

    reply = await chat_reply(
        llm_history,
        norm,
        rag_context=rag_ctx,
        memory=memory,
        extra_notes=extra_prompt,
        voice=True,
        fallback_q="",
        short=False,
    )

    reply = clean_conversational_voice(reply, st.facts)
    return norm, reply, st.topic, False


async def synthesize_cloud_mp3_base64(spoken_text: str, language: str = "simple English") -> str:
    """Generates MP3 audio in memory on Linux Render via edge-tts without disk persistence."""
    try:
        import edge_tts

        voice = _LANG_TO_EDGE_VOICE.get(language.lower().strip(), "en-IN-NeerjaNeural")
        comm = edge_tts.Communicate(spoken_text, voice=voice, rate="+2%")
        chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        if chunks:
            return base64.b64encode(b"".join(chunks)).decode("ascii")
    except Exception:
        pass
    return ""
