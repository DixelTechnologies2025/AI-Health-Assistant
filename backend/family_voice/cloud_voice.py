"""
cloud_voice.py - Family Voice Care cloud pipeline powered by dialog_state,
human_style, guidance_for, and Sections 13-31 (2 short spoken sentences + 1 short question).
"""
from __future__ import annotations

import base64
import os
import re

import httpx

from backend.chat.dialog_state import OFF_SCOPE_REPLY, get_state, prepare_turn
from backend.chat.human_style import chat_reply, enforce_short_reply, simplify_reply
from backend.chat.voice_live import (
    VOICE_STYLE_HINT,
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


async def transcribe_with_groq(audio_bytes: bytes, filename: str, language: str = "simple English") -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured on Render.")

    iso = _LANG_TO_ISO.get(language.lower().strip(), "en")
    prompt = (
        "Health conversation in English and Telugu. "
        "Fever, temperature, yesterday, today, diabetes, sugar, cough, cold, headache, skin allergy, eye, medicine."
    )
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data={"model": "whisper-large-v3-turbo", "language": iso, "prompt": prompt},
            files={"file": (filename or "speech.webm", audio_bytes, "audio/webm")},
        )
        resp.raise_for_status()
        return (resp.json().get("text") or "").strip()


def sanitize_spoken_reply(text: str, allow_question: bool = True) -> str:
    t = simplify_reply(text or "", voice=True)
    if not t:
        return "I'm here with you. How are you feeling right now?"
    t = re.sub(r"^don'?t worry[.,!\s]*", "", t, flags=re.I).strip()
    if t:
        t = t[0].upper() + t[1:]
    if not allow_question and "?" in t:
        t = t.replace("?", ".")
    return t


async def generate_voice_turn_reply(
    raw_text: str,
    session_id: str,
    history: list[dict[str, str]],
    user_name: str = "",
    memory: str = "",
    language: str = "simple English",
) -> tuple[str, str, str | None, bool]:
    """
    Runs the unified CarePulse voice conversation engine:
    emergency check -> dialog_state tip ladder -> ChromaDB RAG / Groq human_style -> enforce_short_reply.
    Returns (clean_transcript, reply_text, active_topic, is_emergency).
    """
    if detect_emergency(raw_text):
        return raw_text, EMERGENCY_SCRIPT, "emergency", True

    st = get_state(f"fv:{session_id}", name=user_name or None)
    norm, dialog_notes, in_scope = prepare_turn(raw_text, st)

    if not in_scope:
        reply = f"{OFF_SCOPE_REPLY} {st.next_question}".strip()
        return norm, reply, st.topic, False

    food_notes = guidance_for(st.context, memory, force_meals=True) if st.advice_now else ""
    lang_note = (
        f"Reply in {language} (Telugu in Roman script if Telugu) using very simple everyday words."
        if language.lower().strip() not in ("", "simple english", "english")
        else ""
    )
    style = "\n".join(x for x in (VOICE_STYLE_HINT, lang_note, dialog_notes, food_notes) if x)

    llm_history = [
        {"role": "assistant" if h.get("role") in ("assistant", "model") else "user", "content": h.get("text", "")}
        for h in history[-10:]
        if h.get("text")
    ]

    use_rag = st.topic is not None and st.pending is None and bool(st.next_question)
    reply = ""
    if use_rag:
        try:
            import asyncio
            rag_ctx = await asyncio.to_thread(
                _run_pipeline_sync, f"fv:{session_id}", norm, llm_history, style
            )
            if rag_ctx:
                reply = rag_ctx
        except Exception:
            reply = ""

    if not reply:
        reply = await chat_reply(
            llm_history,
            norm,
            memory=memory,
            extra_notes=f"{VOICE_SYSTEM_PROMPT}\n\n{style}",
            voice=True,
            fallback_q=st.next_question,
            short=bool(st.next_question),
        )

    if st.next_question:
        reply = enforce_short_reply(reply, st.next_question, max_words=28)
    else:
        reply = sanitize_spoken_reply(reply, allow_question=False)

    return norm, reply, st.topic, False


async def synthesize_cloud_mp3_base64(spoken_text: str, language: str = "simple English") -> str:
    """Generates MP3 audio in memory on Linux Render via edge-tts without disk persistence."""
    try:
        import edge_tts

        voice = _LANG_TO_EDGE_VOICE.get(language.lower().strip(), "en-IN-NeerjaNeural")
        comm = edge_tts.Communicate(spoken_text, voice=voice, rate="+3%")
        chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        if chunks:
            return base64.b64encode(b"".join(chunks)).decode("ascii")
    except Exception:
        pass
    return ""
