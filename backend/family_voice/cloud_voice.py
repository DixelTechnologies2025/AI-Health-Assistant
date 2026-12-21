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
    import time
    import logging

    client = _get_groq_http_client()
    logger = logging.getLogger(__name__)
    resp = None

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
        raise RuntimeError("All speech recognition models are cooling down.")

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
) -> tuple[str, str, str | None, bool]:
    """
    Natural multi-turn conversational voice engine:
    emergency check -> dialog_state memory & normalization -> ChromaDB RAG + ChatGPT/Gemini-style LLM reply.
    """
    import asyncio
    from backend.chat.unified_safety import evaluate_unified_safety
    from backend.chat.safety_state import SAFETY_STATE_REGISTRY
    from backend.chat.conversation_state import get_or_create_state

    consultation = get_or_create_state(f"fv:{session_id}")

    safety_history = [
        {
            "role": "assistant" if h.get("role") in ("assistant", "model") else h.get("role", "user"),
            "content": h.get("content") or h.get("text") or "",
        }
        for h in history
        if isinstance(h, dict)
    ]

    safety = await asyncio.to_thread(
        evaluate_unified_safety,
        raw_text,
        history=safety_history,
        pending_slot=consultation.pending_slot,
        state_conditions=consultation.conditions,
        check_scope=False,
        safety_state=SAFETY_STATE_REGISTRY.get_or_create(session_id),
    )

    if not safety.allowed:
        if safety.is_emergency:
            try:
                from backend.chat.patient_memory import remember_emergency_fever
                remember_emergency_fever(
                    session_id,
                    raw_text,
                    safety.reply_text,
                    name=user_name,
                )
            except Exception:
                pass

        return (
            raw_text,
            safety.reply_text,
            "emergency" if safety.is_emergency else "advise",
            safety.is_emergency,
        )

    if detect_emergency(raw_text):
        return raw_text, EMERGENCY_SCRIPT, "emergency", True

    from backend.chat.guardrails import BLOCKED_MESSAGES, run_guardrails
    gr_res = run_guardrails(raw_text, history=history)
    if not gr_res.allowed and gr_res.category in {"self_harm", "emergency", "prescription", "medication_safety"}:
        is_emerg = gr_res.category in {"self_harm", "emergency"}
        return raw_text, BLOCKED_MESSAGES[gr_res.category], ("emergency" if is_emerg else "advise"), is_emerg

    from backend.chat.unified_flow import run_unified_turn

    from backend.chat.patient_memory import select_patient_state
    from backend.chat.patient_identity import patient_response_instruction

    identity, st = select_patient_state(
        session_id, raw_text, name=user_name
    )

    if st is None:
        return (
            raw_text,
            "To avoid mixing medical details, who are we discussing right now?",
            "general",
            False,
        )
    from backend.chat.patient_history import (
        get_patient_history,
        append_patient_turn,
    )

    patient_session_id = session_id

    def finish_patient_turn(norm_text, reply_text, topic):
        if reply_text and reply_text.strip():
            append_patient_turn(
                patient_session_id,
                identity.patient,
                raw_text,
                reply_text,
            )
        return norm_text, reply_text, topic, False

    _is_en = language.lower().strip() in ("", "simple english", "english")
    _uf = run_unified_turn(
        raw_text,
        st,
        fallback_topic=st.topic,
        enable_deterministic_stages=_is_en,
        allow_direct_shortcuts=_is_en,
        history=get_patient_history(patient_session_id, identity.patient),
    )
    norm = _uf.norm_text
    dialog_notes = _uf.dialog_notes
    in_scope = _uf.in_scope
    _intent_llm_hint = _uf.llm_hint

    if WANTS_LAST_SUMMARY.search(norm):
        patient_turns = [
            {
                "role": message["role"],
                "text": message["content"],
            }
            for message in get_patient_history(
                patient_session_id, identity.patient
            )
        ]

        if not patient_turns:
            recap = "I do not have an earlier conversation for this patient in the current session."
        else:
            recap = await summarize_session_turns(
                turns=patient_turns,
                topic=st.topic or "",
                facts=dict(st.facts),
                user_name="",
                language=language,
            )

        return norm, recap, st.topic, False

    if not in_scope:
        name_bit = f" {st.name}" if st.name else ""
        reply = f"I'm here to help with your health, symptoms, food, or home remedies{name_bit}. How are you feeling right now?"
        return finish_patient_turn(norm, reply, st.topic)

    if _uf.direct_reply:
        return finish_patient_turn(norm, _uf.direct_reply, st.topic)

    food_notes = "" if (_intent_llm_hint or getattr(st, "stage", None) == "triage") else guidance_for(f"{st.context} {norm}", "", force_meals=False)
    lang_note = (
        f"Reply in {language} (Telugu in Roman letters if Telugu) using warm, simple everyday words."
        if language.lower().strip() not in ("", "simple english", "english")
        else ""
    )
    name_note = (f"User's first name is {st.name}. Address {st.name} warmly by name right in your response, with genuine human empathy and caring tone (never robotic, never repeating earlier questions)." if st.name else "Speak with genuine human warmth, empathy, and natural conversational cadence.")

    # Replace rigid 2-sentence template instructions with natural conversational instructions
    relaxed_notes = re.sub(r"STYLE:.*?medical jargon\.", "", dialog_notes, flags=re.S).strip()
    if st.next_question and st.pending:
        relaxed_notes += f"\nMissing detail to ask naturally at the end: {st.next_question}"
    else:
        relaxed_notes += "\nAll key details are known—respond naturally and thoroughly without forcing an unnecessary question."

    extra_prompt = "\n\n".join(
        x for x in (VOICE_SYSTEM_PROMPT, CHATGPT_VOICE_STYLE, name_note, lang_note, _intent_llm_hint, "" if _intent_llm_hint else relaxed_notes, food_notes) if x
    )

    from backend.chat.patient_history import get_patient_history

    llm_history = [
        dict(message)
        for message in get_patient_history(
            session_id, identity.patient
        )
    ]

    from backend.chat.shared_rag import retrieve_health_context_async

    rag_ctx = await retrieve_health_context_async(
        norm,
        _uf.topic or st.topic,
    )

    if getattr(st, "stage", None) == "triage" and getattr(st, "next_question", ""):
        extra_prompt = (
            (extra_prompt or "")
            + "\nSTRICT INTAKE RULE: You are still gathering symptoms (triage). "
            "Do NOT give any care advice, remedies, medicines, or food suggestions (no rest, ORS, kanji, tea, etc.) yet. "
            f"Only acknowledge briefly in 2 to 5 warm words and ask: {st.next_question}"
        )

    try:
        reply = await asyncio.wait_for(
            chat_reply(
                llm_history,
                norm,
                rag_context=rag_ctx,
                memory="",
                extra_notes=extra_prompt + chr(10) + patient_response_instruction(identity.patient),
                voice=True,
                fallback_q="",
                short=False,
            ),
            timeout=12,
        )
    except Exception:
        reply = (
            "I'm having trouble preparing a reliable response right now. "
            "Please try again. If your symptoms are severe or worsening, "
            "seek medical attention."
        )
        return finish_patient_turn(norm, reply, st.topic)
    if (not (reply or "").strip() or "How are you feeling now?" in (reply or "")) and getattr(st, "next_question", ""):
        reply = st.next_question

    reply = clean_conversational_voice(reply, st.facts)
    return finish_patient_turn(norm, reply, st.topic)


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
