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
        else "audio/webm"
    )
    client = _get_groq_http_client()
    resp = await client.post(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {api_key}"},
        data={
            "model": "whisper-large-v3-turbo",
            "language": iso,
            "response_format": "verbose_json",
            "temperature": "0.0",
        },
        files={"file": (fname, audio_bytes, mime)},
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
            if no_speech > 0.72 or avg_logprob < -1.35:
                continue
            if seg_text and not is_whisper_hallucination(seg_text):
                kept_parts.append(seg_text)
        text = " ".join(kept_parts).strip()
    else:
        text = (payload.get("text") or "").strip()

    if is_whisper_hallucination(text):
        return ""
    from backend.chat.intent_understanding import normalize_spoken_health_text
    return normalize_spoken_health_text(text)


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
    if detect_emergency(raw_text):
        return raw_text, EMERGENCY_SCRIPT, "emergency", True

    from backend.chat.guardrails import BLOCKED_MESSAGES, run_guardrails
    gr_res = run_guardrails(raw_text, history=history)
    if not gr_res.allowed and gr_res.category in {"self_harm", "emergency", "prescription", "medication_safety"}:
        is_emerg = gr_res.category in {"self_harm", "emergency"}
        return raw_text, BLOCKED_MESSAGES[gr_res.category], ("emergency" if is_emerg else "advise"), is_emerg

    from backend.chat.intent_understanding import detect_explicit_topic, normalize_spoken_health_text, resolve_direct_question

    st = get_state(f"fv:{session_id}", name=user_name or None)
    raw_text = normalize_spoken_health_text(raw_text)
    _intent_kind, _direct_ans, _resolved_topic, _intent_llm_hint = resolve_direct_question(raw_text, current_topic=st.topic)
    if _intent_kind == "smalltalk" and _direct_ans:
        return raw_text.strip(), _direct_ans, st.topic, False
    if _intent_kind == "action_query" and _direct_ans:
        st.topic = _resolved_topic or st.topic
        st.stage = "confirm_food"
        st.pending = None
        return raw_text.strip(), _direct_ans, st.topic, False
    if _intent_kind in ("food_query", "remedy_query") and _direct_ans:
        st.topic = _resolved_topic or st.topic
        st.stage = "done"
        st.pending = None
        return raw_text.strip(), _direct_ans, st.topic, False
    if _intent_kind == "problem_query" and _direct_ans:
        st.topic = _resolved_topic or st.topic
        st.stage = "confirm_solution"
        st.pending = None
        return raw_text.strip(), _direct_ans, st.topic, False
    if _intent_kind in ("food_query", "remedy_query", "action_query", "problem_query", "open_question"):
        # Unlisted disease or open question -> let LLM answer the exact question without stage hijack
        st.stage = "done"
        st.pending = None
    elif getattr(st, "stage", None) == "done":
        # Fresh symptom after completing a prior flow -> start clean triage
        _new_t = detect_explicit_topic(raw_text)
        if _new_t:
            st.stage = "triage"
            st.topic = None
            st.facts = {}
            st.extras = []
            st.pending = None
            st.advised = False

    _prev_stage = getattr(st, "stage", None)
    norm, dialog_notes, in_scope = prepare_turn(raw_text, st)

    if WANTS_LAST_SUMMARY.search(norm):
        recap = await summarize_session_turns(
            turns=(last_session or {}).get("turns") or [],
            topic=(last_session or {}).get("topic") or "",
            facts=(last_session or {}).get("facts") or {},
            user_name=st.name or user_name,
            language=language,
        )
        return norm, recap, (last_session or {}).get("topic") or st.topic, False

    if not in_scope:
        name_bit = f" {st.name}" if st.name else ""
        reply = f"I'm here to help with your health, symptoms, food, or home remedies{name_bit}. How are you feeling right now?"
        return norm, reply, st.topic, False

    _is_en = language.lower().strip() in ("", "simple english", "english")
    if _is_en and st.topic and not _intent_llm_hint:
        from backend.chat.dialog_state import (
            NO_RE as _DS_NO_RE,
            PROBLEM_SUMMARY as _DS_PROB,
            SINGLE_REMEDY as _DS_REM,
            SOLUTION_TEXT as _DS_SOL,
            TIME_FOOD_BY_TOPIC as _DS_FOOD,
            _time_slot_ist as _ds_slot,
        )
        _tkey = st.topic or "general"
        _is_no = bool(_DS_NO_RE.match((norm or "").strip()))
        # Stage 1: Triage intake — never inject premature food/care advice
        if st.stage == "triage" and st.pending and st.next_question:
            _ack = "I'm sorry you're dealing with that." if not st.facts else "Got it."
            return norm, f"{_ack} {st.next_question}", st.topic, False
        # Triage just finished -> state likely problem and ask permission for solution
        if _prev_stage == "triage" and st.stage == "confirm_solution":
            _prob = _DS_PROB.get(_tkey, _DS_PROB["general"])
            return norm, f"{_prob} Would you like me to share the solution?", st.topic, False
        # Stage 2: Permission gate for solution
        if _prev_stage == "confirm_solution":
            if _is_no:
                return norm, "No problem. Would you like a time-based food suggestion instead?", st.topic, False
            _sol = _DS_SOL.get(_tkey, _DS_SOL["general"])
            return norm, f"{_sol} Would you like a time-based food suggestion?", st.topic, False
        # Stage 3: Permission gate for time-based food suggestion
        if _prev_stage == "confirm_food":
            if _is_no:
                return norm, "Okay, no food suggestions. Would you like one simple home remedy?", st.topic, False
            _meal = _DS_FOOD.get(_tkey, _DS_FOOD["general"])[_ds_slot()]
            return norm, f"{_meal} Would you like one simple home remedy as well?", st.topic, False
        # Stage 4: Permission gate for 1 home remedy
        if _prev_stage == "confirm_remedy":
            if _is_no:
                return norm, "No problem! Take care and rest well. Let me know anytime if you need help with any health concern.", st.topic, False
            _rem = _DS_REM.get(_tkey, _DS_REM["general"])
            return norm, f"{_rem} Is there anything else troubling you?", st.topic, False

    food_notes = "" if (_intent_llm_hint or getattr(st, "stage", None) == "triage") else guidance_for(f"{st.context} {norm}", memory, force_meals=True)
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

    llm_history = [
        {"role": "assistant" if h.get("role") in ("assistant", "model") else "user", "content": h.get("text", "")}
        for h in history[-12:]
        if h.get("text")
    ]

    rag_ctx = ""

    if getattr(st, "stage", None) == "triage" and getattr(st, "next_question", ""):
        extra_prompt = (
            (extra_prompt or "")
            + "\nSTRICT INTAKE RULE: You are still gathering symptoms (triage). "
            "Do NOT give any care advice, remedies, medicines, or food suggestions (no rest, ORS, kanji, tea, etc.) yet. "
            f"Only acknowledge briefly in 2 to 5 warm words and ask: {st.next_question}"
        )

    reply = await chat_reply(
        llm_history,
        norm,
        rag_context=(rag_ctx or '')[:1000],
        memory=memory,
        extra_notes=extra_prompt,
        voice=True,
        fallback_q="",
        short=False,
    )
    if (not (reply or "").strip() or "How are you feeling now?" in (reply or "")) and getattr(st, "next_question", ""):
        reply = st.next_question

    reply = clean_conversational_voice(reply, st.facts)
    return norm, reply, st.topic, False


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
