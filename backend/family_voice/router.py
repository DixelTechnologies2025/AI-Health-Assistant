from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from backend.chat.account_memory import (
    _connect as _mem_connect,
    get_recent_chat_session,
    get_user_history,
    get_user_token_totals,
    list_user_chat_sessions,
    record_user_tokens,
    save_chat_session_turn,
    save_health_record,
)
from backend.chat.human_style import LAST_USAGE
from backend.chat.dialog_state import _STATES, get_state
from backend.family_voice.cloud_voice import (
    generate_voice_turn_reply,
    is_whisper_hallucination,
    summarize_session_turns,
    synthesize_cloud_mp3_base64,
    transcribe_with_groq,
)

router = APIRouter(prefix="/api/family-voice", tags=["Family Voice Care"])

_HISTORIES: dict[str, list[dict[str, str]]] = {}
_CONSENT: dict[str, bool] = {}


class TextTurnRequest(BaseModel):
    text: str
    user_id: str = "default_user"
    session_id: str = "default_session"
    user_name: str = ""
    language: str = "simple English"
    include_audio: bool = True


class ConsentRequest(BaseModel):
    user_id: str
    memory_consent: bool


class ForgetRequest(BaseModel):
    user_id: str
    session_id: str | None = None


def _resolve_user_name(user_id: str, provided_name: str = "", auth_header: str = "") -> tuple[str, str]:
    clean = (provided_name or "").strip()
    if clean and clean.lower() not in ("user", "default_user", "guest", "web_guest"):
        first = clean.split("@")[0].replace(".", " ").replace("_", " ").strip().split()[0].title()
        return user_id, first
    token = ""
    if auth_header and auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    try:
        with _mem_connect() as conn:
            if token:
                srow = conn.execute(
                    "SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token = ?",
                    (token,),
                ).fetchone()
                if srow:
                    uid = str(srow["id"])
                    raw = str(srow["username"] or "").split("@")[0].replace(".", " ").replace("_", " ").strip()
                    return uid, (raw.split()[0].title() if raw else "")
            if user_id and not user_id.startswith(("default", "guest", "web_guest")):
                row = conn.execute("SELECT username FROM users WHERE id = ? OR username = ?", (user_id, user_id)).fetchone()
                if row and row["username"]:
                    raw = str(row["username"]).split("@")[0].replace(".", " ").replace("_", " ").strip()
                    return user_id, (raw.split()[0].title() if raw else "")
    except Exception:
        pass
    return user_id, ""


def _load_memory_summary(user_id: str) -> str:
    if not user_id or user_id.startswith("default") or user_id.startswith("guest"):
        return ""
    try:
        lines = []
        try:
            with _mem_connect() as conn:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()}
                sel = [c for c in ("username", "name", "full_name", "age") if c in cols]
                if sel:
                    urow = conn.execute(f"SELECT {', '.join(sel)} FROM users WHERE id = ?", (user_id,)).fetchone()
                    if urow:
                        raw_n = (
                            (urow["name"] if "name" in cols and urow["name"] else "")
                            or (urow["full_name"] if "full_name" in cols and urow["full_name"] else "")
                            or (urow["username"] if "username" in cols and urow["username"] else "")
                        )
                        if raw_n:
                            first = str(raw_n).split("@")[0].replace(".", " ").replace("_", " ").strip().split()[0].title()
                            lines.append(f"- Name: {first}")
                        if "age" in cols and urow["age"]:
                            lines.append(f"- Age: {urow['age']}")
        except Exception:
            pass
        records = get_user_history(user_id, limit=5)
        for r in records:
            conds = ", ".join(r.get("conditions") or [])
            notes = "; ".join(r.get("notes") or [])
            if conds or notes:
                lines.append(f"- {r.get('member_label', 'self')}: {conds} ({notes})".strip())
        return "\n".join(lines)
    except Exception:
        return ""


async def _process_turn(
    raw_text: str,
    user_id: str,
    session_id: str,
    user_name: str,
    language: str,
    include_audio: bool,
    auth_header: str = "",
) -> dict:
    clean_in = (raw_text or "").strip()
    if not clean_in or is_whisper_hallucination(clean_in):
        return {
            "session_id": session_id,
            "transcript": "",
            "reply_text": "",
            "spoken_text": "",
            "audio_base64": "",
            "audio_mime": "",
            "next_action": "listen",
            "topic": None,
            "is_emergency": False,
            "ignored_silence": True,
        }

    user_id, resolved_name = await asyncio.to_thread(_resolve_user_name, user_id, user_name, auth_header)
    hist = _HISTORIES.setdefault(session_id, [])
    memory = await asyncio.to_thread(_load_memory_summary, user_id)

    LAST_USAGE["prompt_tokens"] = 0
    LAST_USAGE["completion_tokens"] = 0
    LAST_USAGE["total_tokens"] = 0
    last_sess = await asyncio.to_thread(get_recent_chat_session, user_id, session_id)

    # Ensure name & age are extracted from memory if not already resolved
    import re as _re
    if not resolved_name and memory:
        m_name = _re.search(r"(?:name\s*[:=]\s*|first name\s*[:=]\s*)([A-Za-z][A-Za-z\s]{1,30})", memory, _re.I)
        if m_name:
            resolved_name = m_name.group(1).strip().split()[0].title()
    age_from_mem = None
    if memory:
        m_age = _re.search(r"\bage\s*[:=]\s*(\d{1,3})\b", memory, _re.I)
        if m_age:
            age_from_mem = m_age.group(1)

    # Direct recall for name, age, and current session symptoms (prevents dialog_state from treating them as symptoms)
    low_in = clean_in.lower().strip(" ?!.,")
    st_now = get_state(f"fv:{session_id}", name=resolved_name or None)
    if resolved_name and not st_now.name:
        st_now.name = resolved_name.split()[0].title()
    if age_from_mem and not st_now.facts.get("age"):
        st_now.facts["age"] = age_from_mem

    last_bot = ""
    if hist and isinstance(hist[-1], dict) and hist[-1].get("role") == "assistant":
        last_bot = str(hist[-1].get("text") or hist[-1].get("content") or "").lower()

    # Normalize common Whisper spoken-temperature transcripts (e.g., "one not one decrease" -> "101°F")
    _spoken_temp_map = {
        "ninety eight": "98", "ninety nine": "99",
        "hundred": "100", "one hundred": "100",
        "one not one": "101", "one at one": "101", "one oh one": "101", "one zero one": "101", "hundred and one": "101", "one hundred one": "101",
        "one not two": "102", "one oh two": "102", "one zero two": "102", "hundred and two": "102", "one hundred two": "102",
        "one not three": "103", "one oh three": "103", "one zero three": "103", "hundred and three": "103", "one hundred three": "103",
        "one not four": "104", "one oh four": "104", "one zero four": "104", "hundred and four": "104", "one hundred four": "104",
        "one not five": "105", "one oh five": "105", "one zero five": "105",
    }
    for _phrase, _deg in _spoken_temp_map.items():
        if _phrase in low_in:
            st_now.facts["temperature"] = f"{_deg}°F"
            break
    else:
        _m_temp = _re.search(r"\b(9[7-9](?:\.\d)?|10[0-6](?:\.\d)?)\b", clean_in)
        if _m_temp and any(w in low_in for w in ("fever", "temp", "degree", "decrease", "fahrenheit", "f")):
            st_now.facts["temperature"] = f"{_m_temp.group(1)}°F"

    direct_reply = None
    m_set_name = _re.search(r"\b(?:my name is|call me|i am|i'm)\s+([A-Za-z]{2,25})\b", clean_in, _re.I)
    m_set_age = _re.search(r"\b(?:my age is|i am|i'm)\s+(\d{1,3})(?:\s*(?:years?|yrs?)\s*old)?\b", clean_in, _re.I)

    if "what should i call you" in last_bot:
        cand = m_set_name.group(1) if m_set_name else clean_in.strip(" ?!.,")
        words = [w for w in _re.findall(r"[A-Za-z]+", cand) if w.lower() not in ("my", "name", "is", "call", "me", "i", "am")]
        if words:
            st_now.name = words[0].title()
            direct_reply = f"Nice to meet you, {st_now.name}! I will remember your name. How are you feeling today?"
    elif "how old are you" in last_bot:
        m_num = _re.search(r"\b(\d{1,3})\b", clean_in)
        if m_num:
            st_now.facts["age"] = m_num.group(1)
            who_str = f", {st_now.name}" if st_now.name else ""
            direct_reply = f"Got it, I will remember that you are {m_num.group(1)} years old{who_str}. How can I help you today?"
    elif (
        m_set_name
        and m_set_name.group(1).lower() not in (
            "not", "no", "never", "fine", "good", "well", "sick", "ill", "okay", "ok",
            "fever", "headache", "cold", "cough", "pain", "tired", "checking", "checked",
            "feeling", "having", "doing", "going", "getting", "taking", "eating", "drinking",
            "sleeping", "suffering", "unable", "sorry", "here", "there", "hungry", "thirsty",
            "worried", "better", "worse", "pregnant", "diabetic", "asking", "telling", "still",
            "just", "very", "really", "actually", "currently", "already", "also", "too",
        )
        and not any(w in low_in for w in (
            "fine", "good", "well", "sick", "ill", "okay", "ok", "fever", "headache",
            "cold", "cough", "pain", "tired", "check", "temperature", "temp", "thermometer",
            "symptom", "remedy", "food", "eat", "mother", "father", "mom", "dad", "doctor",
        ))
        and (("my name" in low_in or "call me" in low_in) or (len(low_in.split()) <= 3 and not getattr(st_now, "pending", None)))
    ):
        st_now.name = m_set_name.group(1).title()
        direct_reply = f"Got it, {st_now.name}! I will remember your name. How can I help you today?"
    elif m_set_age:
        st_now.facts["age"] = m_set_age.group(1)
        who_str = f", {st_now.name}" if st_now.name else ""
        direct_reply = f"Got it, I will remember that you are {m_set_age.group(1)} years old{who_str}. How can I help you today?"
    elif any(k in low_in for k in ("my name", "who am i", "know my name")):
        if st_now.name:
            direct_reply = f"Yes, your name is {st_now.name}. How can I help you right now?"
        else:
            direct_reply = "I do not have your name saved yet. What should I call you?"
    elif any(k in low_in for k in ("my age", "how old am i")) or low_in == "age":
        age_val = st_now.facts.get("age") or age_from_mem
        if age_val:
            who_str = f", {st_now.name}" if st_now.name else ""
            direct_reply = f"You are {age_val} years old{who_str}. Is there anything else I can help you with?"
        else:
            direct_reply = "I do not have your age saved yet. How old are you?"
    elif any(k in low_in for k in (
        "what to eat", "what can i eat", "what should i eat", "what i am eat",
        "what i am eating", "what i am meet", "what can i have to eat",
        "what food", "which food", "food for", "diet for",
    )):
        from backend.chat.human_style import chat_reply as _hs_chat_reply
        who_note = f"User name: {st_now.name}. " if st_now.name else ""
        food_notes = (
            f"{who_note}The user is asking what to eat for their current symptom or condition. "
            "Focus strictly on the exact symptom or disease mentioned in their latest message "
            "(for example: headache, fever, cough, cold, gastric problem, stomach pain, skin allergy, etc.). "
            "Do NOT repeat previous fever advice if they are now asking about a different symptom. "
            "Give 2-3 practical, light Indian food and hydration suggestions and 1 thing to avoid, in 2-3 short spoken sentences."
        )
        try:
            direct_reply = await _hs_chat_reply(
                [],
                clean_in,
                rag_context="",
                memory="",
                extra_notes=food_notes,
                voice=True,
                short=False,
            )
        except Exception:
            direct_reply = (
                "Choose light, fresh, easy-to-digest foods like khichdi, warm soup, soft idli, or fruits, "
                "and drink plenty of water. Avoid heavy, oily, or very spicy foods until you feel better."
            )
    elif _re.search(
        r"\b(joke|jokes|funny|riddle|poem|poetry|story|song|sing|lyric|movie|film|"
        r"cricket|football|ipl|score|match|politics|election|president|prime minister|"
        r"weather|forecast|stock market|crypto|bitcoin|python code|java code|javascript|"
        r"write code|program|homework|math problem|solve equation|capital of|who won|"
        r"tell me a fact|trivia|game|chess|pubg|bgmi)\b",
        low_in,
    ) and not any(
        w in low_in for w in (
            "fever", "pain", "ache", "cough", "cold", "headache", "stomach", "gastric",
            "skin", "rash", "allergy", "doctor", "medicine", "symptom", "health", "sick",
            "diet", "eat", "food", "remedy", "temperature", "temp",
        )
    ):
        direct_reply = (
            "I am CarePulse, your health assistant, so I can only help with health, symptoms, "
            "diet, and home care questions. How are you feeling today?"
        )
    elif any(k in low_in for k in ("my temperature", "my fever temperature", "what is my temp", "know my temp", "remember my temp")):
        temp_val = st_now.facts.get("temperature") or st_now.facts.get("temp")
        who_str = f", {st_now.name}" if st_now.name else ""
        if temp_val:
            direct_reply = f"Yes{who_str}, you mentioned your fever temperature is {temp_val}. How are you feeling now?"
        else:
            direct_reply = f"I do not have your fever temperature saved yet{who_str}. What is your temperature right now?"
    elif any(k in low_in for k in ("my symptoms", "what symptoms", "what problem do i have", "remember my symptoms")):
        if st_now.topic or st_now.facts:
            details = ", ".join(f"{k}: {v}" for k, v in st_now.facts.items() if v and k != "age")
            direct_reply = f"You mentioned {st_now.topic or 'your symptoms'}" + (f" ({details})." if details else ".") + " How are you feeling now?"
        else:
            direct_reply = "You have not shared any symptoms yet. How are you feeling today?"

    if direct_reply is not None:
        clean_text = clean_in
        reply = direct_reply
        topic = st_now.topic
        is_emergency = False
    else:
      try:

          clean_text, reply, topic, is_emergency = await generate_voice_turn_reply(
              raw_text=clean_in,
              session_id=session_id,
              history=hist,
              user_name=resolved_name,
              memory=memory,
              language=language,
              last_session=last_sess,
          )
      except Exception:
          from backend.chat.dialog_state import (
              PROBLEM_SUMMARY,
              SINGLE_REMEDY,
              SOLUTION_TEXT,
              TIME_FOOD_BY_TOPIC,
              _time_slot_ist,
          )
          st_fb = get_state(f"fv:{session_id}", name=resolved_name or None)
          clean_text = clean_in
          low = clean_in.lower().strip(" .!?")
          display_name = (resolved_name or "").strip()
          if not display_name and user_id and user_id.lower() not in ("web_guest", "default_user"):
              display_name = user_id.split()[0].title()
          who = f" {display_name}" if display_name else ""
          tkey = st_fb.topic or "general"
          q = st_fb.next_question

          if any(w in low for w in ("bye", "goodbye", "see you", "thank you", "thanks", "dhanyavadalu")):
              reply = f"You are very welcome{who}! Take good care of yourself, and feel free to come back and ask anytime."
          elif not st_fb.topic and any(w in low for w in ("doing well", "i'm well", "i am well", "i'm good", "i am good", "i'm fine", "i am fine", "feeling good", "feeling well", "all good")):
              reply = f"That is wonderful to hear{who}! I am glad you are feeling well. Let me know anytime if you need help with symptoms, food ideas, or home remedies."
          elif low in ("no", "nope", "nah", "nothing", "nothing else", "no problem", "no issues", "not really", "none", "all good") and (not st_fb.topic or st_fb.stage == "done"):
              reply = f"Got it{who}! Take care and let me know anytime if you need help."
          elif st_fb.stage == "confirm_solution" and q:
              prob = PROBLEM_SUMMARY.get(tkey, PROBLEM_SUMMARY["general"])
              reply = f"{prob} {q}"
          elif st_fb.stage == "confirm_food" and q:
              if low in ("no", "nope", "nah", "no thanks", "skip"):
                  reply = f"No problem{who}. {q}" if not q.lower().startswith("no problem") else q
              else:
                  sol = SOLUTION_TEXT.get(tkey, SOLUTION_TEXT["general"])
                  reply = f"{sol} {q}"
          elif st_fb.stage == "confirm_remedy" and q:
              if low in ("no", "nope", "nah", "no thanks", "skip"):
                  reply = f"Okay{who}. {q}"
              else:
                  meal = TIME_FOOD_BY_TOPIC.get(tkey, TIME_FOOD_BY_TOPIC["general"])[_time_slot_ist()]
                  reply = f"{meal} {q}"
          elif st_fb.stage == "done" and low in ("no", "nope", "nah", "nothing", "nothing else", "none"):
              reply = f"Okay{who}, take good care of yourself! Reach out anytime you need help."
          elif st_fb.stage == "done" and st_fb.advice_now:
              rem = SINGLE_REMEDY.get(tkey, SINGLE_REMEDY["general"])
              reply = f"{rem} {q}".strip()
          elif q:
              if q in ("How are you feeling today?", "Tell me, what problem are you having today?"):
                  reply = f"Hi{who}, I'm right here. Tell me, what problem are you having today?"
              elif q.startswith("Since when"):
                  reply = f"Oh no{who}, I am sorry you are dealing with that. {q}"
              elif "temperature" in q.lower():
                  reply = f"Got it{who}. {q}"
              elif "101" in str(st_fb.facts.get("temp", "")) and tkey == "fever" and st_fb.stage == "triage":
                  reply = f"A 101F fever can wear you out{who}. {q}"
              else:
                  reply = f"Got it{who}. {q}"
          else:
              reply = f"Thank you{who}. Rest well and stay hydrated. Is there anything else I can help you with?"
          topic = st_fb.topic
          is_emergency = False
      if clean_text:
          hist.append({"role": "user", "text": clean_text})
    hist.append({"role": "assistant", "text": reply})

    st = get_state(f"fv:{session_id}")
    turn_usage = dict(LAST_USAGE)
    async def _noop_audio() -> str:
        return ""

    async def _persist_health() -> None:
        if _CONSENT.get(user_id, True) and user_id and not user_id.startswith("default"):
            if st.topic and st.topic != "general" and st.facts:
                await asyncio.to_thread(
                    save_health_record,
                    user_id,
                    "self",
                    member_label="self",
                    conditions=[st.topic],
                    notes=[f"{k}: {v}" for k, v in st.facts.items()],
                )
        else:
            _HISTORIES.pop(session_id, None)

    user_totals, session_tokens, _, audio_b64 = await asyncio.gather(
        asyncio.to_thread(
            record_user_tokens,
            user_id,
            turn_usage["prompt_tokens"],
            turn_usage["completion_tokens"],
            turn_usage["total_tokens"],
        ),
        asyncio.to_thread(
            save_chat_session_turn,
            user_id,
            session_id,
            st.topic or topic or "",
            st.facts,
            hist,
            turn_usage["total_tokens"],
        ),
        _persist_health(),
        synthesize_cloud_mp3_base64(reply, language=language) if include_audio else _noop_audio(),
    )

    return {
        "session_id": session_id,
        "transcript": clean_text or clean_in,
        "reply_text": reply,
        "spoken_text": reply,
        "audio_base64": audio_b64,
        "audio_mime": "audio/mpeg" if audio_b64 else "",
        "next_action": "emergency" if is_emergency else ("ask" if st.next_question else "continue"),
        "user_name": resolved_name or st.name or "",
        "usage": {
            "turn": turn_usage,
            "session_tokens": session_tokens,
            "total_user_tokens": user_totals["total_tokens"],
        },
        "topic": topic,
        "is_emergency": is_emergency,
        "state": {
            "name": st.name,
            "topic": st.topic,
            "facts": st.facts,
            "pending": st.pending,
            "next_question": st.next_question,
        },
    }


@router.get("/health")
async def health():
    return {"status": "ok", "service": "family-voice-care-cloud"}


@router.post("/text-turn")
async def text_turn(req: TextTurnRequest, authorization: str = Header(default="")):
    return await _process_turn(
        raw_text=req.text,
        user_id=req.user_id,
        session_id=req.session_id,
        user_name=req.user_name,
        language=req.language,
        include_audio=req.include_audio,
        auth_header=authorization,
    )


@router.post("/voice-turn")
async def voice_turn(
    audio: UploadFile = File(...),
    user_id: str = Form("default_user"),
    session_id: str = Form("default_session"),
    user_name: str = Form(""),
    language: str = Form("simple English"),
    transcript_hint: str = Form(""),
    authorization: str = Header(default=""),
):
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    transcript = ""
    try:
        transcript = await transcribe_with_groq(audio_bytes, audio.filename or "voice.wav", language=language)
    except Exception:
        transcript = ""
    hint = (transcript_hint or "").strip()
    if hint and not is_whisper_hallucination(hint) and len(hint) > len(transcript.strip()):
        transcript = hint
    from backend.chat.intent_understanding import normalize_spoken_health_text
    transcript = normalize_spoken_health_text(transcript)
    return await _process_turn(
        raw_text=transcript,
        user_id=user_id,
        session_id=session_id,
        user_name=user_name,
        language=language,
        include_audio=True,
        auth_header=authorization,
    )


@router.post("/consent")
async def set_consent(req: ConsentRequest):
    _CONSENT[req.user_id] = req.memory_consent
    return {"ok": True, "memory_consent": req.memory_consent}


@router.post("/forget")
async def forget(req: ForgetRequest):
    if req.session_id:
        _HISTORIES.pop(req.session_id, None)
        _STATES.pop(f"fv:{req.session_id}", None)
    return {"ok": True}


class SessionSummaryRequest(BaseModel):
    user_id: str = "web_guest"
    session_id: str | None = None
    user_name: str = ""
    language: str = "simple English"
    turns: list[dict[str, str]] = []
    title: str = ""


@router.get("/usage")
async def get_usage(user_id: str = "web_guest", authorization: str = Header(default="")):
    uid, name = await asyncio.to_thread(_resolve_user_name, user_id, "", authorization)
    totals = await asyncio.to_thread(get_user_token_totals, uid)
    sessions = await asyncio.to_thread(list_user_chat_sessions, uid, 15)
    return {"user_id": uid, "user_name": name, "usage": totals, "sessions": sessions}


@router.post("/sessions/summary")
async def summarize_history_session(req: SessionSummaryRequest, authorization: str = Header(default="")):
    uid, resolved_name = await asyncio.to_thread(_resolve_user_name, req.user_id, req.user_name, authorization)
    turns = req.turns
    topic = req.title
    facts: dict = {}
    if not turns:
        saved = await asyncio.to_thread(get_recent_chat_session, uid, None, req.session_id)
        if saved:
            turns = saved.get("turns") or []
            topic = saved.get("topic") or saved.get("title") or topic
            facts = saved.get("facts") or {}
    summary = await summarize_session_turns(
        turns=turns,
        topic=topic,
        facts=facts,
        user_name=resolved_name,
        language=req.language,
    )
    return {"summary": summary, "user_name": resolved_name}
