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
        records = get_user_history(user_id, limit=5)
        lines = []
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
        st_fb = get_state(f"fv:{session_id}", name=resolved_name or None)
        clean_text = clean_in
        low = clean_in.lower()
        last_bot = (hist[-1]["text"].lower() if hist and hist[-1].get("role") == "assistant" else "")
        if any(w in low for w in ("bye", "goodbye", "see you", "thank you", "thanks")):
            reply = f"Take care{(' ' + resolved_name) if resolved_name else ''}! Rest well, stay hydrated, and reach out anytime if you need help."
        elif any(w in low for w in ("food", "eat", "eating", "diet", "meal", "hungry")) or ("food idea" in last_bot and low.strip(" .!") in ("yes", "yeah", "sure", "ok", "okay", "please")):
            if st_fb.topic == "fever":
                reply = "During a fever, stick to warm, light, easy-to-digest foods like soft khichdi, rice porridge, clear vegetable or dal soup, toast, banana, and plenty of water or ORS. Avoid oily, spicy, or heavy foods until your appetite returns."
            else:
                reply = "Choose light, warm, easy-to-digest meals like khichdi, dal soup, idli, oatmeal, or banana, and sip water or ORS regularly. Avoid spicy, fried, or heavy foods while recovering."
        elif st_fb.next_question:
            display_name = (resolved_name or "").strip()
            if not display_name and user_id and user_id.lower() != "web_guest":
                display_name = user_id.split()[0].title()
            who = f" {display_name}" if display_name else ""
            q = st_fb.next_question
            turn_idx = len(st_fb.asked)
            if q == "How are you feeling today?":
                reply = f"Hi{who}! It's good to hear from you. How are you feeling today?"
            elif q.startswith("Since when"):
                reply = f"Oh no{who}, I'm sorry you're dealing with that. {q}"
            elif "temperature" in q.lower():
                reply = f"Got it{who}. Please take it easy and sip some water or ORS. {q}"
            elif "reading" in q.lower():
                reply = f"I understand{who}. Keeping track of your numbers really helps. {q}"
            elif "which part" in q.lower():
                reply = f"I'm sorry that's bothering you{who}. {q}"
            else:
                if st_fb.topic == "fever" and "101" in str(st_fb.facts.get("temp", "")) and turn_idx == 1:
                    empathy = f"A 101°F fever can really wear you out{who}. Keep sipping water or ORS and rest in a cool room. "
                elif "no" in norm.lower() and "sleep" in " ".join(st_fb.asked).lower() and turn_idx == 3:
                    empathy = f"Poor sleep can definitely make a headache feel worse{who}. "
                else:
                    openers = [
                        f"Got it{who}, that helps me understand better. ",
                        f"Okay{who}, I'm glad I checked on that. ",
                        f"Understood{who}. ",
                    ]
                    empathy = openers[turn_idx % len(openers)]
                reply = f"{empathy}{q}"
        else:
            display_name = (resolved_name or "").strip()
            if not display_name and user_id and user_id.lower() != "web_guest":
                display_name = uid.split()[0].title()
            who = f" {display_name}" if display_name else ""
            temp_note = f" of {st_fb.facts['temp']}" if st_fb.facts.get("temp") else ""
            reading_note = f" ({st_fb.facts['reading']})" if st_fb.facts.get("reading") else ""
            advice_map = {
                "fever": f"Thank you for sharing all of that{who}. With a fever{temp_note}, rest in a cool room, drink plenty of water or ORS, eat light foods like khichdi or clear soup, and use a lukewarm sponge if you feel warm. See a doctor right away if it crosses 103°F, lasts over 3 days, or you feel very weak.",
                "headache": f"Thank you for sharing that{who}. Since lack of sleep can trigger headaches, rest in a quiet, dim room, take a break from screens, drink a full glass of water, and place a cool cloth on your forehead. Please seek urgent medical care if the pain turns sudden and severe or comes with blurry vision or vomiting.",
                "diabetes": f"Thank you{who}. For your diabetes{reading_note}, take your prescribed medicine on time, eat balanced meals like ragi roti, dal, and vegetables at regular intervals, and take a gentle 10-minute walk after meals. Contact your doctor if your sugar goes very high or very low.",
                "skin_allergy": f"Thank you{who}. For your skin allergy, avoid scratching, stay away from any new soap, dust, or trigger food, apply a cool damp cloth to calm the itch, and wear loose cotton clothes. Call 108 immediately if your lips or face swell or breathing becomes hard.",
                "stomach": f"Thank you{who}. For your gastric trouble, sip ORS or plain water slowly, stick to light meals like rice kanji, soft idli, or curd rice, and avoid spicy, oily, or sour foods. See a doctor right away if you have severe pain, blood, or cannot keep fluids down.",
                "skin": f"Thank you{who}. Keep the affected skin clean and dry, avoid scratching or harsh soaps, and use a cool clean compress to soothe irritation. Please consult a doctor if the rash spreads quickly, oozes, or comes with a fever.",
                "cold_cough": f"Thank you{who}. For your cough and cold, rest well, sip warm water, try steam inhalation for a blocked nose, do warm salt-water gargles for throat relief, and have warm rasam or dal soup. See a doctor if you have trouble breathing or the cough lasts over 2 weeks.",
            }
            reply = advice_map.get(
                st_fb.topic or "",
                f"Thank you{who}. Rest well, stay hydrated with water or ORS, and eat light meals while monitoring your symptoms. Please consult a doctor if symptoms worsen or do not improve.",
            )
        topic = st_fb.topic
        is_emergency = False

    if clean_text:
        hist.append({"role": "user", "text": clean_text})
    hist.append({"role": "assistant", "text": reply})

    st = get_state(f"fv:{session_id}")
    turn_usage = dict(LAST_USAGE)
    user_totals = await asyncio.to_thread(
        record_user_tokens,
        user_id,
        turn_usage["prompt_tokens"],
        turn_usage["completion_tokens"],
        turn_usage["total_tokens"],
    )
    session_tokens = await asyncio.to_thread(
        save_chat_session_turn,
        user_id,
        session_id,
        st.topic or topic or "",
        st.facts,
        hist,
        turn_usage["total_tokens"],
    )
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

    audio_b64 = await synthesize_cloud_mp3_base64(reply, language=language) if include_audio else ""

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
