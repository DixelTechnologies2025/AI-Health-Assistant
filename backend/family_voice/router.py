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
    from backend.chat.account_memory import authenticate_token

    token = ""
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()

    authenticated_uid = authenticate_token(token) if token else None

    if not authenticated_uid:
        raise HTTPException(
            status_code=401,
            detail="Please sign in to continue."
        )

    from backend.chat.account_memory import get_account_username

    account_name = get_account_username(str(authenticated_uid))
    clean = (account_name or "").strip()
    name = clean.strip()

    return str(authenticated_uid), name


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
    transcript_hint: str = "",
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

    from backend.chat.account_memory import get_authenticated_patient_profile

    patient_profile = await asyncio.to_thread(
        get_authenticated_patient_profile, user_id
    )
    resolved_name = patient_profile["name"]
    resolved_age = patient_profile["age"]
    import hashlib
    import json

    client_session_id = session_id

    if not session_id.strip() or session_id in ("default", "default_session"):
        raise HTTPException(
            status_code=400,
            detail="A unique session ID is required."
        )

    session_id = hashlib.sha256(
        json.dumps([user_id, client_session_id]).encode("utf-8")
    ).hexdigest()

    if transcript_hint and not is_whisper_hallucination(transcript_hint):
        from backend.chat.transcript_safety import assess_transcript_conflict

        conflict = assess_transcript_conflict(clean_in, transcript_hint)
        if conflict.needs_clarification:
            reply = conflict.reply_text
            if conflict.is_emergency:
                from backend.chat.safety_state import SAFETY_STATE_REGISTRY
                SAFETY_STATE_REGISTRY.get_or_create(session_id).record_medical_emergency(None)
            audio = await synthesize_cloud_mp3_base64(reply, language=language) if include_audio else ""
            return dict(session_id=client_session_id, transcript=clean_in, reply_text=reply,
                        spoken_text=reply, audio_base64=audio, audio_mime="audio/mpeg" if audio else "",
                        next_action="emergency" if conflict.is_emergency else "ask",
                        topic=None, is_emergency=conflict.is_emergency, ignored_silence=False)

    hist = _HISTORIES.setdefault(session_id, [])
    # The shared engine owns patient history and recovery context.

    LAST_USAGE["prompt_tokens"] = 0
    LAST_USAGE["completion_tokens"] = 0
    LAST_USAGE["total_tokens"] = 0
    from backend.chat.account_memory import get_recovery_preference

    from backend.chat.recovery_memory import (
        load_shared_recovery_session,
    )

    token = (
        auth_header[7:].strip()
        if auth_header.lower().startswith("bearer ")
        else ""
    )

    try:
        last_sess = await asyncio.to_thread(
            load_shared_recovery_session,
            token,
            user_id,
            session_id,
            clean_in,
            hist,
        )

        clean_text, reply, topic, is_emergency = await generate_voice_turn_reply(
            raw_text=clean_in,
            session_id=session_id,
            history=hist,
            user_name=resolved_name,
            memory="",
            language=language,
            last_session=last_sess,
            user_age=resolved_age,
        )
    except Exception as exc:
        import logging
        logging.getLogger(__name__).error(
            "[VOICE ROUTER] Failed: %s",
            type(exc).__name__,
        )
        clean_text = clean_in
        reply = (
            "I am having trouble preparing a reliable response right now. "
            "Please try again. If symptoms are severe or worsening, "
            "seek medical attention."
        )
        from backend.chat.unified_safety import evaluate_unified_safety
        from backend.chat.consultation_history import get_consultation_history
        fallback = evaluate_unified_safety(clean_in, check_scope=False,
                                           history=get_consultation_history(session_id))
        is_emergency = fallback.is_emergency
        if fallback.reply_text:
            reply = fallback.reply_text
        topic = fallback.category

    if clean_text:
        hist.append({"role": "user", "text": clean_text})

    hist.append({"role": "assistant", "text": reply})
    del hist[:-40]

    from backend.chat.patient_memory import get_active_patient_state
    from backend.chat.dialog_state import DialogState
    st = get_active_patient_state(session_id) or DialogState()
    from backend.chat.patient_memory import get_patient_session_snapshot

    snapshot = get_patient_session_snapshot(session_id)
    turn_usage = dict(LAST_USAGE)

    async def _persist_shared_session():
        if not snapshot or not snapshot["turns"]:
            return 0

        return await asyncio.to_thread(
            save_chat_session_turn,
            user_id,
            session_id,
            snapshot["topic"],
            snapshot["facts"],
            snapshot["turns"],
            turn_usage["total_tokens"],
        )
    async def _noop_audio() -> str:
        return ""

    async def _persist_health() -> None:
        # Disabled until authenticated patient attribution is verified.
        return None

    user_totals, session_tokens, _, audio_b64 = await asyncio.gather(
        asyncio.to_thread(
            record_user_tokens,
            user_id,
            turn_usage["prompt_tokens"],
            turn_usage["completion_tokens"],
            turn_usage["total_tokens"],
        ),
        _persist_shared_session(),
        _persist_health(),
        synthesize_cloud_mp3_base64(reply, language=language) if include_audio else _noop_audio(),
    )

    return {
        "session_id": client_session_id,
        "transcript": clean_in,
        "reply_text": reply,
        "spoken_text": reply,
        "audio_base64": audio_b64,
        "audio_mime": "audio/mpeg" if audio_b64 else "",
        "next_action": "emergency" if is_emergency else ("ask" if st.next_question else "continue"),
        "user_name": resolved_name or "",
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
    user_id, user_name = _resolve_user_name(
        user_id, user_name, authorization
    )
    language = 'simple English'
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    transcript = ""
    try:
        transcript = await transcribe_with_groq(audio_bytes, audio.filename or "voice.wav", language=language)
    except Exception as exc:
        import logging
        status = getattr(getattr(exc, "response", None), "status_code", None)
        logging.getLogger(__name__).warning(
            "[VOICE STT] Failed: type=%s status=%s bytes=%s",
            type(exc).__name__, status, len(audio_bytes)
        )
        hint = (transcript_hint or "").strip()
        if not hint or is_whisper_hallucination(hint):
            raise HTTPException(
                status_code=503,
                detail="Speech recognition temporarily unavailable. Please try again."
            ) from None
        transcript = ""
    import logging
    logging.getLogger(__name__).info(
        "[VOICE STT] Completed: bytes=%s transcript_chars=%s",
        len(audio_bytes), len(transcript)
    )
    hint = (transcript_hint or "").strip()
    if not transcript.strip() and hint and not is_whisper_hallucination(hint):
        transcript = hint
    # Safety must see raw speech before any spelling or unit normalization.
    if is_whisper_hallucination(transcript) and hint and not is_whisper_hallucination(hint):
        transcript = hint
    return await _process_turn(
        raw_text=transcript,
        user_id=user_id,
        session_id=session_id,
        user_name=user_name,
        language=language,
        include_audio=True,
        auth_header=authorization,
        transcript_hint=hint,
    )


@router.post("/consent")
async def set_consent(
    req: ConsentRequest,
    authorization: str = Header(default="")
):
    uid, _ = await asyncio.to_thread(
        _resolve_user_name, req.user_id, "", authorization
    )

    _CONSENT[uid] = req.memory_consent

    return {
        "ok": True,
        "memory_consent": req.memory_consent
    }


@router.post("/forget")
async def forget(
    req: ForgetRequest,
    authorization: str = Header(default="")
):
    import hashlib
    import json

    from backend.chat.consultation_reset import (
        reset_consultation_context,
    )

    uid, _ = await asyncio.to_thread(
        _resolve_user_name, req.user_id, "", authorization
    )

    client_session_id = (req.session_id or "").strip()

    if not client_session_id:
        raise HTTPException(
            status_code=400,
            detail="A session ID is required."
        )

    scoped_id = hashlib.sha256(
        json.dumps([str(uid), client_session_id]).encode("utf-8")
    ).hexdigest()

    _HISTORIES.pop(scoped_id, None)

    reset_consultation_context(scoped_id)

    return {
        "ok": True,
        "scope": "in_memory_patient_context"
    }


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
