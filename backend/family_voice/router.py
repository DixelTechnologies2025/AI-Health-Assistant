from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel

from backend.chat.account_memory import _connect as _mem_connect, get_user_history, save_health_record
from backend.chat.dialog_state import _STATES, get_state
from backend.family_voice.cloud_voice import (
    generate_voice_turn_reply,
    is_whisper_hallucination,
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

    try:
        clean_text, reply, topic, is_emergency = await generate_voice_turn_reply(
            raw_text=clean_in,
            session_id=session_id,
            history=hist,
            user_name=resolved_name,
            memory=memory,
            language=language,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    if clean_text:
        hist.append({"role": "user", "text": clean_text})
    hist.append({"role": "assistant", "text": reply})

    st = get_state(f"fv:{session_id}")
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
