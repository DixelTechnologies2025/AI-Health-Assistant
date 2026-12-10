from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from backend.chat.account_memory import get_user_history, save_health_record
from backend.chat.dialog_state import _STATES, get_state
from backend.family_voice.cloud_voice import (
    generate_voice_turn_reply,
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
) -> dict:
    hist = _HISTORIES.setdefault(session_id, [])
    memory = await asyncio.to_thread(_load_memory_summary, user_id)

    try:
        clean_text, reply, topic, is_emergency = await generate_voice_turn_reply(
            raw_text=raw_text,
            session_id=session_id,
            history=hist,
            user_name=user_name,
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
        "transcript": clean_text or raw_text,
        "reply_text": reply,
        "spoken_text": reply,
        "audio_base64": audio_b64,
        "audio_mime": "audio/mpeg" if audio_b64 else "",
        "next_action": "emergency" if is_emergency else ("ask" if st.next_question else "close"),
        "topic": topic,
        "is_emergency": is_emergency,
        "state": {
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
async def text_turn(req: TextTurnRequest):
    return await _process_turn(
        raw_text=req.text,
        user_id=req.user_id,
        session_id=req.session_id,
        user_name=req.user_name,
        language=req.language,
        include_audio=req.include_audio,
    )


@router.post("/voice-turn")
async def voice_turn(
    audio: UploadFile = File(...),
    user_id: str = Form("default_user"),
    session_id: str = Form("default_session"),
    user_name: str = Form(""),
    language: str = Form("simple English"),
    transcript_hint: str = Form(""),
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
    if len(hint) > len(transcript.strip()):
        transcript = hint
    return await _process_turn(
        raw_text=transcript,
        user_id=user_id,
        session_id=session_id,
        user_name=user_name,
        language=language,
        include_audio=True,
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
