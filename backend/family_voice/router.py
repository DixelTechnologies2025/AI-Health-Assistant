from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from backend.family_voice.cloud_voice import (
    generate_cloud_reply,
    synthesize_cloud_mp3_base64,
    transcribe_with_groq,
)
from backend.family_voice.safety import evaluate_safety
from backend.family_voice.state_machine import advance_state, clear_state, get_state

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


async def _process_turn(
    raw_text: str,
    user_id: str,
    session_id: str,
    user_name: str,
    language: str,
    include_audio: bool,
) -> dict:
    st = get_state(session_id=session_id, user_id=user_id, user_name=user_name, language=language)
    safety = evaluate_safety(raw_text, topic=st.topic)
    clean_text = advance_state(
        raw_text=raw_text,
        st=st,
        is_emergency=safety.is_emergency,
        warning_signs=safety.warning_signs,
    )

    hist = _HISTORIES.setdefault(session_id, [])
    if clean_text:
        hist.append({"role": "user", "text": clean_text})

    try:
        reply = generate_cloud_reply(
            user_text=clean_text or raw_text,
            st=st,
            history=hist,
            emergency_text=safety.reply_text,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    hist.append({"role": "assistant", "text": reply})

    if not _CONSENT.get(user_id, True):
        _HISTORIES.pop(session_id, None)

    spoken_text = reply
    if not st.first_audio_done:
        st.first_audio_done = True
        spoken_text = f"I'm Family Voice Care, speaking with an AI voice. {reply}"

    audio_b64 = await synthesize_cloud_mp3_base64(spoken_text, language=language) if include_audio else ""

    return {
        "session_id": session_id,
        "transcript": clean_text or raw_text,
        "reply_text": reply,
        "spoken_text": spoken_text,
        "audio_base64": audio_b64,
        "audio_mime": "audio/mpeg" if audio_b64 else "",
        "next_action": st.next_action,
        "topic": st.topic,
        "is_emergency": safety.is_emergency,
        "state": st.to_json_dict(),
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
        clear_state(req.session_id)
    return {"ok": True}
