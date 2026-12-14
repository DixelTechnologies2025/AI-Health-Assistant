import asyncio
import io
import pytest
from fastapi import HTTPException, UploadFile


def test_voice_transcribe_empty_audio_returns_400(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    from backend.main import transcribe_voice_groq

    upload = UploadFile(filename="empty.webm", file=io.BytesIO(b""))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(transcribe_voice_groq(upload))
    assert exc.value.status_code == 400


def test_voice_speak_empty_text_returns_400():
    from backend.main import speak_voice_mp3

    with pytest.raises(HTTPException) as exc:
        asyncio.run(speak_voice_mp3({"text": "   ", "language": "english"}))
    assert exc.value.status_code == 400
