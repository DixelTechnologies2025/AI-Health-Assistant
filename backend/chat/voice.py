# backend/chat/voice.py - Speech-to-Text (Groq Whisper) & Indian Neural Text-to-Speech (Edge-TTS).

import io
import os
import edge_tts
from groq import Groq


VOICE_MAP = {
    "Simple English": "en-IN-NeerjaNeural",
    "English + Telugu": "te-IN-ShrutiNeural",
    "English + Hindi": "hi-IN-SwaraNeural",
}


def transcribe_audio_bytes(audio_bytes: bytes, filename: str = "speech.webm") -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    client = Groq(api_key=api_key)
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename or "speech.webm"

    result = client.audio.transcriptions.create(
        file=audio_file,
        model="whisper-large-v3",
        response_format="text",
    )
    return str(result).strip()


async def synthesize_speech_mp3(text: str, language: str = "Simple English") -> bytes:
    voice = VOICE_MAP.get(language, "en-IN-NeerjaNeural")
    clean_text = " ".join(text.replace("*", "").replace("#", "").split())
    communicate = edge_tts.Communicate(clean_text, voice)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)
