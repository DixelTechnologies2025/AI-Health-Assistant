# backend/chat/voice.py - Speech-to-Text (Groq Whisper) & Indian Neural Text-to-Speech (Edge-TTS).

import io
import os
import re
import edge_tts

import html as _html

def _to_expressive_ssml(text: str, voice_name: str) -> str:
    """Wrap spoken reply in Edge-TTS SSML with natural pauses and warm rhythm."""
    clean = " ".join(text.strip().split())
    escaped = _html.escape(clean)
    # Add subtle breath pauses after sentence endings and commas
    escaped = re.sub(r"([.!?])\s+", r'\1<break time="240ms"/> ', escaped)
    escaped = re.sub(r",\s+", r',<break time="120ms"/> ', escaped)
    lang = "te-IN" if "te-IN" in voice_name else "en-US"
    # Slightly warmer, unhurried conversational pace
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="{lang}">'
        f'<voice name="{voice_name}">'
        f'<prosody rate="-3%" pitch="+1Hz">{escaped}</prosody>'
        f'</voice></speak>'
    )

from groq import Groq


VOICE_MAP = {
    "Simple English": "en-IN-NeerjaNeural",
    "English + Telugu": "te-IN-ShrutiNeural",
    "English + Hindi": "hi-IN-SwaraNeural",
}

VOICE_RATE = "-6%"
VOICE_PITCH = "+2Hz"


def _prepare_speech_text(text: str) -> str:
    """Clean markdown and expand clinical abbreviations for warm, clear pronunciation."""
    clean = re.sub(r"[*_`#>]+", "", text)
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    clean = clean.replace("°F", " degrees Fahrenheit").replace("°C", " degrees Celsius")
    clean = re.sub(r"\bmg\s*/\s*dL\b", "milligrams per deciliter", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bORS\b", "O R S", clean)
    clean = clean.replace("112 / 108", "1 1 2 or 1 0 8").replace("112/108", "1 1 2 or 1 0 8")
    # Ensure natural pauses between sentences
    clean = re.sub(r"\s*[\r\n]+\s*", ". ", clean)
    clean = re.sub(r"\.\.+", ".", clean)
    return " ".join(clean.split()).strip()


def transcribe_audio_bytes(audio_bytes: bytes, filename: str = "speech.webm", language: str = "Simple English") -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    client = Groq(api_key=api_key)
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename or "speech.webm"

    kwargs: dict = {
        "file": audio_file,
        "model": "whisper-large-v3",
        "response_format": "text",
        "temperature": 0.0,
        "prompt": (
            "CarePulse health consultation in Indian English. "
            "Common phrases: Hi, Hello, See you later, I am not feeling well, "
            "fever, headache, cough, cold, diabetes, gastric, acidity, stomach pain, body pain, yesterday, mild, moderate, severe."
        ),
    }
    if language == "Simple English":
        kwargs["language"] = "en"

    result = client.audio.transcriptions.create(
            prompt="Hello, I have a fever, 101 degrees, yesterday, headache, cough, cold, medicine, suggest food.",**kwargs)
    return str(result).strip()


async def synthesize_speech_mp3(text: str, language: str = "Simple English") -> bytes:
    voice = VOICE_MAP.get(language, "en-IN-NeerjaNeural")
    clean_text = _prepare_speech_text(text)
    if not clean_text:
        return b""
    communicate = edge_tts.Communicate(
        clean_text,
        voice,
        rate=VOICE_RATE,
        pitch=VOICE_PITCH,
    )
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)
