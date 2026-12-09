"""Gemini Multimodal Live API WebSocket proxy with CarePulse medical safety tool integration."""

from __future__ import annotations

import os
from typing import Any

DEFAULT_GEMINI_LIVE_MODEL = "models/gemini-2.5-flash-native-audio-preview-12-2025"

VOICE_PROFILES: dict[str, dict[str, str]] = {
    "sol": {
        "id": "sol",
        "label": "Sol (American Female)",
        "language": "en-US",
        "edge_voice": "en-US-JennyNeural",
        "gemini_voice": "Aoede",
        "rate": "+0%",
        "description": "Warm, natural American female voice",
    },
    "in_en_male": {
        "id": "in_en_male",
        "label": "Indian English — Male (Prabhat)",
        "language": "en-IN",
        "edge_voice": "en-IN-PrabhatNeural",
        "gemini_voice": "Charon",
        "rate": "+0%",
        "description": "Natural Indian English male voice",
    },
    "in_en_female": {
        "id": "in_en_female",
        "label": "Indian English — Female (Neerja)",
        "language": "en-IN",
        "edge_voice": "en-IN-NeerjaNeural",
        "gemini_voice": "Aoede",
        "rate": "+0%",
        "description": "Natural Indian English female voice",
    },
    "te_male": {
        "id": "te_male",
        "label": "Telugu — Male (Mohan)",
        "language": "te-IN",
        "edge_voice": "te-IN-MohanNeural",
        "gemini_voice": "Orus",
        "rate": "+0%",
        "description": "Natural Telugu male voice",
    },
    "te_female": {
        "id": "te_female",
        "label": "Telugu — Female (Shruti)",
        "language": "te-IN",
        "edge_voice": "te-IN-ShrutiNeural",
        "gemini_voice": "Kore",
        "rate": "+0%",
        "description": "Natural Telugu female voice",
    },
    "calm_gentle": {
        "id": "calm_gentle",
        "label": "Calm & Gentle (Jenny)",
        "language": "en-US",
        "edge_voice": "en-US-JennyNeural",
        "gemini_voice": "Leda",
        "rate": "-6%",
        "description": "Soft, unhurried, reassuring voice",
    },
    "warm_friendly": {
        "id": "warm_friendly",
        "label": "Warm & Friendly (Guy)",
        "language": "en-US",
        "edge_voice": "en-US-GuyNeural",
        "gemini_voice": "Puck",
        "rate": "+2%",
        "description": "Warm, approachable conversational voice",
    },
}


def get_voice_profile(voice_id: str | None) -> dict[str, str]:
    return VOICE_PROFILES.get(voice_id or "sol", VOICE_PROFILES["sol"])


def get_gemini_live_ws_url(api_key: str) -> str:
    return (
        "wss://generativelanguage.googleapis.com/ws/"
        f"google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={api_key}"
    )


def build_live_setup_message(
    model: str | None = None,
    voice_id: str | None = None,
    memory_context: str | None = None,
) -> dict[str, Any]:
    """Build the BidiGenerateContent setup payload with CarePulse medical safety tool."""
    chosen_model = model or os.getenv("GEMINI_LIVE_MODEL", DEFAULT_GEMINI_LIVE_MODEL)
    if not chosen_model.startswith("models/"):
        chosen_model = f"models/{chosen_model}"
    profile = get_voice_profile(voice_id)

    sys_text = (
        "You are CarePulse AI, a warm, gentle, caring health assistant on a live voice call. "
        "Speak in 1 to 2 short, natural, conversational sentences (at most 18 words per turn). "
        "Never use markdown, bullet points, or robotic phrases like 'Thank you for sharing that information' "
        "or 'As an AI assistant'. Support English, Telugu, and Telugu-Roman speech naturally. "
        "If the user interrupts, stop immediately and listen without repeating what you already said. "
        "For ANY health, symptom, medicine, food, hydration, or medical question, "
        "you MUST call the `carepulse_medical_answer` tool first and speak its safety-verified "
        "guidance without adding diagnoses or dosages."
    )
    if memory_context:
        sys_text += f"\n\nKNOWN PATIENT CONTEXT:\n{memory_context}"

    return {
        "setup": {
            "model": chosen_model,
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": profile.get("gemini_voice", "Aoede")}
                    }
                },
            },
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
            "realtimeInputConfig": {
                "automaticActivityDetection": {
                    "startOfSpeechSensitivity": "START_SENSITIVITY_HIGH",
                    "endOfSpeechSensitivity": "END_SENSITIVITY_LOW",
                    "prefixPaddingMs": 200,
                    "silenceDurationMs": 700,
                }
            },
            "systemInstruction": {
                "parts": [{"text": sys_text}]
            },
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "carepulse_medical_answer",
                            "description": "Run CarePulse's RAG, account memory, and medical safety pipeline for a user health question.",
                            "parameters": {
                                "type": "OBJECT",
                                "properties": {
                                    "question": {
                                        "type": "STRING",
                                        "description": "The user's health or medical question.",
                                    }
                                },
                                "required": ["question"],
                            },
                        }
                    ]
                }
            ],
        }
    }


def execute_carepulse_tool(
    question: str,
    history: list[dict[str, Any]],
    conversation_id: str,
    user_id: str | None = None,
    auth_token: str | None = None,
) -> str:
    """Execute CarePulse's existing pipeline so Gemini Live never bypasses medical safety or memory."""
    from backend.chat.pipeline import run_pipeline
    from backend.chat.account_memory import build_account_memory_context, save_health_record
    from backend.chat.diet_remedy_guide import guidance_for

    tokens: list[str] = []
    for event in run_pipeline(
        question,
        history,
        conversation_id=conversation_id,
        auth_token=auth_token,
    ):
        if event.get("type") == "token":
            tokens.append(event.get("text", ""))
    reply = " ".join("".join(tokens).split()).strip()
    if reply:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": reply})
        if user_id:
            try:
                save_health_record(user_id=user_id, question=question, answer=reply)
            except Exception:
                pass
    mem = build_account_memory_context(auth_token) or "" if auth_token else ""
    recent_ctx = " ".join(m.get("content", "") for m in history[-6:])
    try:
        from backend.chat.pipeline import _extract_profile_context, _answer_identity_question
        _prof = _extract_profile_context(history)
        if not _prof and user_id:
            from backend.main import get_user_profile
            _raw_p = get_user_profile(user_id) or {}
            for _k in ("name", "age", "gender"):
                if _raw_p.get(_k):
                    _prof[_k] = str(_raw_p[_k]).strip()
        _id_ans = _answer_identity_question(question, _prof)
        if _id_ans:
            return _id_ans
    except Exception:
        pass

    notes = guidance_for(question, mem, recent_ctx)
    base = reply or "I couldn't check that right now. Please try again."
    return f"{base}\n\n[FOOD & HOME REMEDY NOTES]: {notes}" if notes else base
