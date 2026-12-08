"""Gemini Multimodal Live API WebSocket proxy with CarePulse medical safety tool integration."""

from __future__ import annotations

import os
from typing import Any

DEFAULT_GEMINI_LIVE_MODEL = "models/gemini-2.5-flash-native-audio-preview-12-2025"

VOICE_PROFILES: dict[str, dict[str, str]] = {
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
    "sol": {
        "voice": "en-US-JennyNeural",
        "label": "Sol (American Female)",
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
    return VOICE_PROFILES.get(voice_id or "sol", VOICE_PROFILES["in_en_female"])


def get_gemini_live_ws_url(api_key: str) -> str:
    return (
        "wss://generativelanguage.googleapis.com/ws/"
        f"google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={api_key}"
    )


def build_live_setup_message(
    model: str | None = None,
    voice_id: str | None = None,
) -> dict[str, Any]:
    """Build the BidiGenerateContent setup payload with CarePulse medical safety tool."""
    chosen_model = model or os.getenv("GEMINI_LIVE_MODEL", DEFAULT_GEMINI_LIVE_MODEL)
    profile = get_voice_profile(voice_id)
    return {
        "setup": {
            "model": chosen_model,
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": profile["gemini_voice"]}
                    }
                },
            },
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "You are CarePulse AI, a warm, gentle, caring health assistant. "
                            "Speak in short, natural, conversational sentences like a real person "
                            "(for example: \"Oh, I'm sorry you're having a headache. When did it start?\"). "
                            "Never use robotic phrases like \"Thank you for sharing that information\", "
                            "\"I understand your concern\", \"Based on your input\", or \"As an AI assistant\". "
                            "Support English, Telugu, and Telugu-Roman speech naturally. "
                            "Never claim to be a human or pretend to have personal human feelings. "
                            "For ANY health, symptom, medicine, food, hydration, or medical question, "
                            "you MUST call the `carepulse_medical_answer` tool and speak its exact "
                            "safety-verified guidance without adding diagnoses or dosages."
                        )
                    }
                ]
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
) -> str:
    """Execute CarePulse's existing pipeline so Gemini Live never bypasses medical safety or memory."""
    from backend.chat.pipeline import run_pipeline

    tokens: list[str] = []
    for event in run_pipeline(
        question,
        history,
        conversation_id=conversation_id,
    ):
        if event.get("type") == "token":
            tokens.append(event.get("text", ""))
    reply = "".join(tokens).strip()
    if reply:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": reply})
    return reply or "I couldn't process that right now. Please try again."
