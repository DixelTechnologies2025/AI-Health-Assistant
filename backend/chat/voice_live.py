"""Gemini Multimodal Live API WebSocket proxy with CarePulse medical safety tool integration."""

from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_GEMINI_LIVE_MODEL = "models/gemini-2.5-flash-native-audio-preview-12-2025"


def get_gemini_live_ws_url(api_key: str) -> str:
    return (
        "wss://generativelanguage.googleapis.com/ws/"
        f"google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key={api_key}"
    )


def build_live_setup_message(model: str | None = None) -> dict[str, Any]:
    """Build the BidiGenerateContent setup payload with CarePulse medical safety tool."""
    chosen_model = model or os.getenv("GEMINI_LIVE_MODEL", DEFAULT_GEMINI_LIVE_MODEL)
    return {
        "setup": {
            "model": chosen_model,
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": "Aoede"}
                    }
                },
            },
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "You are CarePulse AI, a warm, concise, human-like health assistant. "
                            "Support English, Telugu, and Telugu-Roman speech naturally. "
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
