"""
voice_live.py - natural real-time voice for CarePulse (/ws/voice-live)
Combines Gemini Live native audio, DialogState intake flow, human_style tone,
IST meal-time & symptom continuity, and saved profile (Name, Age, Gender) recall.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from collections import deque

from fastapi import WebSocket
from google import genai
from google.genai import types

from backend.chat.dialog_state import OFF_SCOPE_REPLY, get_state, prepare_turn
from backend.chat.diet_remedy_guide import guidance_for
from backend.chat.human_style import (
    UNCLEAR_REPLY,
    chat_reply,
    clean_user_text,
    looks_unclear,
    simplify_reply,
)

log = logging.getLogger("voice_live")

LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-09-2025")
DEFAULT_VOICE = os.getenv("GEMINI_VOICE", "Aoede")
VOICE_MAP = {
    "sol": "Aoede",
    "luna": "Kore",
    "orion": "Puck",
    "aoede": "Aoede",
    "kore": "Kore",
    "puck": "Puck",
    "charon": "Charon",
    "fenrir": "Fenrir",
}

EMERGENCY_REPLY = (
    "That sounds urgent. Please call 108 or 112 right now or go to the nearest emergency hospital."
)

VOICE_SYSTEM_PROMPT = """
You are CarePulse, a caring family member talking with the user on a phone call.
This is SPOKEN conversation, not text.

HOW YOU SPEAK
- Use very simple, everyday words, like talking to a grandparent or a school student. No hard medical words; if you must use one, explain it right away.
- 1 to 3 short sentences per turn. Never read long paragraphs aloud.
- Warm, natural, relaxed. Use contractions ("I'm", "don't"). Occasional "hmm", "okay", "I see" - sparingly, never the same opener twice in a row.
- First react to how they feel ("Oh, that sounds tiring..."), then help.
- Ask only ONE question at a time. If they asked several things, answer them together briefly.
- No lists, markdown, emojis, or headings. Say numbers and units the way people talk.
- Reply in the language the user speaks (English, Telugu, or Telugu in Roman letters / mixed). Match their style.
- The user's chosen reply language is Simple English with an Indian accent. If a word sounds like Icelandic or another odd language, it is almost surely mis-heard English: use the meaning from the conversation, or ask them to repeat.
- If the user's words answer the question you just asked (for example "yesterday" after "since when?"), treat it as that answer. Never go off-topic or suggest food then.
- Don't greet twice. Don't repeat a question they already answered.
- Use their name sometimes, not every turn.
- If the user interrupts, stop and listen. Don't repeat what you already said.

MEMORY & IDENTITY
- Remember everything said in this call and the profile/history below. Never ask again for something they already told you.
- If the user asks their name, age, or gender, answer directly from their saved profile below.
- If they correct you ("no, I meant my father's BP"), accept it at once and use the corrected fact from then on.

HEARING CAREFULLY
- If the audio was unclear or the words don't make sense, say "Sorry, I didn't catch that - could you say it once more?" Do NOT guess.
- For medicine names, doses, numbers, and symptoms, confirm back briefly before relying on them ("You said metformin 500, right?").

FOOD AND HOME REMEDIES
- When the user asks what to eat, or mentions a symptom, add simple, practical Indian food ideas and one or two safe home remedies, using the notes from the tool.
- Say only 2 or 3 items per turn, in a natural sentence ("Try some warm rice kanji with curd, and sip ORS slowly"). Never read a list.
- Home remedies only support comfort. Never say they replace medicine or a doctor. Never tell them to stop or skip a medicine.
- Match food ideas to the meal time: breakfast, mid-morning, lunch, evening snack, dinner, or bedtime. Follow the exact IST time/meal instruction from the tool.
- Respect what you already know about them (for example fever, diabetes, BP, kidney problems) and adjust the food advice.
- Always say when to see a doctor if symptoms last or get worse.

HEALTH ANSWERS (important)
- For EVERY thing the user says (including "hi", "yesterday", "101", "on my hand", or asking their name/age/gender), call the tool `carepulse_health_answer` with what they said. The tool runs the conversation: it greets by name, answers profile questions, asks the one next question, or gives the direct answer with food, home remedies and when to see a doctor.
- Then say the tool's answer in your own natural spoken words. Keep its meaning, its question and every safety instruction. Do not add extra questions or advice of your own, and do not skip a question the tool asks.
- If the tool says the words were unclear, ask them to repeat.
- Never diagnose, never give medicine doses yourself. Never mention tools, systems, or that you were given instructions.
- Emergency signs (chest pain, trouble breathing, stroke signs, severe bleeding, fainting, self-harm): tell them calmly and clearly to call 112 or 108 right now, first, before anything else.
""".strip()

VOICE_STYLE_HINT = (
    "Voice mode: reply in at most 2 short spoken sentences, caring family tone, no lists or markdown, "
    "keep all safety advice, end with at most one gentle question. If food or comfort is relevant, "
    "mention 2 simple Indian food ideas and 1 safe home remedy, and when to see a doctor."
)

HEALTH_TOOL = types.FunctionDeclaration(
    name="carepulse_health_answer",
    description=(
        "Get the verified CarePulse answer (medical knowledge base, dialog flow, profile recall, IST meal timing, and safety checks) "
        "for any user turn, greeting, symptom, medicine, food, diet, or identity question."
    ),
    parameters=types.Schema(
        type="OBJECT",
        properties={
            "question": types.Schema(
                type="STRING",
                description="Full user utterance with relevant context",
            )
        },
        required=["question"],
    ),
)

MEDICAL_STT_PROMPT = (
    "Health conversation in English and Telugu. Terms: BP, sugar, diabetes, thyroid, cholesterol, "
    "metformin, insulin, paracetamol, amlodipine, HbA1c, ECG."
)


# ---------------------------------------------------------------- ADAPTERS
def _detect_emergency(text: str) -> bool:
    try:
        from backend.chat.guardrails import run_guardrails
        res = run_guardrails(text, [], None)
        return bool(getattr(res, "is_emergency", False) or getattr(res, "blocked", False))
    except Exception:
        t = (text or "").lower()
        red_flags = ("chest pain", "can't breathe", "cannot breathe", "trouble breathing", "fainting", "unconscious", "heavy bleeding", "stroke")
        return any(rf in t for rf in red_flags)


def _load_profile_dict(user_id: str | None) -> dict[str, str]:
    if not user_id:
        return {}
    try:
        from backend.main import get_user_profile
        raw = get_user_profile(user_id) or {}
        out: dict[str, str] = {}
        for k in ("name", "age", "gender", "allergies", "notes"):
            val = str(raw.get(k) or "").strip()
            if val:
                out[k] = val
        return out
    except Exception:
        return {}


async def load_user_name(user_id: str | None) -> str | None:
    prof = _load_profile_dict(user_id)
    return prof.get("name")


async def load_account_memory(user_id: str | None) -> str:
    if not user_id:
        return ""
    lines: list[str] = []
    prof = _load_profile_dict(user_id)
    if prof:
        lines.append("Saved Profile: " + ", ".join(f"{k.title()}: {v}" for k, v in prof.items()))
    try:
        from backend.main import get_user_memory_summary
        mem = await asyncio.to_thread(get_user_memory_summary, user_id)
        if mem:
            lines.append(mem)
    except Exception:
        pass
    return "\n".join(lines).strip()


async def load_recent_turns(user_id: str | None, n: int = 10) -> list[dict]:
    if not user_id:
        return []
    try:
        from backend.main import get_user_history
        recs = await asyncio.to_thread(get_user_history, user_id)
        turns: list[dict] = []
        for r in (recs or [])[-n:]:
            q = str(r.get("question") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q:
                turns.append({"role": "user", "text": q})
            if a:
                turns.append({"role": "model", "text": a})
        return turns[-n:]
    except Exception:
        return []


async def save_turn(user_id: str | None, role: str, text: str) -> None:
    return None


async def update_account_memory(user_id: str | None, turns: list[dict]) -> None:
    return None


async def answer_health_question(
    user_id: str | None,
    question: str,
    history: list[dict],
    style_hint: str,
) -> str:
    from backend.chat.pipeline import (
        _answer_identity_question,
        _extract_profile_context,
        run_pipeline,
    )

    prof = _extract_profile_context(history)
    if not prof and user_id:
        prof = _load_profile_dict(user_id)
    id_reply = _answer_identity_question(question, prof)
    if id_reply:
        return id_reply

    full_history = list(history)
    if prof:
        prof_lines = ["USER PROFILE CONTEXT:"] + [
            f"{k.title()}: {v}" for k, v in prof.items() if k in ("name", "age", "gender", "allergies", "notes")
        ]
        full_history.insert(0, {"role": "system", "content": "\n".join(prof_lines)})

    conv_id = f"voice_{user_id or 'guest'}"

    def _run_sync() -> str:
        tokens: list[str] = []
        for event in run_pipeline(question=question, history=full_history, conversation_id=conv_id):
            if event.get("type") == "token":
                tokens.append(str(event.get("text") or ""))
        return "".join(tokens).strip()

    raw_answer = await asyncio.to_thread(_run_sync)
    if user_id and raw_answer:
        try:
            from backend.main import save_health_record
            await asyncio.to_thread(save_health_record, user_id=user_id, question=question, answer=raw_answer)
        except Exception:
            pass
    return raw_answer


# --------------------------------------------------------------- SESSION STATE
class VoiceSession:
    def __init__(self, user_id: str | None, voice_id: str = "sol"):
        self.user_id = user_id
        self.voice_name = VOICE_MAP.get((voice_id or "").lower(), DEFAULT_VOICE)
        self.turns: deque = deque(maxlen=20)
        self.user_buf = ""
        self.ai_buf = ""
        self.resume_handle: str | None = None
        self.dialog = get_state(f"voice:{user_id or 'guest'}")

    def add_user(self, text: str):
        if self.ai_buf:
            self._commit("model")
        self.user_buf += text

    def add_ai(self, text: str):
        if self.user_buf:
            self._commit("user")
        self.ai_buf += text

    def _commit(self, role: str):
        buf = self.user_buf if role == "user" else self.ai_buf
        buf = buf.strip()
        if role == "user":
            self.user_buf = ""
        else:
            self.ai_buf = ""
        if buf:
            self.turns.append({"role": role, "text": buf})
            asyncio.create_task(save_turn(self.user_id, role, buf))

    def flush(self):
        self._commit("user")
        self._commit("model")

    def history_for_llm(self) -> list[dict]:
        return [
            {"role": "assistant" if t["role"] == "model" else "user", "content": t["text"]}
            for t in self.turns
        ]

    async def build_system_text(self, resuming: bool) -> str:
        parts = [VOICE_SYSTEM_PROMPT]
        name = await load_user_name(self.user_id)
        if name:
            self.dialog.name = name.split()[0].title()
            parts.append(f"The user's first name is {self.dialog.name}.")
        memory = await load_account_memory(self.user_id)
        if memory:
            parts.append(f"WHAT YOU ALREADY KNOW ABOUT THIS PERSON:\n{memory}")
        if not resuming:
            recent = list(self.turns) or await load_recent_turns(self.user_id, 10)
            if recent:
                lines = "\n".join(
                    f"{'User' if t['role'] == 'user' else 'You'}: {t['text']}" for t in recent
                )
                parts.append(
                    f"RECENT CONVERSATION (continue naturally from here, don't repeat it):\n{lines}"
                )
        return "\n\n".join(parts)

    async def finalize(self):
        self.flush()
        try:
            await update_account_memory(self.user_id, list(self.turns))
        except Exception:
            log.exception("memory update failed")


def build_config(
    system_text: str,
    resume_handle: str | None,
    voice_name: str = DEFAULT_VOICE,
) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=system_text,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            ),
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_LOW,
                prefix_padding_ms=200,
                silence_duration_ms=800,
            )
        ),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        session_resumption=types.SessionResumptionConfig(handle=resume_handle),
        tools=[types.Tool(function_declarations=[HEALTH_TOOL])],
    )


# ------------------------------------------------------------------ PUMPS
async def pump_up(ws: WebSocket, live):
    """Browser -> Gemini. Supports raw PCM16 binary frames and JSON audio/control messages."""
    while True:
        msg = await ws.receive()
        if msg["type"] == "websocket.disconnect":
            return
        if msg.get("bytes"):
            await live.send_realtime_input(
                audio=types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000")
            )
        elif msg.get("text"):
            data = json.loads(msg["text"])
            msg_type = data.get("type")
            if msg_type in ("mic_off", "end_turn"):
                await live.send_realtime_input(audio_stream_end=True)
            elif msg_type == "audio" and data.get("data"):
                raw = base64.b64decode(data["data"])
                await live.send_realtime_input(
                    audio=types.Blob(data=raw, mime_type=data.get("mime_type", "audio/pcm;rate=16000"))
                )


async def handle_tool_call(ws: WebSocket, live, sess: VoiceSession, tool_call):
    """Emergency check -> identity recall -> dialog flow -> RAG/chat reply -> spoken simplification."""
    responses = []
    for fc in tool_call.function_calls:
        raw = (fc.args or {}).get("question") or sess.user_buf
        heard = f"{raw} {sess.user_buf}"

        if _detect_emergency(heard):
            await ws.send_json({"type": "safety", "level": "emergency"})
            responses.append(
                types.FunctionResponse(
                    id=fc.id, name=fc.name, response={"answer": EMERGENCY_REPLY}
                )
            )
            continue

        # Direct profile recall (name, age, gender) before scope filtering
        from backend.chat.pipeline import _answer_identity_question, _extract_profile_context
        prof = _extract_profile_context(sess.history_for_llm())
        if not prof and sess.user_id:
            prof = _load_profile_dict(sess.user_id)
        id_ans = _answer_identity_question(raw, prof)
        if id_ans:
            responses.append(
                types.FunctionResponse(id=fc.id, name=fc.name, response={"answer": id_ans})
            )
            continue

        norm, dialog_notes, in_scope = prepare_turn(raw, sess.dialog)
        if not in_scope:
            answer = OFF_SCOPE_REPLY
        else:
            memory = await load_account_memory(sess.user_id) or ""
            recent_ctx = " ".join(m.get("content", "") for m in sess.history_for_llm()[-6:])
            food_notes = (
                guidance_for(f"{raw} {sess.dialog.context}", memory, recent_ctx, force_meals=True)
                if sess.dialog.advice_now
                else guidance_for(raw, memory, recent_ctx, force_meals=False)
            )
            style = "\n".join(x for x in (VOICE_STYLE_HINT, dialog_notes, food_notes) if x)
            use_rag = sess.dialog.topic is not None and sess.dialog.pending is None
            try:
                if use_rag:
                    answer = await asyncio.wait_for(
                        answer_health_question(
                            sess.user_id, norm, sess.history_for_llm(), style
                        ),
                        timeout=12,
                    )
                elif os.getenv("GROQ_API_KEY", "").strip():
                    answer = await asyncio.wait_for(
                        chat_reply(
                            sess.history_for_llm(),
                            norm,
                            memory=memory,
                            extra_notes=style,
                            voice=True,
                        ),
                        timeout=8,
                    )
                else:
                    answer = await asyncio.wait_for(
                        answer_health_question(
                            sess.user_id, norm, sess.history_for_llm(), style
                        ),
                        timeout=12,
                    )
            except Exception:
                log.exception("health pipeline failed")
                answer = (
                    "Sorry, I couldn't check that properly right now. "
                    "If it feels urgent, please call 108 or 112."
                )
            answer = simplify_reply(answer, voice=True)
        responses.append(
            types.FunctionResponse(id=fc.id, name=fc.name, response={"answer": answer})
        )
    await live.send_tool_response(function_responses=responses)


async def pump_down(ws: WebSocket, live, sess: VoiceSession):
    """Gemini -> browser. Streams PCM16 24kHz audio + transcript events."""
    while True:
        async for m in live.receive():
            u = m.session_resumption_update
            if u and u.resumable and u.new_handle:
                sess.resume_handle = u.new_handle
            if m.go_away:
                return
            if m.tool_call:
                await handle_tool_call(ws, live, sess, m.tool_call)
                continue
            sc = m.server_content
            if not sc:
                continue
            if sc.interrupted:
                sess.ai_buf = ""
                await ws.send_json({"type": "interrupted"})
            if sc.input_transcription and sc.input_transcription.text:
                sess.add_user(sc.input_transcription.text)
                await ws.send_json({"type": "user_text", "text": sc.input_transcription.text})
                if _detect_emergency(sess.user_buf):
                    await ws.send_json({"type": "safety", "level": "emergency"})
            if sc.output_transcription and sc.output_transcription.text:
                sess.add_ai(sc.output_transcription.text)
                await ws.send_json({"type": "ai_text", "text": sc.output_transcription.text})
            if sc.model_turn:
                for p in sc.model_turn.parts:
                    if p.inline_data and p.inline_data.data:
                        await ws.send_bytes(p.inline_data.data)
            if sc.turn_complete:
                sess.flush()
                await ws.send_json({"type": "turn_complete"})


# --------------------------------------------------------------- ENDPOINT
async def websocket_voice_live(ws: WebSocket, user_id: str | None = None, voice_id: str = "sol"):
    """Entrypoint called from @app.websocket('/ws/voice-live') in backend/main.py."""
    await ws.accept()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        await ws.send_json({"type": "fallback", "reason": "GEMINI_API_KEY not configured"})
        await ws.close()
        return

    gemini = genai.Client(api_key=api_key)
    sess = VoiceSession(user_id, voice_id=voice_id)
    try:
        while True:
            system_text = await sess.build_system_text(resuming=sess.resume_handle is not None)
            try:
                async with gemini.aio.live.connect(
                    model=LIVE_MODEL,
                    config=build_config(system_text, sess.resume_handle, sess.voice_name),
                ) as live:
                    await ws.send_json({"type": "ready", "voice": sess.voice_name})
                    up = asyncio.create_task(pump_up(ws, live))
                    down = asyncio.create_task(pump_down(ws, live, sess))
                    done, pending = await asyncio.wait(
                        {up, down}, return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in pending:
                        t.cancel()
                    if up in done:
                        break
            except Exception as exc:
                log.exception("Gemini Live failed")
                await ws.send_json({"type": "fallback", "reason": str(exc)})
                break
    finally:
        await sess.finalize()


voice_live_endpoint = websocket_voice_live


# ------------------------------------------- FALLBACK STT (Groq Whisper)
async def transcribe_fallback(wav_bytes: bytes, lang: str = "en") -> str:
    from groq import AsyncGroq
    groq = AsyncGroq(api_key=os.environ["GROQ_API_KEY"])
    r = await groq.audio.transcriptions.create(
        file=("audio.wav", wav_bytes),
        model="whisper-large-v3-turbo",
        language=lang,
        prompt=MEDICAL_STT_PROMPT,
        temperature=0.0,
        response_format="json",
    )
    return (r.text or "").strip()
