"""
human_style.py - makes CarePulse sound like a kind person using simple words.
Use it for BOTH the text chat (/ws/chat) and the Groq health pipeline behind the voice tool.
"""
import os
import re
import asyncio
import logging

logger = logging.getLogger(__name__)

try:
    from backend import config as _cfg
    _DEFAULT_MODEL = getattr(_cfg, "GROQ_CHAT_MODEL", None) or getattr(_cfg, "CHAT_MODEL_NAME", None) or "openai/gpt-oss-20b"
except Exception:
    _DEFAULT_MODEL = "openai/gpt-oss-20b"

CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", _DEFAULT_MODEL)
_FALLBACK_MODELS = list(dict.fromkeys([
    CHAT_MODEL,
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]))
_FALLBACK_MODELS = [
    model for model in _FALLBACK_MODELS
    if model != "llama-3.1-8b-instant"
]
_groq = None
LAST_USAGE: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _client():
    global _groq
    if _groq is None:
        from groq import AsyncGroq
        _groq = AsyncGroq(api_key=os.environ["GROQ_API_KEY"], timeout=8.0, max_retries=0)
    return _groq


from backend.chat.caretaker_prompt import SHARED_CARETAKER_PROMPT

SIMPLE_HUMAN_PROMPT = SHARED_CARETAKER_PROMPT + "\n\n" + """
HEALTH SAFETY
- Never name a disease as certain. Say "this can happen because of..." or "it may be...".
- Never prescribe medication or provide personalized medicine doses.
- Do not introduce specific medicine names in general symptom, food or home remedy answers.
- A general question such as what should I do is not a medication request.
- Discuss specific medicines only when relevant to an explicit medication question or an existing medication safety concern.
- For medication questions, provide general safety information rather than prescribing treatment.
- Consider age, pregnancy, allergies, existing medicines and medical conditions.
- Do not assume an over-the-counter medicine is safe for every patient.
- Recommend checking with a doctor or pharmacist when medication suitability is uncertain.
- Never advise stopping or changing prescribed medication without professional guidance.
- Never delay emergency care to discuss medication.
- Home remedies and food tips only help comfort. They do not replace medicine or a doctor.
- Recommend medical assessment when symptoms, risk factors, severity, duration or uncertainty warrant it.
- Do not add medical warnings to greetings, appreciation or unrelated routine questions.
- Explain relevant warning signs calmly without exaggerating or minimizing risk.
- Distinguish self-care, routine medical assessment, urgent assessment and emergency care.
- Persistent mild symptoms alone do not automatically require an ambulance.
- Recommend emergency services for genuine emergency warning signs.
- Do not group ordinary persistent symptoms with emergency warning signs.
- When symptoms persist, reassess severity and relevant risk factors.
- Keep routine answers to 1 or 2 short sentences, normally 15 to 35 words.
- Answer the exact question without repeating earlier guidance.
- Do not repeat warnings unless relevant to the current situation.
- Avoid unsupported reassurance or assumptions about the cause of symptoms.
- Never shorten essential medical safety instructions.
- Give essential safety guidance before optional details.
- Finish every medical explanation and safety instruction completely.
- For emergency signs (chest pain, trouble breathing, fainting,
  stroke signs, heavy bleeding), tell them to call 108 or 112 right now.
- Answer the actual question before offering additional guidance when medically safe.
- Do not automatically offer food, home remedies or another consultation question.
- Use previously reported patient details without asking for them again.
- Consider age, allergies, existing conditions, medications and dietary restrictions when relevant.
- Treat reported food allergies as dietary safety restrictions, not automatically as skin diseases.
- Never recommend a known allergen or foods containing it.
- Respect previously reported allergies and food restrictions throughout the conversation.
- Distinguish allergy history from an active allergic reaction.
- Prioritize emergency care for severe allergic reaction warning signs.
- If important medical information is missing, ask one focused question rather than guessing.
- Keep simple answers brief, but preserve complete medical explanations and safety advice.
- If symptoms persist or worsen, reassess instead of repeating the same advice.
- Respect the user's decision to decline suggestions or end the conversation.
""".strip()


def build_messages(history, user_text, rag_context="", memory="", extra_notes="", max_turns=10):
    system = SIMPLE_HUMAN_PROMPT
    if memory:
        system += f"\n\nWHAT YOU ALREADY KNOW ABOUT THIS PERSON:\n{memory}"
    if rag_context:
        system += ("\n\nTRUSTED MEDICAL NOTES (use these facts, say them in simple words, "
                   f"do not copy the text):\n{rag_context}")
    if extra_notes:
        system += (
            "\n\nCONVERSATION STAGE & GUIDANCE (preserve all clinical safety requirements; "
            "answer the current user intent when safe, use previous context, "
            "ask only necessary questions, allow topic changes, "
            "and never echo raw tags like [USER PROFILE]):\n"
            f"{extra_notes}"
        )
    system += """

FINAL RESPONSE POLICY:

CONCISE INFORMATIVE CONVERSATION:
- Apply the same conversational quality to text and voice.
- Understand the latest user question and previous patient context.
- Give a direct, useful answer in the first sentence.
- Normally use 1 or 2 short sentences and 15 to 30 words.
- Greetings and acknowledgments may be shorter.
- Make each sentence informative rather than adding filler.
- Ask at most one focused follow-up question per ordinary turn.
- Ask about missing duration, severity, measurements or relevant symptoms only when useful.
- Never ask again for information already provided.
- Do not ask a follow-up question merely to continue the conversation.
- For symptom reports, acknowledge briefly and ask the most useful missing question.
- For problem explanations, explain possible causes without guessing a diagnosis.
- For action questions, provide practical and medically appropriate guidance.
- For food questions, suggest 2 or 3 suitable familiar Indian foods.
- Respect allergies, age, medical conditions and dietary restrictions.
- Consider the requested meal or current meal time when available.
- Never repeat food options the user has rejected or cannot obtain.
- Ask what food is available if suitable alternatives are uncertain.
- For recovery updates, acknowledge improvement without claiming complete recovery.
- For thanks and goodbye, respond naturally without another medical question.
- Avoid automatic offers of food, remedies or further consultation.
- Avoid repeated greetings, unnecessary headings and long disease lists.
- Match the user's language and use simple everyday words.
- Never omit essential warnings, uncertainty or necessary medical guidance.
- Allow longer answers for emergencies, complex questions and explicitly requested details.


- Apply this policy to both text and voice.
- For ordinary questions, answer in 1 or 2 short sentences.
- Target 15 to 30 words for ordinary health questions.
- Simple greetings, acknowledgments and memory answers can be shorter.
- Avoid long lists of possible diseases.
- Do not repeat the entire consultation.
- Include only relevant medical warnings.
- Never shorten essential safety instructions.
- Answer the current question, not the entire consultation.
- Do not repeat previous advice without a relevant reason.
- Do not introduce specific medicines unless explicitly asked or needed for medication safety.
- Do not infer a likely diagnosis from insufficient information.
- Give 2 or 3 suitable food options for ordinary food questions.
- Check previous assistant messages before suggesting food.
- If the user says suggested food is unavailable, never repeat those options.
- Ask what foods are available at home if alternatives are uncertain.
- Respect known allergies, medical conditions and dietary restrictions.
- Do not recommend fever reducers or other medicines indirectly.
- Distinguish emergency symptoms from routine doctor follow-up.
- Do not add an automatic follow-up question.
- If the user declines a suggestion, acknowledge their preference.
- Medical safety takes priority over length.
- Preserve all essential emergency instructions.
- Give longer answers when medically necessary or explicitly requested.
"""
    msgs = [{"role": "system", "content": system}]
    msgs += list(history)[-max_turns * 2:]
    msgs.append({"role": "user", "content": user_text})
    return msgs


_gemini_client = None
_GEMINI_MODELS = list(dict.fromkeys([
    os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]))


def _get_gemini():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
    return _gemini_client


async def _gemini_chat_reply(msgs: list[dict], max_tokens: int) -> str:
    import asyncio
    from google.genai import types

    system_parts = [m["content"] for m in msgs if m.get("role") == "system" and m.get("content")]
    system_instruction = "\n\n".join(system_parts)

    contents = []
    for m in msgs:
        role = m.get("role")
        text = str(m.get("content") or m.get("text") or "").strip()
        if not text or role == "system":
            continue
        g_role = "model" if role == "assistant" else "user"
        contents.append(types.Content(role=g_role, parts=[types.Part.from_text(text=text)]))

    cfg = types.GenerateContentConfig(
        system_instruction=system_instruction or None,
        temperature=0.2,
        top_p=0.9,
        max_output_tokens=max_tokens,
    )

    client = _get_gemini()
    last_exc = None
    for model_name in _GEMINI_MODELS:
        try:
            resp = await client.aio.models.generate_content(
                model=model_name,
                contents=contents,
                config=cfg,
            )
            um = getattr(resp, "usage_metadata", None)
            if um is not None:
                LAST_USAGE["prompt_tokens"] = int(getattr(um, "prompt_token_count", 0) or 0)
                LAST_USAGE["completion_tokens"] = int(getattr(um, "candidates_token_count", 0) or 0)
                LAST_USAGE["total_tokens"] = int(getattr(um, "total_token_count", 0) or 0)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                return text
        except Exception as exc:
            last_exc = exc
            continue
    raise last_exc or RuntimeError("All Gemini models failed")



def _has_unsolicited_medicine(reply, user_text, history):
    """Screen common unsolicited medication recommendations."""
    medicine = (
        r"\b(?:paracetamol|acetaminophen|ibuprofen|aspirin|"
        r"dolo(?:\s*650)?|antibiotics?)\b"
    )

    request = (
        r"\b(?:medicine|medicines|medication|tablet|tablets|"
        r"dose|dosage|prescription|drug|drugs)\b"
    )

    current = (user_text or "").lower()

    if re.search(medicine, current, re.I):
        return False

    if re.search(request, current, re.I):
        return False

    if not re.search(medicine, reply or "", re.I):
        return False

    recommendation = (
        r"\b(?:take|taking|use|using|try|consider|recommend|"
        r"suggest|may help|can help|could help)\b"
    )

    sentences = re.split(r"(?<=[.!?])\s+|\n", reply or "")

    for sentence in sentences:
        if not re.search(medicine, sentence, re.I):
            continue

        if not re.search(recommendation, sentence, re.I):
            continue

        for match in re.finditer(recommendation, sentence, re.I):
            prefix = sentence[max(0, match.start() - 40):match.start()]

            if re.search(
                r"(?:do not|don't|never|should not|must not|avoid)\s*$",
                prefix,
                re.I,
            ):
                continue

            return True

    return False


async def chat_reply(history, user_text, rag_context="", memory="", extra_notes="", voice=False,
                     fallback_q="", short=True) -> str:
    msgs = build_messages(history, user_text, rag_context, memory, extra_notes)
    detailed_meals = "Answer the requested meals:" in extra_notes
    if detailed_meals:
        short = False

    tokens = 768 if short else 900

    if detailed_meals:
        tokens = 1000


    if os.getenv("GEMINI_API_KEY", "").strip():
        try:
            text = await asyncio.wait_for(_gemini_chat_reply(msgs, tokens), timeout=8.0)
            reply = simplify_reply(text or "", voice=voice)
            if not reply:
                raise RuntimeError("Gemini returned an empty usable response")
            if _has_unsolicited_medicine(reply, user_text, history):
                raise RuntimeError("Unrequested medicine recommendation")
            return reply
        except Exception as exc:
            logger.warning("Gemini fallback: %s", type(exc).__name__)
            if not os.getenv("GROQ_API_KEY", "").strip():
                raise
    resp = None
    last_exc = None
    deadline = asyncio.get_running_loop().time() + 18.0
    for model_name in _FALLBACK_MODELS:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            break
        try:
            resp = await asyncio.wait_for(
                _client().chat.completions.create(
                model=model_name,
                messages=msgs,
                temperature=0.2,
                top_p=0.9,
                max_tokens=tokens,
                ),
                timeout=min(8.0, remaining),
            )
            choices = getattr(resp, "choices", None)

            finish_reason = (
                getattr(choices[0], "finish_reason", None)
                if choices else None
            )

            if finish_reason in ("length", "content_filter"):
                last_exc = RuntimeError(
                    "Model response incomplete or filtered"
                )
                resp = None
                continue

            text = (
                getattr(choices[0].message, "content", "")
                if choices else ""
            ) or ""

            reply = simplify_reply(text, voice=voice)

            if not reply:
                last_exc = RuntimeError(
                    "Groq model returned an empty usable response"
                )
                resp = None
                continue

            if _has_unsolicited_medicine(reply, user_text, history):
                last_exc = RuntimeError("Unrequested medicine recommendation")
                resp = None
                continue

            break
        except Exception as exc:
            logger.warning("Groq model %s failed: %s", model_name, type(exc).__name__)
            last_exc = exc
            resp = None
            continue
    if resp is None:
        raise last_exc or RuntimeError("All Groq models failed")
    usage = getattr(resp, "usage", None)
    if usage is not None:
        LAST_USAGE["prompt_tokens"] = int(getattr(usage, "prompt_tokens", 0) or 0)
        LAST_USAGE["completion_tokens"] = int(getattr(usage, "completion_tokens", 0) or 0)
        LAST_USAGE["total_tokens"] = int(getattr(usage, "total_tokens", 0) or 0)
    return reply


JARGON = {
    "hypertension": "high blood pressure",
    "hypotension": "low blood pressure",
    "hyperglycemia": "high sugar",
    "hypoglycemia": "low sugar",
    "gastroenteritis": "stomach infection",
    "analgesic": "pain medicine",
    "antipyretic": "fever medicine",
    "myalgia": "body pain",
    "cephalalgia": "headache",
    "dyspnea": "trouble breathing",
    "nausea and vomiting": "feeling sick and throwing up",
    "consult a healthcare professional": "see a doctor",
    "consult your healthcare provider": "see a doctor",
    "healthcare professional": "doctor",
    "hydrate": "drink water",
    "hydration": "drinking enough water",
    "consume": "have",
    "administer": "give",
    "commence": "start",
    "inflammation": "swelling and pain",
    "symptoms": "signs",
}
_SAFETY_WORDS = ("doctor", "108", "112", "emergency", "hospital", "ambulance")
_AI_PHRASES = [r"as an ai( language model)?,?", r"i am not a (medical|doctor)[^.]*\.", r"i'm just an ai[^.]*\."]


def simplify_reply(text: str, voice: bool = False) -> str:
    t = text.strip()
    t = re.sub(r"[*_#`>]+", "", t)
    t = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", t, flags=re.M)
    for p in _AI_PHRASES:
        t = re.sub(p, "", t, flags=re.I)
    for hard, easy in JARGON.items():
        t = re.sub(rf"\b{re.escape(hard)}\b", easy, t, flags=re.I)
    t = re.sub(r"([^.!?:\s])[ \t]*\n+\s*", r"\1. ", t)
    t = re.sub(r"\s*\n+\s*", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)

    sentences = re.split(r"(?<=[.!?])\s+", t)
    # Preserve complete generated guidance instead of dropping sentences.
    limit = len(sentences)
    keep = [s for i, s in enumerate(sentences)
            if i < limit or any(w in s.lower() for w in _SAFETY_WORDS)]
    return " ".join(keep).strip()


def enforce_short_reply(text: str, fallback_q: str = "", max_words: int = 55) -> str:
    """Preserve complete answers and use fallback only for empty replies."""
    reply = simplify_reply(text or "", voice=False)

    if reply:
        return reply

    return simplify_reply(fallback_q or "", voice=False)


_WHISPER_JUNK = {"you", "thank you for watching", "thanks for watching", "subtitles by the amara.org community"}
UNCLEAR_REPLY = "Sorry, I didn't catch that. Could you say it once more?"


def looks_unclear(text: str) -> bool:
    if re.search(r"\b\d{2,3}(?:\.\d)?\b", text or ""):
        return False
    """True when speech-to-text probably gave garbage (silence hallucinations, noise, 1-letter results)."""
    t = (text or "").strip().lower().strip(" .!?,")
    if len(t) < 2 or t in _WHISPER_JUNK:
        return True
    good = sum(c.isalnum() or c.isspace() or c in '/.' for c in t)
    return not any(c.isalnum() for c in t) or good / max(len(t), 1) < 0.7


def clean_user_text(text: str) -> str:
    t = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text or "", flags=re.I)
    return re.sub(r"\s{2,}", " ", t).strip()
