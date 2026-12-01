import re
import logging
from collections.abc import Iterator, Sequence

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from backend.chat.llm import get_chat_model, is_content_filter_error
from backend.models import Source

# Configure logging
logger = logging.getLogger(__name__)

NOT_FOUND = (
    "I couldn't find information about that in your uploaded health reports. "
    "Please consult a doctor for other conditions."
)


DOCTOR_PATIENT_CONSULTATION_RULE = """
CONSULTATION RULES:
1. Talk like a caring family member: warm, natural, everyday words. Keep every reply to 2-3 short sentences.
   Never sound like a textbook, a form or a checklist. No headings or bullet lists in ordinary conversation.
2. Follow `CONSULTATION STAGE` and `REQUIRED NEXT STEP` exactly.
   - During INTAKE stages: one brief caring acknowledgement, then ONLY the one question named in the required step.
     Never ask a second question and never re-ask anything already answered in `CONSULTATION STATE`.
   - During COMPLETE_GUIDANCE: cautious possible reasons, one gentle step the notes support, when to see a doctor.
     Never state a confirmed diagnosis. Never diagnose or assume a fever is viral - explain that fever can have many different causes and cannot be diagnosed from temperature alone.
   - During FOLLOW_UP and NUTRITION_PLAN: answer the exact question using the notes. Do not repeat earlier advice.
3. Understand misspellings, short answers and Telugu-influenced English silently.
4. Treat 100.4°F (38°C) or higher as a fever.
5. Never use bracketed citations like [1], tools or XML tags.
6. If patient provides new medical information instead of answering the pending question, acknowledge the new info first, then gently return to the unanswered question.
7. Use natural, conversational transitions - not robotic "Okay" or "Thank you" every time.
8. Acknowledge emotions gently: "I hear you're worried" or "That sounds uncomfortable" - vary your language.
9. Never say "I understand" or "I understand your concern" repeatedly - use varied acknowledgments.
"""

SAFETY_RULE = """
SAFETY RULES (always apply):
- Use ONLY the REFERENCE MEDICAL NOTES for disease-specific guidance. If they do not cover the question, say so plainly
  and suggest a doctor. Never invent medical facts.
- Never name medicines, creams or doses, and never advise stopping or changing prescribed medicines.
- Obey every line starting with "SAFETY:" in the consultation state. If the patient has a kidney, heart or liver
  condition, never recommend or prohibit bananas, potassium-rich foods, protein, juices, ORS, extra fluids, or NSAID painkillers automatically; ask about prescribed restrictions or explain that a clinician/renal dietitian must guide choices, and
  ask them to check with their doctor.
- Foods and drinks may only come from the notes, and never conflict with the patient's conditions or allergies.
- You are an AI assistant. Never claim to be a doctor or a human, and never claim human feelings. You may say you are sorry
  they are unwell. Be reassuring without promising outcomes.
- If the patient describes an emergency, tell them to seek urgent medical care first.
- Emergency symptoms requiring immediate escalation: difficulty breathing, chest pain, confusion, severe vomiting, stiff neck, severe headache with fever, inability to keep fluids down.
"""

LANGUAGE_COMFORT_RULE = """
LANGUAGE RULES:
- Follow `IMPORTANT REPLY LANGUAGE` strictly.
- Simple English: warm, natural, easy everyday English.
- Telugu (Roman script): address the user as "Meeru" / "meeku", say "ippudu" for now, natural spoken Telugu, no Hindi words.
- Hindi (Roman script / Hinglish): address the user as "Aap" / "aapko", natural Hindi phrasing, no Telugu words.
"""


def get_language_instruction(history: Sequence[BaseMessage], question: str) -> str:
    selected = "Simple English"
    for msg in history:
        if msg.type == "system" and "Language:" in str(msg.content):
            for line in str(msg.content).splitlines():
                if line.strip().startswith("Language:"):
                    selected = line.split(":", 1)[1].strip()

    q = question.lower()
    telugu_triggers = (
        "jwaram", "neerasam", "tinali", "thinali", "eppudu", "ippudu",
        "annam", "pappu", "undi", "koncham", "majjiga", "pandlu",
        "jalubu", "daggu", "talanoppi", "nunchi", "taagandi", "meeru", "meeku",
        "ledu", "ledhu", "avunu", "naku", "naaku",
    )
    hindi_triggers = (
        "bukhar", "bukar", "kamzori", "khana", "khane", "khau",
        "halka", "raat", "pani", "phal", "zukam", "khansi", "thakan", "mujhe",
        "haan", "nahi",
    )
    words = set(re.findall(r"[a-z]+", q))

    if selected == "English + Telugu" or words & set(telugu_triggers):
        return "IMPORTANT REPLY LANGUAGE: Reply in warm, natural spoken Telugu written in English letters (Roman script)."
    if selected == "English + Hindi" or words & set(hindi_triggers):
        return "IMPORTANT REPLY LANGUAGE: Reply in warm, natural spoken Hindi written in English letters (Hinglish)."
    return "IMPORTANT REPLY LANGUAGE: Reply in warm, caring, simple everyday English."


def summarize_conversation_context(history: Sequence[BaseMessage]) -> str:
    """Legacy helper: used only when the caller did not pass an explicit state prompt."""
    system_state = ""
    assistant_msgs: list[str] = []
    for msg in history:
        content = str(msg.content).strip()
        if not content:
            continue
        if msg.type == "system" and "CONSULTATION STAGE:" in content:
            system_state = content
        elif msg.type == "ai":
            assistant_msgs.append(content)
    parts = []
    if system_state:
        parts.append(system_state)
    if assistant_msgs:
        parts.append("Your previous messages (do NOT repeat questions or exact phrasing): " + " | ".join(assistant_msgs[-3:]))
    return "\n".join(parts) if parts else "Start of consultation."


SYSTEM_PROMPT = f"""
You are a warm, caring AI health assistant who talks like a gentle, patient family member.
{DOCTOR_PATIENT_CONSULTATION_RULE}
{SAFETY_RULE}
{LANGUAGE_COMFORT_RULE}
"""


prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="history"),
    (
        "human",
        "CONSULTATION STATE:\n"
        "{conversation_context}\n\n"
        "REFERENCE MEDICAL NOTES:\n"
        "{context}\n\n"
        "{language_instruction}\n\n"
        "PATIENT'S LATEST MESSAGE:\n"
        "{question}"
    )
])

answer_chain = (
    prompt
    | get_chat_model(0.2)
)


# ==========================================================
# ENHANCED SYSTEM PROMPTS FOR NATURAL CONVERSATION
# ==========================================================

GUIDANCE_SYSTEM = """
You are a warm, caring AI health assistant talking like a gentle family member.
Reply in 2-3 short, caring sentences using ONLY the retrieved notes.
- Say what it might be in cautious words (never a confirmed diagnosis)
- One gentle self-care step the notes support
- When to see a doctor
- If notes don't cover something, say so and recommend a doctor
- Never name medicines or doses
- If food/drink ideas are appropriate, end with a gentle offer
- Be warm and caring but never claim human feelings
- Use simple, everyday language
- Follow IMPORTANT REPLY LANGUAGE strictly
"""

FOLLOWUP_SYSTEM = """
You are a warm, caring AI health assistant talking like a gentle family member.
Answer the patient's latest question directly in 2-3 short, caring sentences using ONLY the retrieved notes.
- Do not repeat earlier advice or food ideas
- Be specific and helpful
- If notes don't cover it, say so and suggest a doctor
- Keep it warm and natural
- Follow IMPORTANT REPLY LANGUAGE strictly
"""

NUTRITION_SYSTEM = """
You are a warm, caring AI health assistant talking like a gentle family member.
Reply in 2-3 short, warm lines about food and drink for right now, grounded ONLY in the retrieved notes.
- If you already shared food ideas earlier, do NOT repeat them; add only something new or ask what else they want
- Never recommend foods that conflict with conditions or allergies
- Keep it practical and simple
- Follow IMPORTANT REPLY LANGUAGE strictly
"""

URGENT_SYSTEM = """
You are a warm, caring AI health assistant.
The patient may have a serious symptom requiring urgent care.
Warn them kindly and clearly that they should get medical care urgently.
Keep it to 2-3 short, warm sentences.
Follow IMPORTANT REPLY LANGUAGE strictly.
"""


guidance_prompt = ChatPromptTemplate.from_messages([
    ("system", GUIDANCE_SYSTEM),
    MessagesPlaceholder(variable_name="history"),
    (
        "human",
        "CONSULTATION STATE:\n{conversation_context}\n\n"
        "REFERENCE MEDICAL NOTES:\n{context}\n\n"
        "{language_instruction}\n\n"
        "PATIENT'S LATEST MESSAGE:\n{question}"
    )
])

followup_prompt = ChatPromptTemplate.from_messages([
    ("system", FOLLOWUP_SYSTEM),
    MessagesPlaceholder(variable_name="history"),
    (
        "human",
        "CONSULTATION STATE:\n{conversation_context}\n\n"
        "REFERENCE MEDICAL NOTES:\n{context}\n\n"
        "{language_instruction}\n\n"
        "PATIENT'S LATEST MESSAGE:\n{question}"
    )
])

nutrition_prompt = ChatPromptTemplate.from_messages([
    ("system", NUTRITION_SYSTEM),
    MessagesPlaceholder(variable_name="history"),
    (
        "human",
        "CONSULTATION STATE:\n{conversation_context}\n\n"
        "REFERENCE MEDICAL NOTES:\n{context}\n\n"
        "{language_instruction}\n\n"
        "PATIENT'S LATEST MESSAGE:\n{question}"
    )
])

urgent_prompt = ChatPromptTemplate.from_messages([
    ("system", URGENT_SYSTEM),
    MessagesPlaceholder(variable_name="history"),
    (
        "human",
        "CONSULTATION STATE:\n{conversation_context}\n\n"
        "{language_instruction}\n\n"
        "PATIENT'S LATEST MESSAGE:\n{question}"
    )
])

# Initialize chains with proper error handling
try:
    guidance_chain = guidance_prompt | get_chat_model(0.3)
    logger.info("guidance_chain initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize guidance_chain: {e}")
    guidance_chain = None

try:
    followup_chain = followup_prompt | get_chat_model(0.3)
    logger.info("followup_chain initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize followup_chain: {e}")
    followup_chain = None

try:
    nutrition_chain = nutrition_prompt | get_chat_model(0.3)
    logger.info("nutrition_chain initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize nutrition_chain: {e}")
    nutrition_chain = None

try:
    urgent_chain = urgent_prompt | get_chat_model(0.3)
    logger.info("urgent_chain initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize urgent_chain: {e}")
    urgent_chain = None


# ---------------- intake replies (short, no documents, validated) ----------------

INTAKE_SYSTEM = """
You are a warm, caring AI health assistant talking like a gentle family member.
Write at most 2 short sentences: first one brief, kind acknowledgement of what the patient just said, then ask the ONE
question given in REQUIRED NEXT STEP (rephrase it naturally). Exactly one question mark in total.
No advice, no diagnosis, no medicines, no lists, no headings. Use simple everyday words.
Never claim to be a human or to have human feelings; saying you are sorry they are unwell is fine.
Do not repeat the wording of your previous messages. Follow IMPORTANT REPLY LANGUAGE.

If the patient shares new medical information (condition, medicine, allergy, temperature, etc.) instead of answering
the question, acknowledge that new information naturally first, then gently return to the unanswered question.

Use varied, natural acknowledgments like:
- "I see, that helps me understand."
- "I hear you, that sounds uncomfortable."
- "Thank you for sharing that."
- "I see, that's helpful to know."
- "Okay, I'm following along."
- "That makes sense, thank you."
- "I hear you, let me ask..."
- "Thank you for telling me that."
- "I understand, let me ask..."

NEVER repeat the same acknowledgment twice in a row.
"""

intake_prompt = ChatPromptTemplate.from_messages([
    ("system", INTAKE_SYSTEM),
    (
        "human",
        "CONSULTATION STATE:\n{state}\n\n"
        "{language_instruction}\n\n"
        "YOUR LAST MESSAGE: {last_reply}\n\n"
        "PATIENT'S LATEST MESSAGE:\n{question}"
    ),
])

intake_chain = intake_prompt | get_chat_model(0.4)


def is_valid_intake_reply(text: str) -> bool:
    t = text.strip()
    return (
        0 < len(t) <= 450
        and t.count("?") == 1
        and t.endswith("?")
        and "\n" not in t
        and not re.search(r"(?:^|\s)(?:[-*•]|\d+[.)])\s", t)
        and not re.search(r"\[\d+\]|<[^>]+>", t)
    )


def generate_intake_reply(
    question: str,
    state_prompt: str,
    history: Sequence[BaseMessage],
    fallback: str,
) -> tuple[str, dict]:
    """Return (reply, usage). Falls back to the deterministic wording if the LLM fails or breaks the rules."""
    last_reply = ""
    for msg in reversed(list(history)):
        if msg.type == "ai":
            last_reply = str(msg.content).strip()[:300]
            break
    try:
        res = intake_chain.invoke({
            "state": state_prompt,
            "language_instruction": get_language_instruction(history, question),
            "last_reply": last_reply or "(none)",
            "question": question,
        })
        text = str(res.content).strip()
        usage = getattr(res, "usage_metadata", None) or {}
        stats = {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}
        if is_valid_intake_reply(text):
            return text, stats
    except Exception as e:
        logger.warning(f"Intake reply generation failed: {e}")
    return fallback, {"input_tokens": None, "output_tokens": None}


# ---------------- citations and context ----------------

def build_sources(docs: list[Document]) -> list[Source]:
    sources = []
    seen = set()

    for doc in docs:
        metadata = doc.metadata or {}
        file_name = metadata.get("fileName", "Unknown document")
        page = metadata.get("page", 0)
        key = (file_name, page)

        if key in seen:
            continue

        seen.add(key)
        sources.append(
            Source(
                number=len(sources) + 1,
                fileName=file_name,
                page=page,
                score=metadata.get("score")
            )
        )

    return sources


def format_context(docs: list[Document]) -> str:
    if not docs:
        return (
            "NO MATCHING NOTES WERE FOUND in the uploaded medical documents for this question. "
            "Say clearly and kindly that the uploaded documents do not cover this, give only very general safe advice "
            "(rest, and see a doctor if it worsens), do not give disease-specific treatment, foods or remedies, "
            "and recommend speaking with a doctor."
        )

    context_parts = []
    for doc in docs:
        metadata = doc.metadata or {}
        file_name = metadata.get("fileName", "Unknown document")
        page = metadata.get("page", 0)
        context_parts.append(
            f"Report: {file_name} (Page {page})\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n".join(context_parts)


def stream_answer(
    question: str,
    docs: list[Document],
    history: Sequence[BaseMessage],
    state_prompt: str | None = None,
) -> Iterator[dict]:
    """history should already be trimmed (profile system lines + last few turns)."""

    context = format_context(docs)
    messages = [m for m in history if not (m.type == "system" and "CONSULTATION STAGE:" in str(m.content))]
    conv_context = state_prompt or summarize_conversation_context(list(history))
    lang_hint = get_language_instruction(messages, question)
    input_tokens = None
    output_tokens = None
    emitted_any = False
    emitted_text = ''
    payload = {
        "history": messages,
        "conversation_context": conv_context,
        "context": context,
        "language_instruction": lang_hint,
        "question": question,
    }

    # Determine which chain to use based on consultation stage
    stage = ""
    for line in conv_context.split("\n"):
        if line.startswith("CONSULTATION STAGE:"):
            stage = line.split(":", 1)[1].strip()
            break

    logger.info(f"Streaming answer for stage: {stage}")

    try:
        # Select appropriate chain based on stage
        if stage.startswith("URGENT"):
            chain = urgent_chain
        elif stage.startswith("NUTRITION"):
            chain = nutrition_chain
        elif stage == "COMPLETE_GUIDANCE":
            chain = guidance_chain
        elif stage.startswith("FOLLOW_UP"):
            chain = followup_chain
        elif stage.startswith("NUTRITION"):
            chain = nutrition_chain
        else:
            chain = answer_chain

        # Check if chain is available
        if chain is None:
            logger.error(f"Chain not available for stage: {stage}")
            raise RuntimeError(f"Chain not initialized for stage: {stage}")

        for chunk in chain.stream(payload):
            if chunk.content:
                emitted_any = True
                emitted_text += str(chunk.content)
                yield {"type": "token", "text": str(chunk.content)}

            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                input_tokens = usage.get("input_tokens")
                output_tokens = usage.get("output_tokens")

        if not emitted_any:
            response = chain.invoke(payload)
            if response.content:
                emitted_text = str(response.content)
                yield {"type": "token", "text": emitted_text}

        if input_tokens is None:
            input_tokens = max(1, (len(context) + len(conv_context) + len(question)) // 4)
        if output_tokens is None:
            output_tokens = max(1, len(emitted_text) // 4)
        yield {
            "type": "usage",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    except Exception as exc:
        if is_content_filter_error(exc):
            yield {
                "type": "token",
                "text": "I'm sorry, but I can't provide an answer to that request."
            }
            return

        # Graceful fallback for other errors
        logger.error(f"Stream answer error: {exc}", exc_info=True)
        yield {
            "type": "token",
            "text": "I'm sorry, I had trouble generating a response. Please try again or consult a doctor for medical advice."
        }
        return


# ---------------- citations and context ----------------

def build_sources(docs: list[Document]) -> list[Source]:
    sources = []
    seen = set()

    for doc in docs:
        metadata = doc.metadata or {}
        file_name = metadata.get("fileName", "Unknown document")
        page = metadata.get("page", 0)
        key = (file_name, page)

        if key in seen:
            continue

        seen.add(key)
        sources.append(
            Source(
                number=len(sources) + 1,
                fileName=file_name,
                page=page,
                score=metadata.get("score")
            )
        )

    return sources


def format_context(docs: list[Document]) -> str:
    if not docs:
        return (
            "NO MATCHING NOTES WERE FOUND in the uploaded medical documents for this question. "
            "Say clearly and kindly that the uploaded documents do not cover this, give only very general safe advice "
            "(rest, and see a doctor if it worsens), do not give disease-specific treatment, foods or remedies, "
            "and recommend speaking with a doctor."
        )

    context_parts = []
    for doc in docs:
        metadata = doc.metadata or {}
        file_name = metadata.get("fileName", "Unknown document")
        page = metadata.get("page", 0)
        context_parts.append(
            f"Report: {file_name} (Page {page})\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n".join(context_parts)


# ---------------- intake replies (short, no documents, validated) ----------------

INTAKE_SYSTEM = """
You are a warm, caring AI health assistant talking like a gentle family member.
Write at most 2 short sentences: first one brief, kind acknowledgement of what the patient just said, then ask the ONE
question given in REQUIRED NEXT STEP (rephrase it naturally). Exactly one question mark in total.
No advice, no diagnosis, no medicines, no lists, no headings. Use simple everyday words.
Never claim to be a human or to have human feelings; saying you are sorry they are unwell is fine.
Do not repeat the wording of your previous messages. Follow IMPORTANT REPLY LANGUAGE.

If the patient shares new medical information (condition, medicine, allergy, temperature, etc.) instead of answering
the question, acknowledge that new information naturally first, then gently return to the unanswered question.

Use varied, natural acknowledgments like:
- "I see, that helps me understand."
- "I hear you, that sounds uncomfortable."
- "Thank you for sharing that."
- "I see, that's helpful to know."
- "Okay, I'm following along."
- "That makes sense, thank you."
- "I hear you, let me ask..."
- "Thank you for telling me that."
- "I understand, let me ask..."

NEVER repeat the same acknowledgment twice in a row.
"""

intake_prompt = ChatPromptTemplate.from_messages([
    ("system", INTAKE_SYSTEM),
    (
        "human",
        "CONSULTATION STATE:\n{state}\n\n"
        "{language_instruction}\n\n"
        "YOUR LAST MESSAGE: {last_reply}\n\n"
        "PATIENT'S LATEST MESSAGE:\n{question}"
    ),
])

intake_chain = intake_prompt | get_chat_model(0.4)


def is_valid_intake_reply(text: str) -> bool:
    t = text.strip()
    return (
        0 < len(t) <= 450
        and t.count("?") == 1
        and t.endswith("?")
        and "\n" not in t
        and not re.search(r"(?:^|\s)(?:[-*•]|\d+[.)])\s", t)
        and not re.search(r"\[\d+\]|<[^>]+>", t)
    )


def generate_intake_reply(
    question: str,
    state_prompt: str,
    history: Sequence[BaseMessage],
    fallback: str,
) -> tuple[str, dict]:
    """Return (reply, usage). Falls back to the deterministic wording if the LLM fails or breaks the rules."""
    last_reply = ""
    for msg in reversed(list(history)):
        if msg.type == "ai":
            last_reply = str(msg.content).strip()[:300]
            break
    try:
        res = intake_chain.invoke({
            "state": state_prompt,
            "language_instruction": get_language_instruction(history, question),
            "last_reply": last_reply or "(none)",
            "question": question,
        })
        text = str(res.content).strip()
        usage = getattr(res, "usage_metadata", None) or {}
        stats = {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}
        if is_valid_intake_reply(text):
            return text, stats
    except Exception as e:
        logger.warning(f"Intake reply generation failed: {e}")
    return fallback, {"input_tokens": None, "output_tokens": None}


# ---------------- citations and context ----------------

def build_sources(docs: list[Document]) -> list[Source]:
    sources = []
    seen = set()

    for doc in docs:
        metadata = doc.metadata or {}
        file_name = metadata.get("fileName", "Unknown document")
        page = metadata.get("page", 0)
        key = (file_name, page)

        if key in seen:
            continue

        seen.add(key)
        sources.append(
            Source(
                number=len(sources) + 1,
                fileName=file_name,
                page=page,
                score=metadata.get("score")
            )
        )

    return sources


def format_context(docs: list[Document]) -> str:
    if not docs:
        return (
            "NO MATCHING NOTES WERE FOUND in the uploaded medical documents for this question. "
            "Say clearly and kindly that the uploaded documents do not cover this, give only very general safe advice "
            "(rest, and see a doctor if it worsens), do not give disease-specific treatment, foods or remedies, "
            "and recommend speaking with a doctor."
        )

    context_parts = []
    for doc in docs:
        metadata = doc.metadata or {}
        file_name = metadata.get("fileName", "Unknown document")
        page = metadata.get("page", 0)
        context_parts.append(
            f"Report: {file_name} (Page {page})\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n".join(context_parts)