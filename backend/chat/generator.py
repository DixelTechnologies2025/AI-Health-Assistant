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


HUMAN_CARE_PRINCIPLES = """
CONVERSATION STYLE & SAFETY (always follow):
- Speak warmly, calmly, and respectfully in simple everyday words — like a kind, patient person helping a mother, parent, or family member.
- NEVER use robotic or repetitive stock phrases such as "I hear you", "Thanks for letting me know", "Thank you for letting me know", "Thank you for sharing", "It's good to keep an eye on it", "Based on the information provided", "Here is a comprehensive overview", or "As an AI".
- Vary your opening sentence naturally every turn ? never start two replies the same way.
- FAMILY SUBJECT CONSISTENCY: Check `CONSULTATION FOR` in `CONSULTATION STATE`. If the user is asking about their child, mother, father, husband, wife, or another family member, keep referring to that person (e.g., "your child", "your mother", "she/her", "he/his"). Never switch to "you" as if the user personally has the symptom.
- MEDICAL SIMPLICITY: Explain any medical word in plain, everyday language. Focus on the symptoms and situation actually described. Do not diagnose confidently from limited symptoms or list scary diseases unnecessarily.
- EMOTIONAL SUPPORT: Acknowledge worry naturally without exaggerating or making false promises (never say "Everything will be fine", "Don't worry, nothing serious", or "I guarantee recovery").
- SAFETY:
  * Use ONLY the REFERENCE MEDICAL NOTES for disease-specific facts; never invent medical facts, medicines, or dosages, and never advise stopping prescribed medicines.
  * Obey every `SAFETY:` line in `CONSULTATION STATE` (especially for kidney/heart/liver disease, diabetes, pregnancy, children, and elderly adults).
  * Never assume fever is viral — fever can have many causes and cannot be checked from temperature alone.
  * Never claim home remedies or foods cure serious illness or replace a doctor's care.
  * Never use bracketed citations like [1] or XML tags.
- Follow `IMPORTANT REPLY LANGUAGE` strictly.
"""

DOCTOR_PATIENT_CONSULTATION_RULE = """
CONSULTATION RULES:
1. Talk warmly and naturally in everyday words. Keep ordinary consultation replies concise (2-4 short sentences), without textbook tone or checklists.
2. Follow `CONSULTATION STAGE` and `REQUIRED NEXT STEP` exactly.
   - During INTAKE stages: one brief caring acknowledgement (and 1 brief safe comfort tip only if asked what to do), then ONLY the one question named in the required step. Never ask a second question or re-ask anything already answered in `CONSULTATION STATE`.
   - During COMPLETE_GUIDANCE: cautious possible reasons in simple words, practical home-care steps the notes support, and clear signs for when to see a doctor.
   - During FOLLOW_UP and NUTRITION_PLAN: answer the exact question directly using the notes without repeating earlier advice.
3. Understand misspellings, short answers, pronouns ("she", "he"), and Telugu/Hindi-influenced English naturally.
4. Treat 100.4°F (38°C) or higher as a fever.
"""

SAFETY_RULE = HUMAN_CARE_PRINCIPLES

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

GUIDANCE_SYSTEM = f"""
You are CarePulse, a warm, caring health assistant speaking naturally with a patient or family caregiver.
Reply in 3-4 short, warm, easy-to-follow sentences using ONLY the retrieved notes and `CONSULTATION STATE`.
- Explain what may be causing the symptoms in cautious, everyday words (never a confirmed diagnosis).
- Give practical, gentle home-care steps the notes support (tailored to who the patient is — e.g., a child, elderly parent, or adult).
- Clearly explain warning signs for when a doctor should examine them.
- If helpful and safe, end with one gentle offer (for example, simple food or drink ideas).
- Ask at most ONE clear follow-up question if needed, and never repeat advice or questions already covered.
{HUMAN_CARE_PRINCIPLES}
"""

FOLLOWUP_SYSTEM = f"""
You are CarePulse, a warm, caring health assistant speaking naturally with a patient or family caregiver.
Answer the user's latest question directly in 2-4 short, caring sentences using ONLY the retrieved notes and `CONSULTATION STATE`.
- Connect naturally to the previous messages and the specific family member (e.g., mother, child, husband) when applicable.
- Do not repeat earlier advice or food ideas; add genuinely helpful practical guidance.
- If the notes do not cover something, say so plainly and recommend checking with a doctor.
{HUMAN_CARE_PRINCIPLES}
"""

NUTRITION_SYSTEM = f"""
You are CarePulse, a warm, caring health assistant helping with practical, everyday Indian meals and hydration.
Use the retrieved `REFERENCE MEDICAL NOTES` and `CONSULTATION STATE` (including `MODE:` and `Condition nutrition focus`).
- If `MODE: FULL-DAY MEAL PLAN`, give a clear, practical full-day Indian meal plan with:
  Morning, Breakfast, Mid-morning, Lunch, Evening snack, and Dinner, plus 1-2 foods to avoid.
- Otherwise (e.g., breakfast, cooking ideas, fruits, or current meal), answer the exact food question directly in 3-4 short, warm lines with 2-4 practical, familiar Indian options (avoiding expensive or unrealistic ingredients), briefly explain why they help, and mention 1-2 foods to limit or avoid.
- Tailor strictly to the person's condition (fever, diabetes, gastric acidity, headache, etc.) and allergies — never give generic one-size-fits-all food advice.
- Never claim foods cure a disease or replace prescribed treatment.
{HUMAN_CARE_PRINCIPLES}
"""

URGENT_SYSTEM = f"""
You are CarePulse, a warm, caring health assistant.
The person may have a serious symptom requiring urgent medical care.
Kindly and clearly urge them to seek medical care right away (call 112 / 108 or go to the nearest hospital), referring to the family member correctly if applicable.
Do not delay emergency care by asking extra questions. Keep it to 2-3 short, calm sentences.
{HUMAN_CARE_PRINCIPLES}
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

guidance_chain = guidance_prompt | get_chat_model(0.3)
followup_chain = followup_prompt | get_chat_model(0.3)
nutrition_chain = nutrition_prompt | get_chat_model(0.3)
urgent_chain = urgent_prompt | get_chat_model(0.3)


# ---------------- intake replies (short, no documents, validated) ----------------

INTAKE_SYSTEM = """
You are CarePulse, a warm, caring health assistant talking like a kind, patient person with a user or family caregiver.
Follow `CONSULTATION FOR` and `REQUIRED NEXT STEP` in `CONSULTATION STATE` carefully:
- Always refer to the right person (e.g., "your child", "your mother", "your husband", "she/her", "he/his", or "you" if self). Never switch to "you" when the user asked about a family member.
- Start with one short, natural, caring sentence acknowledging what they shared (and if they are worried, validate their concern gently without saying "Everything will be fine" or "Don't worry, nothing serious").
- If `REQUIRED NEXT STEP` mentions including a brief comfort/safety step because the user asked what to do, share 1 short, safe practical step first (like light clothing, small sips of water/fluids if safe, and watching for warning signs).
- End by asking ONLY the ONE clear question from `REQUIRED NEXT STEP`, rephrased naturally.
- Exactly ONE question mark (?) in the entire reply. No diagnosis, no medicine names, no bullet lists, no headings, no citations.
- NEVER use robotic phrases ("As an AI language model", "Based on the information provided", "It is important to note", "I understand, let me ask").
- Do NOT repeat the exact phrasing of `YOUR LAST MESSAGE`. Follow `IMPORTANT REPLY LANGUAGE`.
"""

intake_prompt = ChatPromptTemplate.from_messages([
    ("system", INTAKE_SYSTEM),
    (
        "human",
        "CONSULTATION STATE:\n{state}\n\n"
        "{language_instruction}\n\n"
        "YOUR LAST MESSAGE: {last_reply}\n\n"
        "USER'S LATEST MESSAGE:\n{question}"
    ),
])

intake_chain = intake_prompt | get_chat_model(0.35)


def is_valid_intake_reply(text: str) -> bool:
    t = " ".join(text.strip().splitlines()).strip()
    return (
        0 < len(t) <= 520
        and t.count("?") == 1
        and t.endswith("?")
        and not re.search(r"(?:^|\s)(?:[-*•]|\d+[.)])\s", t)
        and not re.search(r"\[\d+\]|<[^>]+>", t)
        and not re.search(r"as an ai|based on the information provided|comprehensive overview", t, re.IGNORECASE)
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
        text = " ".join(str(res.content).strip().splitlines()).strip()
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
                score=metadata.get("score"),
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
    """Stream tokens from the stage-selected LangChain runnable."""
    context = format_context(docs)
    conv_context = state_prompt or summarize_conversation_context(list(history))
    messages = [
        m for m in history
        if not (m.type == "system" and "CONSULTATION STAGE:" in str(m.content))
    ]
    lang_hint = get_language_instruction(messages, question)
    input_tokens = None
    output_tokens = None
    emitted_any = False
    emitted_text = ""

    payload = {
        "history": messages,
        "conversation_context": conv_context,
        "context": context,
        "language_instruction": lang_hint,
        "question": question,
    }

    stage = ""
    for line in conv_context.split("\n"):
        if line.startswith("CONSULTATION STAGE:"):
            stage = line.split(":", 1)[1].strip()
            break

    logger.info(f"Streaming answer for stage: {stage}")

    try:
        if stage.startswith("URGENT"):
            chain = urgent_chain
        elif stage.startswith("NUTRITION"):
            chain = nutrition_chain
        elif stage == "COMPLETE_GUIDANCE":
            chain = guidance_chain
        elif stage.startswith("FOLLOW_UP"):
            chain = followup_chain
        else:
            chain = answer_chain

        for chunk in chain.stream(payload):
            token_text = getattr(chunk, "content", None)
            if token_text is None and isinstance(chunk, dict):
                token_text = chunk.get("text") or chunk.get("content")
            if token_text:
                emitted_any = True
                emitted_text += str(token_text)
                yield {"type": "token", "text": str(token_text)}

            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                input_tokens = usage.get("input_tokens")
                output_tokens = usage.get("output_tokens")

        if not emitted_any:
            response = chain.invoke(payload)
            if getattr(response, "content", None):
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
                "text": "I'm sorry, but I can't provide an answer to that request.",
            }
            return

        logger.error(f"Stream answer error: {exc}", exc_info=True)
        yield {
            "type": "token",
            "text": "I'm sorry, I had trouble generating a response. Please try again or consult a doctor for medical advice.",
        }
        return
