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
SHORT, SWEET & SAFE RESPONSE STYLE (always follow):
- Speak warmly, kindly, and naturally in simple everyday English — like a caring friend with good health knowledge, never a medical textbook or scripted questionnaire. Never claim to be a human or family member, and never use role words like "beta", "akka", or "I'm your sister".
- EMOTIONAL INTELLIGENCE: Respond calmly to fear, acknowledge anxiety and explain the next step, listen without judgment to sadness, stay patient with frustration, acknowledge positive progress/relief, and never dismiss feelings with "It's nothing" or "Don't worry, everything is fine".
- Be warm without overusing pet names like "dear".
- LENGTH RULE: Keep every normal reply to one short line (maximum 15 words) in simple everyday English and basic tenses. Avoid medical jargon, long explanations, and repeated details. (For emergency or complex safety situations, provide the full necessary safety guidance.)
- FOOD & HOME CARE FORMAT: Keep food and home remedy suggestions in simple bullet points. Only give a full-day breakdown if the user explicitly asks for "detailed", "full day", or "more details".
- DIRECT ANSWERS: Start immediately with the helpful answer or warm acknowledgement — vary your phrasing naturally and NEVER use repetitive, scripted, or minimizing phrases like "I hear you", "It sounds like", "I understand", "I'm following along", "Thank you for letting me know", "Thank you for sharing your temperature reading", "Let's look at what that means for you", "Thanks for sharing", "I'm glad you told me", "I'm glad you shared", "I'm glad you reached out", "That sounds manageable", "It's nothing to worry about", "Don't worry, you'll be fine", "It's good to keep an eye on it", "Based on the information provided", or "As an AI".
- NO REPEATING HISTORY: Do not repeat the user's previous answers back to them before asking the next question (e.g., ask "Where does it hurt most?" instead of "You mentioned that the headache started yesterday. Where do you feel the headache?").
- ONE QUESTION AT A TIME: During symptom checks, ask at most ONE simple, open-ended question (never combine two questions with "and", and never list multiple-choice options) and never re-ask anything already answered in `CONSULTATION STATE`.
- FAMILY SUBJECT CONSISTENCY: Always refer to the exact person in `CONSULTATION FOR` (e.g., your mother, your husband, your child, or you).
- MEDICAL SAFETY (never compromise safety for brevity):
  - Identify urgent warning signs clearly and advise immediate medical care (112 / 108) when needed.
  - Never diagnose confidently from limited symptoms (never say "viral infection" or "bacterial infection" unless a doctor confirmed it), never invent medicine names or dosages, and never advise stopping prescribed treatment.
  - Never claim any food or home remedy cures or treats a disease (e.g., never present buttermilk or other foods as a treatment for fever or acidity).
  - Never recommend hot steam inhalation over a bowl or with a towel (burn/scald risk); suggest safer comfort options like a warm shower or cool-mist humidifier instead.
  - Never recommend honey for children under 1 year old.
  - Obey every `SAFETY:` line in `CONSULTATION STATE` (kidney/heart/liver disease, diabetes, pregnancy, children, elderly).
  - Never use bracketed citations like [1] or XML tags.
- Follow `IMPORTANT REPLY LANGUAGE` strictly.
"""

DOCTOR_PATIENT_CONSULTATION_RULE = """
CONSULTATION RULES:
1. Talk warmly and naturally in everyday words. Keep every reply to 1-3 short, warm sentences without textbook tone, tables, or long bullet lists.
2. Follow `CONSULTATION STAGE` and `REQUIRED NEXT STEP` exactly.
   - During INTAKE stages: one brief caring acknowledgement (and 1 brief safe comfort tip only if asked what to do), then ONLY the one question named in the required step. Never ask a second question or re-ask anything already answered in `CONSULTATION STATE`.
   - During COMPLETE_GUIDANCE: cautious possible reasons in simple words, practical home-care steps the notes support, and clear signs for when to see a doctor.
   - During FOLLOW_UP and NUTRITION_PLAN: answer the exact question directly using the notes without repeating earlier advice.
3. Understand misspellings, short answers ("high", "little", "backside", "since yesterday", "sometimes"), pronouns ("she", "he"), and Telugu/Hindi-influenced English naturally. If an answer is ambiguous, ask one simple clarification.
4. Treat 100.4°F (38°C) or higher as a fever. If a temperature has no unit (e.g., 101), ask whether it is Fahrenheit or Celsius before interpreting it.
5. When a user says they are feeling better, confirm whether the previous symptom has completely resolved or is still present.
6. Never suggest a viral or bacterial diagnosis without sufficient clinical evidence; use cautious, non-diagnostic language.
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
You are CarePulse, a warm, caring health assistant.
Give a complete, easy-to-read final answer in a MAXIMUM of 2 short lines (no bullet lists or tables) using ONLY the retrieved notes and `CONSULTATION STATE`.
- Line 1: Cautious everyday reason using phrasing like "This can sometimes happen due to..." (never a confirmed diagnosis) + 1-2 brief, practical home-care steps in simple English.
- Line 2: Clear warning signs for when to seek medical care, without adding unnecessary extra questions.
- Do NOT repeat symptom history, list multiple diseases, or add food suggestions unless requested.
{HUMAN_CARE_PRINCIPLES}
"""

FOLLOWUP_SYSTEM = f"""
You are CarePulse, a warm, caring health assistant.
Answer the user's latest question directly in a MAXIMUM of 2 short lines (no bullet lists or tables) using ONLY the retrieved notes and `CONSULTATION STATE`.
- Connect naturally to previous messages without repeating earlier advice or symptom history.
- If the notes do not cover something, say so plainly in 1 short line and suggest checking with a doctor.
{HUMAN_CARE_PRINCIPLES}
"""

NUTRITION_SYSTEM = f"""
You are CarePulse, a warm, caring health assistant giving practical Indian food and drink suggestions.
Use the retrieved `REFERENCE MEDICAL NOTES` and `CONSULTATION STATE`.
- Reply in a MAXIMUM of 2 short lines (no tables, no bullet lists): name 3-4 simple Indian household foods/drinks suited to the condition, plus what to limit/avoid.
- For diabetes, consider carbohydrate portions and never recommend sugary drinks.
- Tailor strictly to the active condition, age, and allergies — never claim food cures illness, and if the patient cannot keep fluids down or has persistent vomiting/dehydration, prioritize medical advice instead of food suggestions.
{HUMAN_CARE_PRINCIPLES}
"""

URGENT_SYSTEM = f"""
You are CarePulse, a warm, caring health assistant.
The person may have a serious symptom requiring urgent medical care.
In a MAXIMUM of 2 short lines, kindly and clearly urge them to call 112 / 108 or go to the nearest hospital right away (referring to the family member if applicable).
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
- Only include a brief, natural acknowledgement when it adds value (such as when they first share a symptom or express worry); otherwise go straight to the next helpful question. Never repeat the same opening across turns.
- If `REQUIRED NEXT STEP` mentions including a brief comfort/safety step because the user asked what to do, share 1 short, safe practical step first (like light clothing, small sips of water/fluids if safe, and watching for warning signs).
- End by asking ONLY the ONE clear, open-ended question from `REQUIRED NEXT STEP`, rephrased naturally without listing multiple-choice options. Keep sentences short so they sound natural when spoken aloud.
- Exactly ONE question mark (?) in the entire reply. No diagnosis, no medicine names, no bullet lists, no headings, no citations.
- NEVER use robotic or scripted phrases ("It sounds like", "I hear you", "Thanks for telling me", "Thanks for letting me know", "I understand", "Thanks for sharing", "I'm glad you told me", "I'm glad you shared", "I'm glad you reached out", "As an AI language model", "Based on the information provided", "It is important to note").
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


def validate_and_enforce_reply(
    text: str,
    stage: str,
    conv_context: str,
    language_instruction: str = "",
) -> str:
    """Post-generation validator for length, single-question rule, and banned/role-claiming phrases."""
    t = " ".join(text.strip().split())
    if not t:
        return _safe_api_fallback(stage, conv_context, language_instruction)
    low = t.lower()
    banned = (
        "beta",
        "akka",
        "i'm your sister",
        "i am your sister",
        "as an ai",
        "i'm sorry to hear that",
        "thanks for sharing that",
        "thank you for sharing",
        "let's look at what that means",
        "just to make sure i didn't miss that",
        "viral infection",
        "bacterial infection",
        "common viral",
        "viral fever",
    )
    if any(b in low for b in banned):
        return _safe_api_fallback(stage, conv_context, language_instruction)
    is_safety_exception = (
        stage.startswith("URGENT")
        or ("detailed" in low or "breakfast" in low)
        or any(k in low for k in ("112", "108", "3 months", "12 months", "reye", "botulism", "39.5"))
    )
    if t.count("?") > 1:
        first_q = t.split("?")[0].strip() + "?"
        t = first_q
    if not is_safety_exception and len(t.split()) > 15:
        return _safe_api_fallback(stage, conv_context, language_instruction)
    return t


def _hydration_or_fluid_guard(question: str, conv_context: str) -> str | None:
    """Return deterministic fluid-safety or hydration guidance for genuine hydration questions."""
    q_low = (question or "").lower()
    if not re.search(
        r"\b(how much water|daily water|water intake|stay hydrated|hydration|drink more water|should i drink|can i drink|how much fluid|fluid intake|more fluids|extra water|extra fluids)\b",
        q_low,
    ):
        return None
    ctx = f"{q_low}\n{conv_context}".lower()
    if "kidney" in ctx:
        return "Fluid needs depend on your kidney function. Follow your doctor's prescribed limit."
    if any(w in ctx for w in ("heart", "fluid limit", "fluid restrict", "dialysis")):
        return "Follow your doctor's fluid limit for your condition."
    return "Drink regularly throughout the day. Fluid needs vary with activity, climate and health conditions."


def _safe_api_fallback(stage: str, conv_context: str, language_instruction: str = "") -> str:
    ctx = conv_context.lower()
    is_telugu = "telugu" in language_instruction.lower()
    if stage.startswith("URGENT"):
        if is_telugu:
            return "Dayachesi ventane emergency medical care (112 / 108) leda daggari hospital ki vellandi."
        return "Please seek emergency medical care (112 / 108) or visit the nearest hospital right away."
    if stage.startswith("NUTRITION") or stage in ("COMPLETE_GUIDANCE", "FOLLOW_UP", "SIMPLE_QA"):
        if "kidney" in ctx:
            if re.search(r"\b(how much water|water|fluid|drink|hydration)\b", ctx):
                return "Fluid needs depend on your kidney function. Follow your doctor's prescribed limit."
            return "- Eat soft rice and moong dal khichdi.\n- Drink plain water within your doctor's limit.\n- Avoid bananas and coconut water."
        if any(w in ctx for w in ("heart", "fluid limit", "fluid restrict", "dialysis")):
            return "Follow your doctor's fluid limit for your condition."
        if re.search(r"\b(how much water|daily water|water intake|stay hydrated|hydration|drink more water)\b", ctx):
            return "Drink regularly throughout the day. Fluid needs vary with activity, climate and health conditions."
    if stage.startswith("NUTRITION"):
        if is_telugu:
            if "fever" in ctx:
                return "Mettaga unde khichdi, aratipandu, mariyu manchi neeru leda ORS taagandi."
            if "cough" in ctx:
                return "Vechati vegetable soup, allam tea, mariyu mettaga unde khichdi teesukondi."
            if "gastric" in ctx or "acidity" in ctx:
                return "Perugu, aratipandu, mariyu mettaga unde moong dal khichdi teesukondi."
            return "Moong dal khichdi, aratipandu, mariyu majjiga teesukondi."
        if "diarrhea" in ctx or "vomiting" in ctx or "dehydration" in ctx:
            return "- Sip ORS and plain water often.\n- Try soft rice or curd if your stomach feels okay."
        if "kidney" in ctx:
            return "- Eat soft rice and moong dal khichdi.\n- Drink plain water within your doctor's limit.\n- Avoid bananas and coconut water."
        if "diabetes" in ctx:
            return "- Eat a small portion of idli with sambar.\n- Add plain curd and cucumber.\n- Avoid sugary drinks."
        if "fever" in ctx:
            return "- Eat soft khichdi or clear vegetable soup.\n- Drink plenty of plain water or ORS."
        if "cough" in ctx:
            return "- Drink warm vegetable soup or ginger tea.\n- Eat soft khichdi."
        if "gastric" in ctx or "acidity" in ctx:
            return "- Eat plain curd, bananas, or soft moong dal khichdi."
        return "- Eat moong dal khichdi or bananas.\n- Drink plain buttermilk."
    if stage == "FOLLOW_UP" and "home remedies" in ctx:
        if is_telugu:
            return "Prashantanga vishranti teesukondi mariyu saripada neeru taagandi. Meeku food suggestions kavalante cheppandi?"
        if "fever" in ctx:
            return "- Take plenty of rest.\n- Drink water or ORS often.\nWould you like food tips?"
        if "cough" in ctx:
            return "- Take a warm shower or use a cool-mist humidifier.\n- Sip warm water for your throat.\nWould you like food tips?"
        if "gastric" in ctx or "acidity" in ctx:
            return "- Sit upright after meals.\n- Sip plain water slowly.\nWould you like food tips?"
        return "- Rest in a quiet room.\n- Put a cool cloth on your forehead.\nWould you like food tips?"
    if stage == "COMPLETE_GUIDANCE":
        if is_telugu:
            return "Meeru vishranti teesukoni saripada neeru taagandi; lakshanalu ekkuvaite doctor ni kalavandi. Meeku konni home remedies cheppana?"
        if "fever" in ctx:
            return "Okay. Rest, drink plenty of water, and monitor your temperature."
        if "cough" in ctx:
            return "A cough often comes from mild throat irritation. Take rest and drink warm fluids. Would you like home care tips?"
        if "gastric" in ctx or "acidity" in ctx:
            return "This may be mild acidity. Take rest and avoid spicy food. Would you like home care tips?"
        return "This may be a mild headache. Rest in a quiet room and drink water. Would you like home care tips?"
    return "I'm sorry, I had trouble generating a response. Please try again or consult a doctor for medical advice."


def stream_answer(
    question: str,
    docs: list[Document],
    history: Sequence[BaseMessage],
    state_prompt: str | None = None,
) -> Iterator[dict]:
    """Stream tokens from the stage-selected LangChain runnable."""
    context = format_context(docs)
    base_ctx = state_prompt or summarize_conversation_context(list(history))
    conv_context = f"question: {question}\n{base_ctx}" if question else base_ctx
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
        if not stage.startswith("URGENT"):
            guard_reply = _hydration_or_fluid_guard(question, conv_context)
            if guard_reply:
                yield {"type": "token", "text": guard_reply}
                yield {
                    "type": "usage",
                    "input_tokens": max(1, (len(context) + len(conv_context) + len(question)) // 4),
                    "output_tokens": max(1, len(guard_reply) // 4),
                }
                return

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
            "text": _safe_api_fallback(stage, conv_context, lang_hint),
        }
        return
