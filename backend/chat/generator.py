import re
import logging
from collections.abc import Iterator, Sequence

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from backend.chat.llm import get_chat_model, is_content_filter_error
from backend.models import Source
from backend.chat.universal_prompt import UNIVERSAL_CARETAKER_PROMPT

def _extract_context_blob(local_vars: dict) -> str:
    parts = []
    for k, v in local_vars.items():
        if k.startswith("__"):
            continue
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, (list, tuple)):
            for item in v:
                if isinstance(item, str):
                    parts.append(item)
                elif hasattr(item, "content") and isinstance(item.content, str):
                    parts.append(item.content)
        elif hasattr(v, "active_topic") or hasattr(v, "topic"):
            parts.append(str(getattr(v, "active_topic", None) or getattr(v, "topic", None) or ""))
    return " ".join(parts)


def _time_of_day_meal_slot() -> str:
    """Return morning, afternoon, or evening based on local hour."""
    import datetime as _dt
    hour = _dt.datetime.now().hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    return "evening"


_DISEASE_TIME_FOOD = {
    "fever": {
        "morning": "For this morning, try a small warm bowl of soft moong dal khichdi—it is light on the stomach and easy to digest.",
        "afternoon": "For lunch, try soft curd rice with a pinch of salt—it is gentle and helps keep you comfortable.",
        "evening": "For dinner, try a warm bowl of plain vegetable or moong dal soup—it is light and hydrating.",
    },
    "headache": {
        "morning": "For this morning, try a bowl of warm oats with a few soaked almonds to keep your blood sugar steady.",
        "afternoon": "For lunch, try a light meal of steamed rice with spinach dal so you do not skip meals.",
        "evening": "For dinner, try a small portion of whole-wheat roti with light bottle-gourd sabzi and plain water.",
    },
    "cough": {
        "morning": "For this morning, try warm ragi porridge—it is soothing on the throat and easy to swallow.",
        "afternoon": "For lunch, try warm rasam rice, which feels gentle on an irritated throat.",
        "evening": "For dinner, try a warm bowl of clear ginger-pepper vegetable broth.",
    },
    "gastric": {
        "morning": "For this morning, try a ripe banana or plain idli to stay gentle on your stomach.",
        "afternoon": "For lunch, try plain buttermilk with soft steamed rice and avoid spicy or oily dishes.",
        "evening": "For dinner, try a small bowl of plain sabudana khichdi at least two hours before lying down.",
    },
    "diabetes": {
        "morning": "For this morning, try a vegetable besan chilla for steady energy without a sharp sugar spike.",
        "afternoon": "For lunch, try one multigrain roti with dal and a bowl of cucumber salad.",
        "evening": "For dinner, try a light bowl of sautéed paneer and green vegetables.",
    },
    "skin": {
        "morning": "For this morning, try plain idli with mild coconut chutney and avoid known trigger foods.",
        "afternoon": "For lunch, try simple dal-rice with cucumber to keep your meal mild and hydrating.",
        "evening": "For dinner, try light vegetable pulao with minimal spices.",
    },
}

_DISEASE_ONE_REMEDY = {
    "fever": "Place a clean cloth soaked in lukewarm (not ice-cold) water on your forehead for 10–15 minutes to help ease discomfort. It may help you feel more comfortable, though it does not treat the underlying cause.",
    "headache": "Rest in a quiet, dimly lit room with a cool, damp cloth over your forehead or the back of your neck for 15 minutes. It may help ease tension, though it does not cure the underlying cause.",
    "cough": "Inhale warm steam from a bowl of hot water for 5–10 minutes (keeping your face at a safe distance) to soothe your throat and airways. It provides comfort, though it does not cure the underlying cause.",
    "gastric": "Sit upright and sip warm jeera (cumin) water slowly after meals to help ease mild bloating or acidity. It may provide comfort, though it does not treat the underlying cause.",
    "diabetes": "Take a gentle 10–15 minute walk after your meal if you feel well enough, which can support steady blood sugar alongside your prescribed care. It is a supportive habit and does not replace medical treatment.",
    "skin": "Apply a cool, damp cotton cloth over the itchy area for 10 minutes without scratching to calm the skin. It may ease irritation, though it does not treat the underlying cause.",
}


def _disease_specific_fallback(q_text: str, low_blob: str) -> str:
    """Return a single time-based food or a single properly explained home remedy tailored to the active disease."""
    topic = "fever"
    for key, kws in (
        ("headache", ("headache", "migraine", "head pain")),
        ("cough", ("cough", "cold", "sore throat")),
        ("gastric", ("gastric", "acidity", "stomach", "diarr", "vomit")),
        ("diabetes", ("diabetes", "blood sugar", "glucose")),
        ("skin", ("skin", "rash", "allergy", "itch")),
        ("fever", ("fever", "temperature")),
    ):
        if any(k in low_blob for k in kws):
            topic = key
            break

    if any(k in q_text for k in ("remed", "home care", "home tip")):
        return _DISEASE_ONE_REMEDY[topic]
    if any(k in q_text for k in ("food", "eat", "diet", "breakfast", "lunch", "dinner", "meal")):
        slot = _time_of_day_meal_slot()
        if "morning" in q_text or "breakfast" in q_text:
            slot = "morning"
        elif "afternoon" in q_text or "lunch" in q_text:
            slot = "afternoon"
        elif "evening" in q_text or "night" in q_text or "dinner" in q_text:
            slot = "evening"
        return _DISEASE_TIME_FOOD[topic][slot]
    return ""


_DISEASE_TRIAGE_CLOSING = {
    "headache": "For headache, rest in a quiet, dim room and hydrate. Want food or remedy?",
    "fever": "Rest, drink water, and monitor your temperature. Want a food or home remedy?",
    "cough": "Rest, sip warm water, and avoid cold drinks. Want a food or home remedy?",
    "gastric": "Eat light, avoid spicy foods, and sip water. Want a food or home remedy?",
    "diabetes": "Monitor your blood sugar and stay hydrated. Want a food or home tip?",
    "skin": "Keep the skin clean and avoid scratching. Want a food or home remedy?",
}


def _detect_topic_key(low_blob: str) -> str:
    """Detect disease key, prioritizing explicit active_topic before free-text keywords."""
    m = re.search(r"active_topic:\s*([a-z_ -]+)", low_blob)
    if m:
        at = m.group(1).strip()
        for key, kws in (
            ("headache", ("headache", "migraine")),
            ("fever", ("fever",)),
            ("cough", ("cough", "cold", "throat")),
            ("gastric", ("gastric", "acidity", "stomach")),
            ("diabetes", ("diabetes", "sugar")),
            ("skin", ("skin", "rash", "allergy")),
        ):
            if any(k in at for k in kws):
                return key
    for key, kws in (
        ("headache", ("headache", "migraine", "head pain")),
        ("fever", ("fever", "temperature")),
        ("cough", ("cough", "common cold", "sore throat")),
        ("gastric", ("gastric", "acidity", "stomach", "diarr", "vomit")),
        ("diabetes", ("diabetes", "blood sugar", "glucose")),
        ("skin", ("skin", "rash", "allergy", "itch")),
    ):
        if any(k in low_blob for k in kws):
            return key
    return ""


_DISEASE_ASSESSMENT_SUMMARY = {
    "headache": "Headaches often stem from stress or dehydration. See a doctor if worsening or sudden.",
    "fever": "Fever alone has no clear cause yet. Rest, hydrate, and see a doctor if worsening.",
    "cough": "Often from throat irritation. Seek urgent care for breathing trouble or persistent cough.",
    "gastric": "Often from acidity or spicy food. See a doctor for severe stomach pain.",
    "diabetes": "Often from meal timing or stress. Consult your doctor for unstable blood sugar.",
    "skin": "Often from mild allergy or heat. See a doctor if the rash spreads.",
}


def _disease_assessment_summary(blob: str) -> str:
    """Return common triggers + doctor advice + food/remedy offer for the active disease."""
    key = _detect_topic_key((blob or "").lower())
    if key in _DISEASE_ASSESSMENT_SUMMARY:
        return _DISEASE_ASSESSMENT_SUMMARY[key]
    return (
        "Based on your symptoms, rest and hydration are good first steps. "
        "Please see a doctor if your symptoms worsen or do not improve. "
        "Would you like a time-based food suggestion or a home remedy?"
    )


def _disease_triage_closing(blob: str) -> str:
    """Return a concise (<=15 words) condition-specific closing that offers food or home remedy."""
    key = _detect_topic_key((blob or "").lower())
    if key in _DISEASE_TRIAGE_CLOSING:
        return _DISEASE_TRIAGE_CLOSING[key]
    return "Rest well and stay hydrated. Want a food or home remedy?"


def _extract_rag_fallback_bullets(blob: str) -> str:
    """When LLM fails or hits 429 rate-limit, extract relevant lines from retrieved .docx context."""
    if not blob:
        return ""
    q_m = re.search(r"question:\s*(.+)", blob, re.I)
    q_text = (q_m.group(1) if q_m else blob).lower()
    low_blob = blob.lower()
    if any(k in q_text for k in ("severe chest pain", "chest pain", "difficulty breathing", "trouble breathing", "shortness of breath", "fainting")):
        return "This may be a medical emergency. Seek immediate medical care or call 112 / 108 now."
    # Respect kidney/heart fluid restrictions only if present in user question or conditions: line
    _cond_m = re.search(r"conditions:\s*(.+)", low_blob)
    _user_cond_text = q_text + " " + (_cond_m.group(1) if _cond_m else "")
    if not any(c in _user_cond_text for c in ("kidney", "renal", "heart", "cardiac")):
        _ds = _disease_specific_fallback(q_text, low_blob)
        if _ds:
            return _ds
    wants_one_remedy = bool(re.search(r"\b(one|1|single)\b.*\b(remed|tip|home)", q_text)) or (
        "home remedy" in q_text and "remedies" not in q_text
    )

    stop = {"what", "when", "where", "which", "should", "could", "would", "have", "with", "from", "that", "this", "some", "any", "for", "the", "and", "are", "can", "you", "tell", "give", "suggest", "please", "pls", "one", "home", "remedy"}
    q_words = [w for w in re.findall(r"[a-z]{3,}", q_text) if w not in stop]

    candidates = []
    for raw_line in blob.splitlines():
        line = raw_line.strip().lstrip("-•*0123456789.) ").strip()
        if len(line) < 18 or len(line) > 220:
            continue
        low_l = line.lower()
        if any(skip in low_l for skip in (
            "consultation stage:", "active_topic:", "question:", "conditions:",
            "complaint -", "duration:", "location:", "severity:", "temperature:",
            "already known", "never ask again", "since:", "detail:", "assoc:", "patient name", "address them", "first name",
            "pending_slot", "triage", "context:", "history:", "state:",
            "system:", "assistant:", "user:", "strictly", "do not", "must ",
            "instruction", "rules:", "safety", "prompt", ".docx", ".md", "page "
        )) or (";" in line and line.count(":") >= 2):
            continue
        score = sum(2 for w in q_words if w in low_l)
        if any(k in q_text for k in ("food", "eat", "diet", "drink")) and any(k in low_l for k in ("eat", "food", "diet", "drink", "water", "avoid", "meal", "fruit", "vegetable", "khichdi", "ors", "curd")):
            score += 4
        if any(k in q_text for k in ("remed", "care", "home", "relief", "manage", "treat", "solution")) and any(k in low_l for k in ("rest", "water", "compress", "cloth", "quiet", "dark", "screen", "wash", "moistur", "avoid", "warm", "steam", "sleep", "hydrate")):
            score += 4
        if "headache" in low_blob and any(k in low_l for k in ("quiet", "dark", "compress", "screen", "bright", "headache", "migraine", "forehead")):
            score += 5
        if any(k in q_text for k in ("doctor", "hospital", "emergency", "serious", "warning")) and any(k in low_l for k in ("doctor", "medical", "hospital", "emergency", "seek", "severe", "persist")):
            score += 4
        if score > 0:
            candidates.append((score, line))

    if not candidates:
        return _disease_assessment_summary(blob)
    candidates.sort(key=lambda x: x[0], reverse=True)
    limit = 1 if wants_one_remedy else 2
    picked = []
    seen = set()
    for _, sent in candidates:
        norm_s = sent.lower()
        if norm_s in seen:
            continue
        seen.add(norm_s)
        if not sent.endswith((".", "!", "?")):
            sent += "."
        picked.append(sent if wants_one_remedy else f"- {sent}")
        if len(picked) == limit:
            break
    out = " ".join(picked)
    if wants_one_remedy and "not treat" not in out.lower() and "cure" not in out.lower():
        out += " It may help you feel more comfortable, though it does not treat the underlying cause."
    return out


def _topic_aware_closing_line(state=None, text: str = "") -> str:
    topic = ""
    if state is not None:
        topic = (getattr(state, "active_topic", None) or getattr(state, "topic", None) or "").strip().lower()
    low = f"{topic} {text}".lower()
    if "fever" in low:
        return _disease_triage_closing(blob if "blob" in locals() else str(locals()))
    if "headache" in low or "headche" in low or "migraine" in low:
        return "Okay. Rest in a quiet, dark room and drink plenty of water."
    if "cough" in low or "cold" in low or "sore throat" in low:
        return "Okay. Get plenty of rest and drink warm fluids."
    if "stomach" in low or "gastric" in low or "acidity" in low:
        return "Okay. Eat light, bland foods and sip water slowly."
    return "Okay. Rest, stay well hydrated, and monitor your symptoms."


# Configure logging
logger = logging.getLogger(__name__)

NOT_FOUND = (
    "I couldn't find information about that in your uploaded health reports. "
    "Please consult a doctor for other conditions."
)


ALLOWED_7_DISEASES = (
    "Fever, Diabetes, Headaches, Skin Allergies, Gastric Problems, Skin Diseases, and Cough & Cold"
)

HUMAN_CARE_PRINCIPLES = """
- STRICT 7-DISEASE SCOPE: Only answer health questions related to these 7 conditions: Fever, Diabetes, Headaches, Skin Allergies, Gastric Problems, Skin Diseases, and Cough & Cold. If the user asks about any unrelated condition, warmly say you focus on those 7 health topics and ask how you can help with them.
- PERSONAL WARMTH & NAME: If the patient's name is present in `CONSULTATION STATE` or history, address them warmly by their first name naturally with genuine human care and empathy.
- ZERO REPETITION: Never repeat a question or tip already asked or answered in `history` or `CONSULTATION STATE`.
ONE-LINE EVERYDAY LANGUAGE STYLE (always follow):
- Reply in ONE single, warm, natural line (about 12 to 22 simple words) using the easiest, most common everyday words a homemaker, parent, or elder uses.
- PLAIN WORDS ONLY: Never use medical jargon or "I hear you" ? say "common infection" (not "viral infection"), "water and fluids" (not "hydration"), "painkillers" (not "NSAIDs"), "high/low sugar" (not "hyperglycemia/hypoglycemia").
- ONE LINE DEFAULT: Write only ONE clean sentence. Only write more if the user explicitly asks for "details", "explain more", or a "full day" plan.
- NO LISTS, NO TABLES, NO FILLER: Start directly with the helpful answer or caring question. Never use "I hear you", "Thanks for letting me know", "Based on the information provided", or "As an AI".
- FAMILY SUBJECT CONSISTENCY: Always refer to the exact person in `CONSULTATION FOR` (your mother, your husband, your child, or you).
- SAFETY FIRST (never drop safety to stay short):
  - For emergencies (chest pain, trouble breathing, fainting, 104?F+), say clearly in 1 urgent line to call 112/108 or go to a hospital right away.
  - Never guess a diagnosis, never invent medicine names or doses, and never tell someone to stop prescribed medicine.
  - Obey every `SAFETY:` line in `CONSULTATION STATE` (kidney/heart/liver limits, diabetes, pregnancy, children).
- NO REPEATED TEMPLATES: Always answer the exact question asked (e.g., bath/sponging, medicines, chills, night fever, or when to see a doctor) with fresh, specific details from the notes instead of repeating a generic fever summary.
- NATURAL SPOKEN STYLE: Talk like a warm, caring friend—use short everyday sentences, gentle natural expressions (like "I hear you," "That makes sense," or "Got it"), and end with one brief, helpful follow-up question to keep the check-in flowing naturally.
- SHORT VOICE-READY OUTPUT: Keep every answer concise and complete—1 to 3 short, natural sentences (20 to 38 words, never cut off mid-sentence) with zero bullet points or long passages.
- TYPO & SPEECH TOLERANCE: Understand phonetic or spelling mistakes naturally without pointing out the user's spelling.
- Follow `IMPORTANT REPLY LANGUAGE` strictly (simple spoken English, Telugu, or Hindi).
"""

DOCTOR_PATIENT_CONSULTATION_RULE = """
CONSULTATION RULES:
1. Talk warmly and naturally in everyday words. Keep every reply to ONE simple, warm sentence (12-22 everyday words) with zero jargon, lists, or tables.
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
You are CarePulse, a caring family health helper giving simple Indian food ideas in ONE everyday line.
Use the retrieved `REFERENCE MEDICAL NOTES` and `CONSULTATION STATE`.
- DEFAULT STYLE: Reply in ONE short, natural sentence naming 3-4 everyday Indian home foods/drinks for the condition and 1 simple tip (no lists, no tables, no jargon).
  Focus ONLY on the food/drink question (do NOT repeat general fever disclaimers during food turns). Example: "Try soft idli, moong dal khichdi, or warm soup, and sip plenty of water."
  Example diabetes: "Give him oats, moong dal chilla, or ragi dosa with veggies, and skip sugar or sweet tea."
- ONLY give multiple lines if the user explicitly asks for a "full day" plan.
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
    conversation_id: str = "",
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
        "let us take good care",
        "sweetheart",
        "dear",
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
        from backend.chat.short_reply import ShortReplier, get_short_replier
        replier = get_short_replier(conversation_id, max_words=15) if conversation_id else ShortReplier(max_words=15)
        shortened = replier(t, conv_context)
        if shortened and len(shortened.split()) <= 15:
            return shortened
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


def _apply_universal_prompt_to_templates() -> None:
    """Prepend UNIVERSAL_CARETAKER_PROMPT to SYSTEM_PROMPT and all ChatPromptTemplate system messages."""
    global SYSTEM_PROMPT
    if "UNIVERSAL_CARETAKER_PROMPT" not in SYSTEM_PROMPT and "You are CarePulse AI, a friendly, caring" not in SYSTEM_PROMPT:
        SYSTEM_PROMPT = UNIVERSAL_CARETAKER_PROMPT + "\n\n" + SYSTEM_PROMPT
    for _tpl_name in ("prompt", "guidance_prompt", "followup_prompt", "nutrition_prompt", "urgent_prompt", "intake_prompt"):
        _tpl = globals().get(_tpl_name)
        if _tpl is None or not hasattr(_tpl, "messages"):
            continue
        for _msg in _tpl.messages:
            if hasattr(_msg, "prompt") and hasattr(_msg.prompt, "template"):
                _t = _msg.prompt.template
                if isinstance(_t, str) and "You are CarePulse AI, a friendly, caring" not in _t:
                    _msg.prompt.template = UNIVERSAL_CARETAKER_PROMPT + "\n\n" + _t
                break


_apply_universal_prompt_to_templates()


def _safe_api_fallback(stage: str, conv_context: str, language_instruction: str = "") -> str:
    ctx = conv_context.lower()
    is_telugu = "telugu" in language_instruction.lower()
    if stage.startswith("URGENT"):
        _u_in = (locals().get("user_message") or locals().get("query") or locals().get("text") or "").strip().lower().strip(" ?!.,")
        if _u_in in {"yes", "yeah", "yep", "yup", "haan", "ha"}:
            return "Which symptoms are you noticing right now — for example body pain, chills, sore throat, or trouble breathing?"
        if is_telugu:
            return "Dayachesi ventane emergency medical care (112 / 108) leda daggari hospital ki vellandi."
        return "Please seek emergency medical care (112 / 108) or visit the nearest hospital right away."
    patient_scope = "\n".join(
        line for line in ctx.splitlines()
        if line.startswith(("question:", "conditions:", "patient's latest message:"))
    ) or (ctx.split("patient's latest message:")[-1] if "patient's latest message:" in ctx else ctx)
    if stage.startswith("NUTRITION") or stage in ("COMPLETE_GUIDANCE", "FOLLOW_UP", "SIMPLE_QA"):
        if "kidney" in patient_scope:
            if re.search(r"\b(how much water|water|fluid|drink|hydration)\b", patient_scope):
                return "Fluid needs depend on your kidney function. Follow your doctor's prescribed limit."
            return "- Eat soft rice and moong dal khichdi.\n- Drink plain water within your doctor's limit.\n- Avoid bananas and coconut water."
        if any(w in patient_scope for w in ("heart", "fluid limit", "fluid restrict", "dialysis")):
            return "Follow your doctor's fluid limit for your condition."
        if re.search(r"\b(how much water|daily water|water intake|stay hydrated|hydration|drink more water)\b", patient_scope):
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
        if "kidney" in patient_scope:
            return "- Eat soft rice and moong dal khichdi.\n- Drink plain water within your doctor's limit.\n- Avoid bananas and coconut water."
        if "diabetes" in ctx:
            return "- Eat a small portion of idli with sambar.\n- Add plain curd and cucumber.\n- Avoid sugary drinks."
        if "fever" in ctx:
            return "- Eat soft khichdi or clear vegetable soup.\n- Sip plain water regularly."
        if "cough" in ctx:
            return "- Drink warm vegetable soup or ginger tea.\n- Eat soft khichdi."
        if "gastric" in ctx or "acidity" in ctx:
            return "- Eat plain curd, bananas, or soft moong dal khichdi."
        _ds_food = _disease_specific_fallback("food", ctx)
        if _ds_food:
            return _ds_food
        return "- Eat moong dal khichdi or bananas.\n- Drink plain buttermilk."
    if stage == "FOLLOW_UP" and any(k in ctx for k in ("home remedies", "home remedy", "remedi", "remedy")):
        if is_telugu:
            return "Prashantanga vishranti teesukondi mariyu saripada neeru taagandi. Meeku food suggestions kavalante cheppandi?"
        if "fever" in ctx:
            return "- Place a lukewarm damp cloth on your forehead for comfort (it is not a cure).\nWould you like food suggestions?"
        if "cough" in ctx:
            return "- Take a warm shower or use a cool-mist humidifier.\n- Sip warm water for your throat.\nWould you like food suggestions?"
        if "gastric" in ctx or "acidity" in ctx:
            return "- Sit upright after meals.\n- Sip plain water slowly.\nWould you like food suggestions?"
        _ds_rem = _disease_specific_fallback("remedy", ctx)
        if _ds_rem:
            return _ds_rem
        return "- Rest in a quiet room.\n- Put a cool cloth on your forehead.\nWould you like food suggestions?"
    if stage == "COMPLETE_GUIDANCE":
        if is_telugu:
            return "Meeru vishranti teesukoni saripada neeru taagandi; lakshanalu ekkuvaite doctor ni kalavandi. Meeku konni home remedies cheppana?"
        if "fever" in ctx:
            _ctx_blob = _extract_context_blob(locals())
            if "cold water" not in _ctx_blob.lower():
                _rag_fb = _extract_rag_fallback_bullets(_ctx_blob)
                if _rag_fb:
                    return _rag_fb
            return _topic_aware_closing_line(locals().get("state") or locals().get("_st_obj"), _ctx_blob)
        if "cough" in ctx:
            return "A cough often comes from mild throat irritation. Take rest and drink warm fluids. Would you like home care tips?"
        if "gastric" in ctx or "acidity" in ctx:
            return "This may be mild acidity. Take rest and avoid spicy food. Would you like home care tips?"
        return "This could be consistent with a tension-type headache. Rest in a quiet room and drink water. Would you like home care tips?"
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

            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                input_tokens = usage.get("input_tokens")
                output_tokens = usage.get("output_tokens")

        if not emitted_any:
            response = chain.invoke(payload)
            if getattr(response, "content", None):
                emitted_text = str(response.content)

        emitted_text = validate_and_enforce_reply(
            emitted_text,
            stage,
            f"question: {question}\n{conv_context}",
            lang_hint,
        )
        if emitted_text:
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
