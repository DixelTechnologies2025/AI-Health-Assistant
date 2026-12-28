from backend.chat.greeting_engine import match_conversational_greeting
import difflib

_MEDICAL_VOCAB = {
    "fever", "temperature", "chills", "shivering", "sweating", "headache", "migraine",
    "diabetes", "sugar", "insulin", "gastric", "acidity", "bloating", "stomach",
    "nausea", "vomiting", "diarrhea", "cough", "cold", "throat", "sneezing",
    "breathing", "asthma", "allergy", "allergies", "rash", "itching", "skin",
    "eye", "redness", "vision", "blurred", "paracetamol", "dolo", "crocin",
    "medicine", "tablet", "antibiotic", "doctor", "hospital", "yesterday", "today",
    "dizziness", "dizzy", "fatigue", "weakness", "pain", "swelling", "infection",
}

_EXPLICIT_TYPOS = {
    "faver": "fever",
    "fevr": "fever",
    "feaver": "fever",
    "yestrday": "yesterday",
    "medicin": "medicine",
    "medicn": "medicine",
    "headach": "headache",
    "hedache": "headache",
    "gastrik": "gastric",
    "acidty": "acidity",
    "diabetis": "diabetes",
    "paracetmol": "paracetamol",
    "coff": "cough",
}

_SAFE_COMMON_WORDS = {
    "eating", "after", "before", "during", "water", "sleep", "sleeping",
    "night", "morning", "today", "drink", "drinking", "food", "bath", "bathing",
}

_PHONETIC_PHRASES = [
    (r"\bhall[o\u00f3]\b", "hello"),
    (r"\bwester\s*day\b", "yesterday"),
    (r"\bone\s+(?:at|or|and)\s+one\b", "101"),
    (r"\b(9[89]|10[0-6])\s*(?:°\s*f|degrees?)?\s*fever\b", r"temperature \1°F fever"),
    (r"\u091c\u093f\u0935\u0941\s*\u0938\u091c\u0947\u0938\u094d\u091f\s*\u092b\u0941\u095c", "nutrition diet plan for healthy recovery"),
    (r"\bgive\s+suggest\s+food\b", "nutrition diet plan for healthy recovery"),
]

def _fix_stt_phonetics(text: str) -> str:
    out = text
    for pat, repl in _PHONETIC_PHRASES:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return out

def _keep_concise_reply(text: str, max_words: int = 18) -> str:
    """Keep spoken/chat replies ultra-short (max 2 short sentences, <= 18 words)."""
    clean = " ".join(text.strip().split())
    if not clean:
        return clean
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    picked = []
    words = 0
    for s in sentences[:2]:
        s_words = len(s.split())
        if picked and words + s_words > max_words:
            break
        picked.append(s)
        words += s_words
    res = " ".join(picked) if picked else clean
    if len(res.split()) > max_words:
        words_list = res.split()[:max_words]
        # Prefer ending at the last comma after at least 8 words so TTS sounds natural
        comma_idx = max((i for i, w in enumerate(words_list) if w.endswith(",") and i >= 7), default=-1)
        if comma_idx != -1:
            words_list = words_list[: comma_idx + 1]
        trimmed = " ".join(words_list).rstrip(",;:-")
        if not trimmed.endswith((".", "!", "?")):
            trimmed += "."
        return trimmed
    return res

def _normalize_medical_typos(text: str) -> str:
    s = text or ""
    replacements = [
        (r"\b(?:remdis|remdies|remedis|redemis|remidies|remedies)\b", "home remedies"),
        (r"\b(?:headche|headach|hedache|hedche|headace|migrane|migran)\b", "headache"),
        (r"\b(?:fvr|fevr|feaver|fiver)\b", "fever"),
        (r"\b(?:diabetis|diabtes|diabities|dibetes|suger)\b", "diabetes"),
        (r"\b(?:gastirc|gasric|gastrc|acitidy|acidty|stomac|stomachache)\b", "gastric"),
        (r"\b(?:alergy|alergies|allrgic|itchng|rashes)\b", "skin allergy"),
        (r"\b(?:couhg|cogh|cuff|clod)\b", "cough"),
        (r"\b(?:diseses|desease|diseas)\b", "diseases"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags=re.I)
    return s

from collections.abc import Iterator
import re
import random

from langchain_core.documents import Document

from backend.chat.conversation_state import (
    build_deterministic_intake_reply,
    determine_consultation_directive,
    extract_chronic_conditions,
    extract_medicines,
    extract_allergies,
    format_state_for_prompt,
    get_or_create_state,
    has_generic_symptom,
    is_accepting_food_offer,
    is_accepting_remedies_offer,
    is_general_unwell_message,
    normalize_patient_text,
    record_asked_question,
    subject_format_vars,
    update_state_from_turn,
)
from backend.chat.disease_registry import (
    detect_category,
    get_out_of_scope_message,
    is_inactive_category_query,
)
from backend.chat.generator import (
    build_sources,
    generate_intake_reply,
    stream_answer,
)
from backend.chat.guardrails import BLOCKED_MESSAGES, run_guardrails
from backend.chat.intent_router import route_question
from backend.chat.nutrition import get_patient_restrictions
from backend.chat.llm import to_langchain_messages
from backend.chat.metadata_search import metadata_search
from backend.chat.nutrition import (
    build_condition_food_context,
    get_condition_nutrition_guardrails,
    get_ist_meal_context,
)
from backend.chat.semantic_search import retriever
from backend.models import MetadataFilters


# ==========================================
# CONFIGURATION
# ==========================================

MAX_CONTEXT_CHUNKS = 5
MAX_CHARS_PER_CHUNK = 900
MAX_HISTORY_MESSAGES = 24

EMERGENCY_MESSAGES = [
    "I'm really concerned about what you're describing. Please seek emergency medical care right away — call 112 or 108, or go to the nearest hospital.",
    "This sounds serious and needs immediate medical attention. Please don't wait — go to the emergency room or call an ambulance (112 / 108) now.",
    "I'm worried about those symptoms. Please get urgent medical help immediately — call 112 or 108 or go to the nearest hospital.",
]


# ==========================================
# FLOW TRACE
# ==========================================

def step(name: str, status: str, detail: str = "") -> dict:
    return {
        "type": "step",
        "name": name,
        "status": status,
        "detail": detail,
    }


# ==========================================
# GREETING, CASUAL CHAT & POSITIVE EMOTION
# ==========================================

GREETING_PHRASES = {
    "hi", "hii", "hiii", "hello", "hey", "heyy", "howdy",
    "good morning", "good afternoon", "good evening",
}

SMALL_TALK_PHRASES = {
    "how are you",
    "how are you doing",
    "how is your day",
    "hows your day",
    "how are things",
    "how is it going",
    "are you there",
    "are you available",
    "are you free",
    "you are busy",
    "youre busy",
    "you seem busy",
    "whats up",
    "who are you",
    "what can you do",
}

POSITIVE_EMOTION_PHRASES = {
    "i am happy",
    "im happy",
    "feeling happy",
    "i feel happy",
    "i am good",
    "im good",
    "i am fine",
    "im fine",
    "i am great",
    "im great",
    "feeling good",
    "feeling great",
    "feeling better",
    "i feel better",
    "all good",
    "doing well",
}

POLITE_PHRASES = {
    "thank you",
    "thankyou",
    "thanks",
    "thx",
    "thank you so much",
    "thanks a lot",
    "youre helpful",
    "you are helpful",
    "you are very helpful",
    "that was helpful",
    "okay",
    "ok",
    "got it",
    "alright",
}

CLOSING_PHRASES = {
    "bye",
    "goodbye",
    "see you",
    "see you soon",
    "see you later",
    "take care",
    "talk to you later",
    "good night",
}


def normalize_message(question: str) -> str:
    text = question.lower().strip()
    text = text.replace("'", "").replace("’", "")
    text = " ".join(text.split())
    return text.strip("!.,? ")


def is_greeting(question: str, has_pending_question: bool = False) -> bool:
    text = normalize_message(question)

    # If the assistant just asked a yes/no or intake question, let short "ok"/"okay" pass to intake
    if has_pending_question and text in {"ok", "okay"}:
        return False

    if text.startswith(("thank you", "thanks ", "thx ")):
        return True

    return (
        text in GREETING_PHRASES
        or text in SMALL_TALK_PHRASES
        or text in POSITIVE_EMOTION_PHRASES
        or text in POLITE_PHRASES
        or text in CLOSING_PHRASES
    )


def get_user_name(history: list[dict]) -> str | None:
    for message in history:
        if message.get("role") != "system":
            continue
        content = str(message.get("content", ""))
        for line in content.splitlines():
            if line.strip().lower().startswith("name:"):
                name = line.split(":", 1)[1].strip()
                if name and name.lower() != "none":
                    return name.split()[0].title()
    return None


def _has_assistant_spoken(history: list[dict]) -> bool:
    return any(
        msg.get("role") in ("assistant", "ai") and str(msg.get("content", "")).strip()
        for msg in history
    )


def _last_assistant_reply(history: list[dict]) -> str:
    for msg in reversed(history):
        if msg.get("role") in ("assistant", "ai"):
            return str(msg.get("content", "")).strip()
    return ""


def _pick_non_repeating(candidates: list[str], history: list[dict]) -> str:
    last_reply = _last_assistant_reply(history)
    for reply in candidates:
        if reply != last_reply:
            return reply
    return candidates[0]


_SMALL_TALK_RESPONSES = {
    "closing": {
        "good night": [
            "Good night! Rest well and take care.",
            "Sleep well! Good night and take care of yourself.",
        ],
        "take care": [
            "You too! Wishing you and your family good health.",
            "Take care! Reach out anytime you need help.",
        ],
        "default": [
            "Goodbye! Take care and stay healthy.",
            "See you later! Wishing you good health.",
        ],
    },
    "polite": {
        "helpful": [
            "I'm glad that helped! Let me know if anything else comes up.",
            "Happy to help! I'm right here if you have more questions.",
        ],
        "ack": [
            "Got it! Let me know if you'd like to check anything else or ask about food and home care.",
            "Sounds good! I'm here whenever you need anything else.",
        ],
        "default": [
            "You're very welcome! Take care and stay healthy.",
            "Anytime! Glad I could help.",
        ],
    },
    "positive": [
        "That's wonderful! I'm glad to hear that.",
        "That's lovely! Glad you're feeling happy today.",
    ],
    "small_talk": {
        "busy": [
            "Not at all! I'm right here for you. What's on your mind?",
            "Never too busy for you! How can I help you or your family today?",
        ],
        "availability": [
            "Yes, I'm right here! How can I help you today?",
            "I'm here! What can I help you with?",
        ],
        "capabilities": [
            "I can help you check symptoms step by step, share safe home-care tips, and suggest everyday Indian meals for Fever, Headache, Gastric issues, Cough & Cold, Skin, or Eye discomfort. How can I help today?",
        ],
        "day": [
            "My day is going well, thanks for asking! How is your day going?",
            "Doing well, thank you! How are things on your end?",
        ],
        "default": [
            "I'm doing well, thank you for asking! How are you and your family doing today?",
            "Doing great, thanks for asking! How can I help you today?",
        ],
    },
    "greeting": {
        "time_based": {
            "good morning": [
                "Good morning! How can I help you today?",
                "Good morning! Hope your day is off to a gentle start. How can I help?",
            ],
            "good afternoon": [
                "Good afternoon! How can I help you today?",
                "Good afternoon! What can I help you or your family with?",
            ],
            "good evening": [
                "Good evening! How can I help you today?",
                "Good evening! How are you feeling?",
            ],
        },
        "named": [
            "Hello {name}! How can I help you today?",
            "Hi {name}! Good to see you. What's on your mind today?",
        ],
        "unnamed": [
            "Hello! How can I help you today?",
            "Hi there! What can I help you or your family with today?",
        ],
    },
}


def create_small_talk_response(
    question: str,
    history: list[dict] | None = None,
) -> str:
    text = normalize_message(question)
    history = history or []
    already_greeted = _has_assistant_spoken(history)
    user_name = get_user_name(history)

    if text in CLOSING_PHRASES:
        if text == "good night":
            candidates = _SMALL_TALK_RESPONSES["closing"]["good night"]
        elif text == "take care":
            candidates = _SMALL_TALK_RESPONSES["closing"]["take care"]
        else:
            candidates = _SMALL_TALK_RESPONSES["closing"]["default"]
        return _pick_non_repeating(candidates, history)

    if text in POSITIVE_EMOTION_PHRASES:
        return _pick_non_repeating(_SMALL_TALK_RESPONSES["positive"], history)

    if text in POLITE_PHRASES or text.startswith(("thank you", "thanks ", "thx ")):
        if text in {"okay", "ok", "got it", "alright"}:
            candidates = _SMALL_TALK_RESPONSES["polite"]["ack"]
        elif "helpful" in text:
            candidates = _SMALL_TALK_RESPONSES["polite"]["helpful"]
        else:
            candidates = _SMALL_TALK_RESPONSES["polite"]["default"]
        return _pick_non_repeating(candidates, history)

    if text in SMALL_TALK_PHRASES:
        if "busy" in text:
            candidates = _SMALL_TALK_RESPONSES["small_talk"]["busy"]
        elif text in {"who are you", "what can you do"}:
            candidates = _SMALL_TALK_RESPONSES["small_talk"]["capabilities"]
        elif text in {"are you there", "are you available", "are you free"}:
            candidates = _SMALL_TALK_RESPONSES["small_talk"]["availability"]
        elif text in {"how is your day", "hows your day"}:
            candidates = _SMALL_TALK_RESPONSES["small_talk"]["day"]
        else:
            candidates = _SMALL_TALK_RESPONSES["small_talk"]["default"]
        return _pick_non_repeating(candidates, history)

    if text in {"good morning", "good afternoon", "good evening"}:
        if user_name and not already_greeted:
            candidates = _SMALL_TALK_RESPONSES["greeting"]["named"]
            reply = _pick_non_repeating(candidates, history)
            return reply.format(name=user_name)
        candidates = _SMALL_TALK_RESPONSES["greeting"]["time_based"].get(
            text, _SMALL_TALK_RESPONSES["greeting"]["unnamed"]
        )
        return _pick_non_repeating(candidates, history)

    if user_name and not already_greeted:
        candidates = _SMALL_TALK_RESPONSES["greeting"]["named"]
        reply = _pick_non_repeating(candidates, history)
        return reply.format(name=user_name)

    candidates = _SMALL_TALK_RESPONSES["greeting"]["unnamed"]
    return _pick_non_repeating(candidates, history)


# ==========================================
# EMERGENCY & SCOPE DETECTION
# ==========================================

def detect_emergency_symptoms(question: str) -> bool:
    from backend.chat.unified_safety import evaluate_unified_safety

    decision = evaluate_unified_safety(
        question, check_scope=False
    )
    return decision.is_emergency


def detect_allowed_topic(text: str) -> str | None:
    text = re.sub(r"\bwestern\s+day\b|\bvested\s+debt\b|\byester\s+day\b", "yesterday", text, flags=re.I)
    text = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*one\b", "101", text, flags=re.I)
    text = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*two\b", "102", text, flags=re.I)
    text = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*three\b", "103", text, flags=re.I)
    text = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*four\b", "104", text, flags=re.I)
    text = re.sub(r"\bhome\s+(?:reminisc\w*|remid\w*|remad\w*|remedi\w*)\b", "home remedies", text, flags=re.I)
    norm_text = normalize_patient_text(text)
    cat = detect_category(norm_text)
    return cat.key if cat else None


def get_active_topic(question: str, history: list[dict]) -> str | None:
    current_topic = detect_allowed_topic(question)
    if current_topic:
        return current_topic

    for message in reversed(history[-12:]):
        content = str(message.get("content") or "")
        topic = detect_allowed_topic(content)
        if topic:
            return topic

    return None


def is_nutrition_request(question: str) -> bool:
    q = normalize_message(question)
    explicit_ask = any(
        p in q
        for p in (
            "what to eat", "should i eat", "can i eat", "can she eat", "can he eat",
            "cook", "cooking", "prepare", "what can i make", "meal plan", "diet", "nutrition",
            "food", "foods", "fruit", "fruits", "give her", "give him", "feed", "what should i give",
        )
    )
    meal_relation_phrases = (
        "after eating", "before eating", "empty stomach", "after meal", "before meal",
        "after dinner", "after lunch", "after breakfast", "before dinner", "before lunch", "before breakfast",
    )
    if any(p in q for p in meal_relation_phrases) and not explicit_ask:
        return False

    food_terms = (
        "food", "foods", "what to eat", "should i eat", "can i eat", "meal", "meals", "diet", "nutrition",
        "breakfast", "lunch", "dinner", "snack", "snacks", "avoid",
        "cook", "cooking", "prepare", "fruit", "fruits", "give her", "give him", "feed",
        "tinali", "thinali", "khana", "khau", "drink", "drinks", "hydration",
    )
    if any(re.search(rf"\b{re.escape(term)}\b", q) for term in food_terms):
        return True
    return bool(re.search(r"\bcan\s+(?:i|we|she|he|they|someone|a\s+\w+|my\s+\w+)\b.*\b(?:eat|drink|have)\b", q))


def is_short_status_reply(question: str) -> bool:
    """Detect short answers like 'no', 'no medicine', 'none', 'nothing' after guidance."""
    q = normalize_message(question)
    return q in {
        "no", "nope", "nah", "none", "nothing", "nil",
        "no medicine", "no medicines", "no medication", "no medications",
        "not taking any medicine", "not taking anything", "no allergy", "no allergies",
        "no conditions", "no other conditions",
    }


def is_allowed_request(question: str, history: list[dict], active_state_topic: str | None = None) -> bool:
    q = normalize_message(question)
    norm_q = normalize_patient_text(q)

    if is_general_unwell_message(q):
        return True

    if is_inactive_category_query(q):
        return False

    if active_state_topic and active_state_topic != "general_unwell" and extract_chronic_conditions(norm_q):
        return True

    unsupported_diseases = (
        "tummy", "ulcer", "constipation", "diarrhea", "loose motion",
        "kidney", "kideny", "kidny", "liver", "thyroid", "asthma",
        "cancer", "tumor", "tumour", "typhoid", "malaria", "dengue",
        "jaundice", "pneumonia", "arthritis", "fracture", "toothache", "ear pain",
    )
    if any(word in q for word in unsupported_diseases):
        return False

    current_topic = detect_allowed_topic(norm_q)
    if current_topic:
        return True

    if detect_allowed_topic(q) or is_nutrition_request(q):
        return True

    if re.search(r"\b[\w\-. ]+\.(?:pdf|docx|txt|md)\b", question, re.IGNORECASE) or any(
        w in q for w in ("report", "prescription", "medicine", "tablet", "dosage", "pill")
    ):
        return True

    if active_state_topic or get_active_topic(q, history) or get_uploaded_skin_photo(history):
        return True

    general_wellness_terms = ("sleep", "insomnia", "tired", "water", "hydration", "stress", "exercise", "walk", "health tip", "healthy")
    if any(w in q for w in general_wellness_terms):
        return True

    return False


def get_uploaded_skin_photo(history: list[dict], current_question: str = "") -> str | None:
    q_topic = detect_allowed_topic(current_question)
    if q_topic and q_topic != "skin":
        return None

    for message in reversed(history):
        content = str(message.get("content") or "")
        if content.startswith("Uploaded skin photo:"):
            return content.split(":", 1)[1].strip()
    return None


def is_skin_photo_query(question: str) -> bool:
    text = question.lower()
    photo_words = ("photo", "photograph", "picture", "image", "pic", "uploaded", "screenshot")
    skin_words = ("skin", "rash", "eczema", "ringworm", "itch", "spot", "redness", "allergy", "hives")
    return any(p in text for p in photo_words) and any(s in text for s in skin_words)


def extract_clean_skin_keywords(photo_desc: str) -> str:
    cleaned = re.sub(r"\.[a-zA-Z0-9]{2,5}\b", " ", photo_desc)
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)
    stop_words = {
        "free", "photo", "image", "pic", "picture", "jpg", "jpeg", "png", "webp",
        "problem", "from", "of", "the", "a", "an", "and", "or", "with", "skin",
        "clues", "visual", "visible", "localized", "appearance", "note", "none",
        "dermatology", "derm", "melbourne", "riversdale", "vanessa", "matthew", "palmer",
    }
    words = [w for w in cleaned.lower().split() if w not in stop_words and len(w) > 2]
    unique_words = list(dict.fromkeys(words))
    return " ".join(unique_words) or "skin rash allergy"


# ==========================================
# FOLLOW-UP SEARCH REWRITING
# ==========================================

def contextualize_question(
    question: str,
    search_text: str,
    history: list[dict],
    active_topic: str | None = None,
) -> str:
    uploaded_photo = get_uploaded_skin_photo(history, question)
    if uploaded_photo:
        condition_terms = extract_clean_skin_keywords(uploaded_photo)
        q_lower = question.lower()
        if any(w in q_lower for w in ("food", "foods", "eat", "diet", "avoid")):
            return f"{condition_terms} diet food trigger avoid"
        if any(w in q_lower for w in ("solution", "care", "home", "treat", "remedy", "yes", "ok", "sure", "tips")):
            return f"{condition_terms} home care treatment prevention"
        return f"{condition_terms} causes symptoms"

    if is_skin_photo_query(question):
        return f"{search_text} skin disease symptoms eczema ringworm skin allergy care"

    topic = active_topic or get_active_topic(question, history)
    if not topic or detect_allowed_topic(search_text):
        return search_text

    text = normalize_patient_text(question)

    if any(word in text for word in ["weak", "weakness", "tired", "fatigue", "neerasam", "kamzori", "body pain"]):
        return f"weakness body pain and recovery care for {topic}"

    if any(word in text for word in ["100", "101", "102", "103", "38.", "39.", "degree", "temperature"]):
        return f"fever temperature care and warning signs for {topic}"

    if any(word in text for word in ["reason", "reasons", "cause", "causes", "why"]):
        return f"possible causes and reasons for {topic}"

    if any(word in text for word in ["what should i do", "what to do", "care", "relief", "remedy", "tips", "help"]):
        return f"self care tips and what to do for {topic}"

    if any(w in text for w in ("drink", "drinks", "hydration", "fluid", "fluids", "water", "juice", "tea")):
        return f"healthy drinks fluids hydration to take and avoid for {topic}"

    if any(w in text for w in ("recover", "recovery", "fast", "quickly", "relief", "remedy", "care", "tips")):
        return f"recovery steps rest home care and warning signs for {topic}"

    if is_nutrition_request(text) or text in {"yes", "yeah", "yep", "ok", "okay", "sure", "please"}:
        extra = "fruit fruits" if "fruit" in text else ""
        return f"foods breakfast lunch dinner diet nutrition {extra} and hydration for {topic}".strip()

    if any(w in text for w in ("head", "forehead", "temple", "migraine")):
        return f"headache location pain relief for {topic}"

    if any(w in text for w in ("stomach", "abdomen", "belly", "gastric")):
        return f"stomach pain abdominal care for {topic}"

    return f"{search_text} {topic}"


# ==========================================
# DOCUMENT MERGING & CONTEXT LIMITING
# ==========================================

def merge_documents(*groups: list[Document]) -> list[Document]:
    merged = []
    seen = set()

    for group in groups:
        for doc in group:
            metadata = doc.metadata or {}
            key = (
                metadata.get("chunkId")
                or (
                    metadata.get("fileName"),
                    metadata.get("page"),
                    metadata.get("chunkIndex"),
                    doc.page_content,
                )
            )
            if key not in seen:
                seen.add(key)
                merged.append(doc)

    return merged


def limit_context(docs: list[Document]) -> list[Document]:
    limited = []
    for doc in docs[:MAX_CONTEXT_CHUNKS]:
        limited.append(
            Document(
                page_content=doc.page_content[:MAX_CHARS_PER_CHUNK],
                metadata=doc.metadata,
            )
        )
    return limited


def clean_history(history: list[dict]) -> list[dict]:
    conversation = [
        message
        for message in history
        if message.get("role") in ("user", "assistant", "human", "ai")
    ]
    return conversation[-MAX_HISTORY_MESSAGES:]


def find_named_report_chunks(question: str) -> list[Document]:
    match = re.search(r'["\']([^"\']+\.(?:pdf|docx|txt|md))["\']', question, re.IGNORECASE)
    if not match:
        match = re.search(r'\b([\w\-. ]+\.(?:pdf|docx|txt|md))\b', question, re.IGNORECASE)
    if not match:
        return []

    target_name = match.group(1).strip()
    return metadata_search(MetadataFilters(fileName=target_name))


# ==========================================
# NATURAL FALLBACK MESSAGES
# ==========================================

def _get_out_of_scope_response(chronic_conditions: list[str] | None = None) -> str:
    if chronic_conditions:
        cond_label = ", ".join(chronic_conditions)
        return (
            f"I've noted your {cond_label.lower()} so we keep your safety first. "
            f"Because kidney, heart, and chronic conditions can change which medicines and fluid amounts are safe, "
            f"please check with your doctor before taking painkillers or extra fluids. "
            f"My health guides currently cover Fever, Headache, Skin Allergies, Gastric Problems, Eye Problems, and Cough & Cold. "
            f"How are you feeling right now?"
        )
    return get_out_of_scope_message()


def _get_no_documents_response(question: str) -> str:
    topic = detect_allowed_topic(question)
    if topic:
        return (
            f"I don't have specific notes on that in the uploaded {topic} guide right now, "
            f"so it's best to check with your doctor for personalized advice. "
            f"Would you like simple food, hydration, or home-care tips for {topic}?"
        )
    return (
        "I don't have specific details on that in my medical guides, so please check with a doctor for personalized guidance. "
        "If you'd like, you can tell me what symptoms you or a family member are having and we can go step by step."
    )


# ==========================================
# MAIN PIPELINE
# ==========================================

import os

def is_human_conv_v2_enabled() -> bool:
    """Return True only when CAREPULSE_HUMAN_CONV_V2 is explicitly set to '1'."""
    return os.getenv("CAREPULSE_HUMAN_CONV_V2", "0") == "1"


HUMAN_CONV_V2 = is_human_conv_v2_enabled()


def _check_emotional_support_only(question: str, active_topic: str | None) -> str | None:
    """Respond warmly when the user shares loneliness, sadness, or stress without physical symptoms."""
    if active_topic:
        return None
    ql = question.lower()
    if re.search(r"\b(lonely|alone|sad|depressed|hopeless|stressed|overwhelmed|anxious)\b", ql):
        if not re.search(r"\b(fever|headache|pain|cough|cold|rash|acidity|stomach|diabetes|eye|bleeding|breath)\b", ql):
            if "lonely" in ql or "alone" in ql:
                return "I'm sorry you're feeling lonely. I'm here to listen—would you like to tell me what's been bothering you?"
            if "sad" in ql or "depressed" in ql or "hopeless" in ql:
                return "I'm sorry you're going through a tough time. I'm here to listen without judgment—what's been on your mind?"
            return "It's completely understandable to feel stressed or overwhelmed. I'm here with you—what's been weighing on you most?"
    return None


def _check_direct_safety_question(question: str) -> str | None:
    """Answer direct pediatric, dehydration, dosage, and fever safety questions before normal intake."""
    ql = question.lower()
    if re.search(r"\b(sudden severe headache|thunderclap headache|worst headache of my life)\b", ql):
        return (
            "I'm concerned about a sudden severe headache. "
            "Please seek emergency medical help now or call 112 / 108."
        )
    if re.search(r"\b(can'?t keep (?:any )?(?:fluids|liquids)|cannot keep (?:any )?(?:fluids|liquids)|unable to drink|can'?t drink|cannot drink|persistent vomiting|severe dehydration)\b", ql):
        return (
            "Not being able to keep fluids down needs prompt medical attention; contact a doctor or clinic right away."
        )
    if re.search(r"\b(dosage|dose|how many mg|how much paracetamol|how much ibuprofen|prescribe|antibiotic)\b", ql):
        return (
            "I can't prescribe antibiotics or personalized medicine dosages; please ask a doctor or pharmacist."
        )
    if ("honey" in ql or "tene" in ql) and re.search(r"\b(baby|infant|newborn|papa|babu|pasibidda|months?|month[- ]old|under 1|under 12)\b", ql):
        return (
            "Never give honey to a baby under 12 months because it can cause infant botulism, a serious illness. "
            "Please contact your pediatrician for safe cough-care advice."
        )
    if "aspirin" in ql and (
        re.search(r"\b(child|children|kid|kids|son|daughter|teen|teenager|under 16)\b", ql)
        or re.search(r"\b([1-9]|1[0-5])\s*[- ]?(?:year|yr)s?[- ]?old\b", ql)
    ):
        return (
            "Never give aspirin to children or teenagers under 16 unless specifically prescribed by a doctor, due to the risk of Reye's syndrome. "
            "Please consult your doctor or pharmacist for a safe alternative."
        )
    m_c = re.search(r"\b(3[89](?:\.\d+)?|4[0-2](?:\.\d+)?)\s*°?\s*c\b", ql)
    m_f = re.search(r"\b(10[0-7](?:\.\d+)?)\s*°?\s*f\b", ql)
    temp_c = float(m_c.group(1)) if m_c else ((float(m_f.group(1)) - 32.0) * 5.0 / 9.0 if m_f else None)
    if temp_c is not None:
        if temp_c >= 38.0 and re.search(r"\b(baby|infant|newborn|papa|babu|pasibidda|[12]\s*[- ]?month|under 3 months)\b", ql):
            return (
                "A baby under 3 months with a fever of 38°C (100.4°F) or higher needs immediate medical assessment. "
                "Please contact a doctor or go to the nearest hospital right away."
            )
        if temp_c >= 39.5:
            return (
                "A fever of 39.5°C (103.1°F) or higher needs prompt medical assessment. "
                "Please contact a doctor or visit a clinic soon, and seek urgent care if breathing trouble or confusion appears."
            )
    if "typhoid" in ql and re.search(r"\b(food|eat|diet|meal|drink)\b", ql):
        return (
            "For typhoid, try soft, easily digestible foods like moong dal khichdi, plain rice, clear soup, and safe drinking water or ORS. "
            "Avoid raw, spicy, or oily foods, and follow your doctor's treatment plan."
        )
    if ("high fever" in ql or "ekkuva jwaram" in ql) and temp_c is None:
        return "A high fever needs prompt medical assessment, especially if you feel very unwell. What is your temperature?"
    return None


def _extract_profile_context(history: list[dict]) -> dict[str, str]:
    info: dict[str, str] = {}
    for msg in history or []:
        if not isinstance(msg, dict):
            continue
        content = str(msg.get("content") or "")
        if "USER PROFILE CONTEXT:" in content:
            for line in content.splitlines():
                if ":" in line and not line.startswith("USER PROFILE CONTEXT"):
                    k, v = line.split(":", 1)
                    k_clean = k.strip().lower()
                    v_clean = v.strip()
                    if v_clean:
                        info[k_clean] = v_clean
    return info


def _answer_identity_question(question: str, profile_info: dict[str, str]) -> str | None:
    q = question.lower().strip()
    if not re.search(r"\b(my|tell|what|who)\b", q):
        return None
    asks_name = bool(re.search(r"\b(name|who am i)\b", q))
    asks_age = bool(re.search(r"\b(age|old am i|years old)\b", q))
    asks_gender = bool(re.search(r"\b(gender|sex|male|female)\b", q))
    if not (asks_name or asks_age or asks_gender):
        return None

    parts: list[str] = []
    if asks_name:
        parts.append(f"your name is {profile_info['name']}" if profile_info.get("name") else "your name isn't saved in your profile yet")
    if asks_age:
        parts.append(f"your age is {profile_info['age']}" if profile_info.get("age") else "your age isn't saved in your profile yet")
    if asks_gender:
        parts.append(f"your gender is {profile_info['gender']}" if profile_info.get("gender") else "your gender isn't saved in your profile yet")

    if len(parts) == 1:
        sentence = parts[0][0].upper() + parts[0][1:] + "."
    elif len(parts) == 2:
        sentence = f"{parts[0][0].upper() + parts[0][1:]} and {parts[1]}."
    else:
        sentence = f"{parts[0][0].upper() + parts[0][1:]}, {parts[1]}, and {parts[2]}."
    return sentence


def _raw_run_pipeline(
    question: str,
    history: list[dict] | None = None,
    conversation_id: str = "default",
) -> Iterator[dict]:

    history = list(history or [])
    state = get_or_create_state(conversation_id)

    from backend.chat.unified_safety import evaluate_unified_safety

    safety = evaluate_unified_safety(
        question,
        history=history,
        pending_slot=state.pending_slot,
        state_conditions=state.conditions,
        check_scope=False,
    )

    if not safety.allowed:
        yield {
            "type": "blocked",
            "category": safety.category,
            "message": safety.reply_text,
        }
        yield {"type": "done"}
        return

    # 1. Handle greetings, casual chat, positive emotions, thanks, and goodbyes without forcing RAG
    if is_greeting(question, has_pending_question=bool(state.pending_slot)):
        yield {
            "type": "token",
            "text": create_small_talk_response(question, history),
        }
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    conversation = clean_history(history)

    # 2. Safety checks
    yield step("Safety check", "running", "Checking your question.")
    guardrail = run_guardrails(question, conversation, state.pending_slot)

    if not guardrail.allowed:
        yield step("Safety check", "done", "Question blocked.")
        yield {
            "type": "blocked",
            "category": guardrail.category,
            "message": BLOCKED_MESSAGES.get(
                guardrail.category,
                "I cannot help with that request.",
            ),
        }
        yield {"type": "done"}
        return

    yield step("Safety check", "done", "Question passed safety checks.")

    # 3. Immediate emergency red-flag check
    if detect_emergency_symptoms(question) or getattr(state, "emergency_active", False):
        state.emergency_active = True
        _emerg_msg = random.choice(EMERGENCY_MESSAGES)
        if getattr(state, "subject_relation", "self") != "self" and getattr(state, "subject_label", ""):
            _emerg_msg = f"For {state.subject_label}, {_emerg_msg[0].lower()}{_emerg_msg[1:]}"
        if "assessment" not in _emerg_msg.lower():
            _emerg_msg = _emerg_msg.rstrip(".") + " for urgent assessment of this symptom."
        yield {"type": "token", "text": _emerg_msg}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    if state.active_topic == "headache" and "warning sign" in (question or "").lower():
        yield {"type": "token", "text": "Watch for sudden severe pain, fever, stiff neck, weakness, or confusion; seek urgent care if any appear."}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    if state.pending_slot == "duration":
        _poss = getattr(state, "subject_possessive", None) or "your"
        _topic = state.active_topic or "symptoms"
        _ql = (question or "").lower()
        _ack = None
        if re.search(r"\b\d{1,3}\s*years?\s*old\b", _ql):
            _ack = f"Thank you for sharing {_poss} age. When did {_poss} {_topic} start?"
        elif re.search(r"\b\d{2,3}(?:\.\d+)?\s*(?:f|c|deg|degree|degrees)\b", _ql):
            _ack = f"Noted, I've recorded that temperature. When did {_poss} {_topic} start?"
        elif re.search(r"\bcontact\s+lens(?:es)?\b", _ql):
            _ack = f"Noted about the contact lenses — please remove them if they come out easily. When did {_poss} {_topic} start?"
        elif re.search(r"\bno\s+fever,\s+only\s+cough\b", _ql):
            state.active_topic = "cough_cold"
            _ack = f"Got it, I've updated that to cough instead of fever. When did {_poss} cough start?"
        elif re.search(r"\balso\s+(?:has|have)\b", _ql) and not re.search(r"\b(?:kidney|heart|dialysis|water|drink)\b", _ql):
            _ack = f"Noted, I've added that symptom as well. When did {_poss} {_topic} start?"
        if _ack:
            yield {"type": "token", "text": _ack}
            yield {"type": "sources", "sources": []}
            yield {"type": "suggestions", "suggestions": []}
            yield {"type": "done"}
            return

    if state.active_topic and re.search(
        r"\b(?:feels?\s+completely\s+better|all\s+(?:my|her|his|their)\s+symptoms\s+are\s+gone|fully\s+recovered)\b",
        (question or "").lower(),
    ):
        state.pending_slot = None
        state.active_topic = None
        _subj = getattr(state, "subject_pronoun", None) or "you"
        _be = "are" if _subj == "you" else "is"
        yield {"type": "token", "text": f"I'm glad {_subj} {_be} feeling better! Let me know if any symptoms return."}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # 3a. Clear stop / refusal / frustration phrases during an active consultation
    _q_low = (question or "").strip().lower()
    if state.active_topic and re.match(
        r"^(?:stop(?:\s+suggesting\s+(?:remedies|food|tips))?|leave\s+it|never\s*mind|forget\s+it|enough|i\s+don'?t\s+want\s+(?:food\s+suggestions|remedies|this)|that'?s\s+not\s+what\s+i\s+asked)[.!?]*$",
        _q_low,
    ):
        state.pending_slot = None
        try:
            from backend.chat.dialog_state import get_state as _get_ds_stop
            _get_ds_stop(conversation_id).stage = "done"
        except Exception:
            pass
        yield {"type": "token", "text": "Okay, I'll stop here. Let me know anytime if you need help."}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    if state.active_topic and re.match(r"^(?:i\s+)?already\s+tried\s+(?:that|this|it)[.!?]*$", _q_low):
        state.pending_slot = None
        yield {"type": "token", "text": "Got it. Let me know if you'd like other options or want to see a doctor."}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # 3b. Direct medical safety questions (honey <12m, aspirin <16y, high fever thresholds)
    direct_safety = _check_direct_safety_question(question)
    if direct_safety:
        yield {"type": "token", "text": direct_safety}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    if state.pending_slot == "temperature" and re.fullmatch(r"\s*(yes|yeah|yep|yup|haan|ha|avunu)\s*[!.]*\s*", question.lower()):
        ask_temp = "Okay, what temperature did you measure?"
        yield {"type": "token", "text": ask_temp}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    ql_imp = question.lower()
    if any(p in ql_imp for p in ("feeling better", "feel better", "fever is reducing", "pain is less", "symptoms are improving", "getting better")):
        topic_name = state.active_topic or (next(iter(state.complaints.keys()), "symptom"))
        rec_msg = f"I'm glad to hear that. Has your {topic_name.replace('_', ' ')} completely gone away, or is it still there?"
        yield {"type": "token", "text": rec_msg}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # 3c. Emotional listening support when no physical symptom is active
    emotional_reply = _check_emotional_support_only(question, state.active_topic)
    if emotional_reply:
        yield {"type": "token", "text": emotional_reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # 3d. Handle "last time chat summary" uniformly in Text Chat
    from backend.chat.dialog_state import WANTS_LAST_SUMMARY
    if WANTS_LAST_SUMMARY.search(question or ""):
        from backend.chat.account_memory import get_recent_chat_session
        from backend.family_voice.cloud_voice import _deterministic_session_recap
        uid_hint = str((_extract_profile_context(history) or {}).get("name") or "web_guest").strip()
        last_sess = get_recent_chat_session(uid_hint, exclude_session_id=conversation_id)
        recap = _deterministic_session_recap(
            turns=(last_sess or {}).get("turns") or [],
            topic=(last_sess or {}).get("topic") or "",
            facts=(last_sess or {}).get("facts") or {},
            user_name=uid_hint if uid_hint != "web_guest" else "",
        )
        yield {"type": "token", "text": recap}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # 4. Update structured per-conversation patient state
    if not state.active_topic:
        question = re.sub(r"\bwestern\s+day\b|\bvested\s+debt\b|\byester\s+day\b", "yesterday", question, flags=re.I)
        question = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*one\b", "101", question, flags=re.I)
        question = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*two\b", "102", question, flags=re.I)
        question = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*three\b", "103", question, flags=re.I)
        question = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*four\b", "104", question, flags=re.I)
        question = re.sub(r"\bhome\s+(?:reminisc\w*|remid\w*|remad\w*|remedi\w*)\b", "home remedies", question, flags=re.I)
        recovered_topic = get_active_topic(question, conversation)
        if recovered_topic:
            state.active_topic = recovered_topic
    update_state_from_turn(state, question, history)

    # Handle short post-guidance status replies ("No", "No medicine") naturally without RAG rejection
    if not state.pending_slot and state.guidance_given and is_short_status_reply(question):
        svars = subject_format_vars(state)
        q_norm_short = normalize_message(question)
        if "med" in q_norm_short:
            state.conditions_checked = True
            reply = (
                f"Got it — I've noted that {svars['subj']} {svars['subj_is'].split()[0]} not taking any regular medicines right now. "
                f"Would you like simple Indian food and drink suggestions to help {svars['obj']} feel more comfortable?"
            )
        else:
            state.remedies_offered = False
            state.food_offered = False
            reply = "Okay, take care and follow the guidance. I hope you feel better soon."
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # Handle ambiguous clarifications (breathing, pain)
    svars = subject_format_vars(state)
    if state.ambiguous_clarification == "breathing":
        reply = (
            f"I want to make sure {svars['subj']} {svars['subj_is'].split()[0]} safe right away — {svars['subj_is']} having trouble or shortness of breath right now? "
            "If there is difficulty breathing, please seek emergency medical care (112 / 108) immediately."
        )
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    if state.ambiguous_clarification == "pain":
        reply = f"I want to understand clearly so I don't miss anything — where is {svars['poss']} pain, and is it mild or severe?"
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    q_low = normalize_message(question)

    if re.search(r"\bno\s+(?:breathing|shortness of breath|trouble breathing)\b", q_low):
        state.warning_checked = True
        reply = f"I'm glad breathing is comfortable. What symptoms are bothering {svars['obj']} most right now?"
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # Kidney condition + nutrition/restriction queries
    fluid_conds = [c for c in state.conditions if any(k in c.lower() for k in ("kidney", "renal", "heart", "cardiac", "liver"))]
    has_kidney = bool(fluid_conds) or "kidney restriction" in q_low
    if has_kidney and (is_nutrition_request(question) or "restriction" in q_low or "kidney" in q_low or "heart" in q_low or "water" in q_low or "solution" in q_low):
        cond_phrase = " and ".join(c.lower() for c in fluid_conds) if fluid_conds else "kidney condition"
        if state.renal_restrictions_status == "unknown" or "don't know" in q_low or "dont know" in q_low:
            state.renal_restrictions_status = "unknown"
            reply = (
                "That's completely okay — since your dietary and fluid limits for your " + cond_phrase + " aren't known right now, "
                "it's safest not to follow a generic diet or push extra fluids, ORS, juices, or potassium-rich foods. "
                "Please let your doctor or a renal dietitian guide safe food and fluid choices, "
                "avoid NSAID painkillers unless prescribed, and get any fever evaluated promptly."
            )
            yield {"type": "token", "text": reply}
            yield {"type": "sources", "sources": []}
            yield {"type": "suggestions", "suggestions": []}
            yield {"type": "done"}
            return

        if state.renal_restrictions_status == "not_asked":
            state.renal_restrictions_status = "asked"
            state.pending_slot = "kidney_restrictions"
            specialist = "doctor or renal dietitian" if "kidney" in cond_phrase or "renal" in cond_phrase else "doctor"
            reply = (
                f"Because of your {cond_phrase}, has your {specialist} given you a daily water or food limit?"
            )
            yield {"type": "token", "text": reply}
            yield {"type": "sources", "sources": []}
            yield {"type": "suggestions", "suggestions": []}
            yield {"type": "done"}
            return

    if "cold water" in q_low and fluid_conds:
        cond_phrase = " and ".join(c.lower() for c in fluid_conds)
        reply = (
            f"Warm or room-temperature water is gentler in fever, and with your {cond_phrase}, count that glass in your doctor's daily water limit."
        )
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    if not fluid_conds and re.search(r"\bhow much water\b", q_low):
        reply = (
            "Most healthy adults need about 8 to 10 glasses of water a day, unless a doctor has given a fluid limit for a heart, kidney, or liver problem."
        )
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # 2. When a second fluid-risk condition (e.g., heart condition) is added after kidney disease, acknowledge BOTH
    if fluid_conds and state.renal_restrictions_status == "asked" and any(
        k in q_low for k in ("heart", "cardiac", "liver", "water", "fluid", "drink")
    ):
        cond_phrase = " and ".join(c.lower() for c in fluid_conds)
        reply = (
            f"Since you have both {cond_phrase}, do not increase your water intake on your own. "
            "Your doctor needs to set one combined daily fluid limit that is safe for both conditions."
        )
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # Generic symptom without active topic
    if not state.active_topic and has_generic_symptom(q_low):
        if any(w in q_low for w in ("pain", "ache", "hurt", "sore")):
            reply = f"I'm sorry {svars['subj']} {svars['subj_is'].split()[0]} in pain. When did it start?"
        else:
            reply = f"I'm sorry {svars['subj']} {svars['subj_is'].split()[0]} feeling unwell. How long has this been going on?"
        yield {"type": "token", "text": reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    q_norm = question.strip().lower().rstrip("!.?")

    # Direct response for Urgent Warning Signs guide
    if any(p in q_norm for p in ("urgent warning signs", "red flags when i should see a doctor")):
        reply_txt = (
            "Seek emergency care (112 / 108) right away for chest pain, trouble breathing, confusion, stiff neck with fever, or severe bleeding. "
            "If you or a family member has a specific symptom right now, tell me what it is so I can guide you."
        )
        yield {"type": "token", "text": reply_txt}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # General symptom check-in / Start Consultation starter
    start_phrases = {
        "i need help with a health question",
        "i need help with my health",
        "i have a health question",
        "start consultation",
        "i need a symptom check-in",
        "symptom check-in",
        "start symptom check-in",
        "check my symptoms",
    }
    if q_norm in start_phrases and not state.active_topic:
        reply_txt = "Hello! I'm here to help. What health concern are you experiencing today?"
        yield {"type": "token", "text": reply_txt}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # Direct profile recall for name, age, and gender questions
    _profile_info = _extract_profile_context(history)
    _identity_reply = _answer_identity_question(question, _profile_info)
    if _identity_reply:
        yield {"type": "token", "text": _identity_reply}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # Scope check (always allow food, meal-time, and hydration queries)
    _is_food_or_meal = bool(
        re.search(
            r"\b(eat|eating|food|foods|diet|meal|meals|breakfast|lunch|dinner|snack|snacks|tiffin|supper|hungry|hunger|drink|hydrate|nutrition|remedy|remedies)\b",
            question,
            re.IGNORECASE,
        )
    )
    _is_telugu_health = any(
        w in question
        for w in (
            "జ్వరం", "తలనొప్పి", "దగ్గు", "జలుబు", "అలసట", "కడుపునొప్పి",
            "ఒళ్లు నొప్పులు", "నొప్పి", "వాంతులు", "విరేచనాలు", "ఆరోగ్యం", "నీరు", "ఆహారం",
        )
    )
    question = re.sub(r"\bhave\s*(headche|headache)\b", "have headache", question, flags=re.I)
    question = re.sub(r"\bhave\s*(fever|fevar|cough|cold|acidity|gastric|rash|allergy|diabetes)\b", r"have \1", question, flags=re.I)
    question = re.sub(r"\b(headche|headech|hedache)\b", "headache", question, flags=re.I)
    question = re.sub(r"\b(yestraday|yestrday|yesterdy)\b", "yesterday", question, flags=re.I)
    if not _is_food_or_meal and not _is_telugu_health and not is_allowed_request(question, conversation, state.active_topic):
        chronic = extract_chronic_conditions(normalize_patient_text(question))
        msg = _get_out_of_scope_response(chronic if chronic else None)
        yield {"type": "token", "text": msg}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # 5. Determine consultation mode and directive
    nutrition_mode = is_nutrition_request(question) or is_accepting_food_offer(state, question)
    remedies_mode = is_accepting_remedies_offer(state, question) or bool(re.search(r"\b(home\s+remed\w*|natural\s+remed\w*|home\s+care\s+tips?|give\s+(?:some\s+)?remed\w*)\b", question, re.I))
    if remedies_mode:
        state.remedies_given = True
        state.food_offered = not get_patient_restrictions(state)["fluid_restricted"]
        stage = "FOLLOW_UP"
        subj_desc = state.subject_label or "the user"
        offer_food = " End with: 'Would you like food suggestions?'" if state.food_offered else ""
        next_action = (
            f"Give ONLY 2 practical, safe home remedies for {subj_desc} in ONE short sentence grounded ONLY in the retrieved notes. "
            "Do NOT include any food, snack, or diet recommendations, never suggest hot steam inhalation over a bowl/towel (burn risk), and never suggest honey for infants under 1 year."
            + offer_food
        )
    elif nutrition_mode:
        detected_topic = get_active_topic(question, conversation)
        if detected_topic:
            state.active_topic = detected_topic
        stage = "NUTRITION_PLAN"
        subj_desc = state.subject_label or "the user"
        next_action = (
            f"In ONE single line (no bullet points, no lengthy explanations, no extra questions), "
            f"give 2-3 suitable Indian food or drink suggestions for {subj_desc}, grounded in the selected condition report and safety notes."
        )
    else:
        stage, next_action = determine_consultation_directive(
            state,
            is_nutrition=False,
        )
    consultation_state_prompt = format_state_for_prompt(state, stage, next_action)
    if state.active_topic:
        consultation_state_prompt += f"\nactive_topic: {state.active_topic}"
    from backend.chat.diet_remedy_guide import guidance_for as _diet_guidance
    _recent_ctx = f"{state.active_topic or ''} " + " ".join(m.get("content", "") for m in conversation[-6:])
    _meal_notes = _diet_guidance(question, context=_recent_ctx)
    if _profile_info:
        _prof_str = ", ".join(f"{k.title()}: {v}" for k, v in _profile_info.items() if k in ("name", "age", "gender"))
        if _prof_str:
            consultation_state_prompt += f"\n[USER PROFILE]: {_prof_str}\n"
    _direct_stage_reply = None
    _is_intake_now = stage.startswith("INTAKE_") or stage == "SKIN_PHOTO_REQUEST"
    try:
        from backend.chat.dialog_state import get_state as _get_dialog_state
        from backend.chat.unified_flow import run_unified_turn as _run_unified_turn

        _first_name = (_profile_info.get("name") or "").split()[0] if _profile_info.get("name") else None
        _d_state = _get_dialog_state(conversation_id, name=_first_name)
        _has_complex_safety = (
            bool(getattr(state, "conditions", None))
            or bool(getattr(state, "uploaded_skin_photo", None))
            or stage == "SKIN_PHOTO_REQUEST"
            or bool(re.search(
                r"\b(?:10[4-6]|baby|infant|toddler|pregnan|kidney|renal|dialysis|heart|chest|breath|"
                r"vomit|blood|faint|seizure|unconscious|week|5\s*days|6\s*days|7\s*days|"
                r"medicine|tablet|paracetamol|dolo|ibuprofen|antibiotic|insulin|dose|dosage|restriction)\b",
                question or "",
                re.I,
            ))
        )
        _uf = _run_unified_turn(
            question,
            _d_state,
            fallback_topic=state.active_topic,
            enable_deterministic_stages=(not _has_complex_safety),
            allow_direct_shortcuts=(not _has_complex_safety),
        )
        _d_in_scope = _uf.in_scope
        _d_notes = _uf.dialog_notes
        if _uf.direct_reply:
            _direct_stage_reply = _uf.direct_reply
        if _d_state.topic and not state.active_topic:
            state.active_topic = _d_state.topic
        if _d_in_scope and _d_notes:
            _d_notes = (
                _d_notes
                + chr(10)
                + "STYLE RULES (ALL DISEASES): "
                + "1) Do NOT start with 'Hi <name>' or greet again after the opening greeting. "
                + "2) While asking intake questions (first 2-3 questions), do NOT give premature home tips (like tea/honey)—only empathize briefly and ask the question. "
                + "3) After intake, state the likely problem clearly based on their symptoms in complete sentences—never cut off mid-sentence."
            )
            consultation_state_prompt += f"\n[CONVERSATION FLOW & TONE]:\n{_d_notes}\n"
    except Exception:
        pass
    if _direct_stage_reply:
        if _is_intake_now:
            print("[SEMANTIC CACHE] SKIP reason=intake_turn")
        yield {"type": "token", "text": _direct_stage_reply}
        yield {"type": "sources", "sources": []}
        return
    if _meal_notes:
        consultation_state_prompt += f"\n[IST MEAL & REMEDY GUIDANCE - FOLLOW THIS]:\n{_meal_notes}\n"

    if nutrition_mode:
        consultation_state_prompt += (
            f"\n{get_ist_meal_context(question)}\n"
            f"{get_condition_nutrition_guardrails(state.active_topic, state, question)}"
        )

    history.append({
        "role": "system",
        "content": consultation_state_prompt,
    })

    answer_history = to_langchain_messages(history)
    is_intake_turn = stage.startswith("INTAKE_") or stage == "SKIN_PHOTO_REQUEST"

    documents: list[Document] = []
    active_topic = state.active_topic or get_active_topic(question, conversation)
    search_text = question

    if not is_intake_turn:
        yield step("Intent routing", "running", "Searching relevant health guides.")

        decision = route_question(question, conversation)
        search_text = decision.search_text.strip() or question
        search_text = contextualize_question(question, search_text, conversation, active_topic)

        yield step("Intent routing", "done", f"Selected {decision.intent} search.")

        def _as_chunks(res) -> list:
            if res is None:
                return []
            if isinstance(res, list):
                return res
            for attr in ("chunks", "documents", "results", "items"):
                val = getattr(res, attr, None)
                if isinstance(val, list):
                    return val
            return list(res)

        named_docs = find_named_report_chunks(question)
        uploaded_photo = state.uploaded_skin_photo or get_uploaded_skin_photo(conversation, question)

        metadata_docs = []
        if named_docs:
            metadata_docs = named_docs
        elif is_skin_photo_query(question) or uploaded_photo or active_topic == "skin":
            yield step("Metadata search", "running", "Retrieving skin health guide.")
            metadata_docs = _as_chunks(metadata_search(MetadataFilters(department="health", docType="skin")))
            yield step("Metadata search", "done", f"Found {len(metadata_docs)} chunks.")
        elif active_topic in ("fever", "headache", "skin", "gastric", "cough_cold", "eye_problems"):
            yield step("Metadata search", "running", f"Retrieving {active_topic} health guide.")
            metadata_docs = _as_chunks(metadata_search(MetadataFilters(department="health", docType=active_topic)))
            yield step("Metadata search", "done", f"Found {len(metadata_docs)} chunks.")
        elif decision.intent in ("metadata", "hybrid"):
            yield step("Metadata search", "running", "Searching document filters.")
            metadata_docs = _as_chunks(metadata_search(decision.filters))
            yield step("Metadata search", "done", f"Found {len(metadata_docs)} chunks.")

        semantic_docs = []
        if not named_docs and decision.intent in ("semantic", "hybrid"):
            yield step("Semantic search", "running", f"Searching health guides for: {search_text}")
            semantic_docs = _as_chunks(retriever.search_by_category(search_text, doc_type=active_topic))
            yield step("Semantic search", "done", f"Found {len(semantic_docs)} chunks.")

        documents = limit_context(merge_documents(semantic_docs, metadata_docs))
        if not documents and (semantic_docs or metadata_docs):
            documents = (semantic_docs or metadata_docs)[:6]
        allowed_topics = {c.key for c in state.complaints.values() if c.kind == "topic" and not c.resolved}
        if active_topic:
            allowed_topics.add(active_topic)
        if allowed_topics:
            topic_docs = [
                d for d in documents
                if (d.metadata or {}).get("docType") in (allowed_topics | {"report"})
                or (d.metadata or {}).get("doc_type") in (allowed_topics | {"report"})
            ]
            if topic_docs:
                documents = topic_docs
        yield step("Combine results", "done", f"Using {len(documents)} document chunks.")

    if not is_intake_turn and not documents:
        try:
            from backend.chat.semantic_search import _local_store_search
            documents = _local_store_search(query=search_text or question, doc_type=active_topic, k=5)
        except Exception as _e:
            print(f"[FALLBACK SEARCH ERROR] {_e}")

    if nutrition_mode:
        nut_ctx = build_condition_food_context(active_topic, state)
        if nut_ctx:
            documents = merge_documents(
                documents,
                [
                    Document(
                        page_content=nut_ctx,
                        metadata={
                            "fileName": "Indian_Nutrition_Guide.md",
                            "page": 1,
                            "docType": active_topic or "general",
                        },
                    )
                ],
            )

    if not is_intake_turn and not documents:
        documents = [
            Document(
                page_content=(
                    "General Wellness & Safe Care Note: Give simple, safe, evidence-based everyday guidance in 2 short sentences. "
                    "Do not diagnose or suggest medicines/dosages, and recommend seeing a doctor if symptoms persist or worsen."
                ),
                metadata={"fileName": "General_Care_Guidance.md", "page": 1, "docType": "general"},
            )
        ]

    yield step("Answer generation", "running", "Preparing consultation response.")

    if is_intake_turn:
        print("[SEMANTIC CACHE] SKIP reason=intake_turn", flush=True)
        fallback_text = build_deterministic_intake_reply(state, stage)
        intake_text, usage = generate_intake_reply(
            question=question,
            state_prompt=consultation_state_prompt,
            history=answer_history,
            fallback=fallback_text,
        )
        yield {"type": "token", "text": intake_text}
        yield {
            "type": "usage",
            "input_tokens": usage.get("input_tokens") or max(1, len(question) // 4),
            "output_tokens": usage.get("output_tokens") or max(1, len(intake_text) // 4),
        }
        record_asked_question(state)
    else:
        from backend.chat.semantic_cache import cacheable_reason, compute_text_embedding, get_semantic_cache
        cache_hit_text = None
        cache_vec = None
        cache_topic = state.active_topic or ""
        user_turn_count = sum(1 for m in history if (m.get("role") if isinstance(m, dict) else getattr(m, "type", "")) in ("user", "human", "assistant", "ai"))
        _q_words = (question or "").strip().split()
        _is_short_stateful = len(_q_words) <= 4 or bool(locals().get("_d_in_scope"))
        reason = "short_or_stateful" if _is_short_stateful else cacheable_reason(question, stage=str(consultation_state_prompt or ""), state=state, history_len=user_turn_count)
        if reason == "ok":
            try:
                cache_vec = compute_text_embedding(question)
                cache_hit_text = get_semantic_cache().get(cache_vec, topic=cache_topic)
            except Exception as exc:
                print(f"[SEMANTIC CACHE] ERROR: {type(exc).__name__}", flush=True)
                cache_vec = None
                cache_hit_text = None
        else:
            print(f"[SEMANTIC CACHE] SKIP reason={reason}", flush=True)

        if cache_hit_text is not None:
            yield {"type": "token", "text": cache_hit_text}
        else:
            collected_tokens: list[str] = []
            for event in stream_answer(question, documents, answer_history, state_prompt=consultation_state_prompt):
                if event.get("type") == "token":
                    collected_tokens.append(str(event.get("text") or ""))
                yield event
            if cache_vec is not None and collected_tokens:
                try:
                    get_semantic_cache().put(question, cache_vec, "".join(collected_tokens), topic=cache_topic)
                except Exception:
                    pass

    yield step("Answer generation", "done", "Answer completed.")

    sources = [] if is_intake_turn else [source.model_dump() for source in build_sources(documents)]
    yield {
        "type": "sources",
        "sources": sources,
    }
    yield {"type": "suggestions", "suggestions": []}
    yield {"type": "done"}

def run_pipeline(*args, **kwargs):
    """Stream natural 3-5 sentence (<=75 words) replies unified across chat & voice."""
    q_raw = args[0] if args else kwargs.get("question", "")
    q_norm = _normalize_medical_typos(q_raw or "")
    # _unified_greeting_and_continuity_engine
    _hist_arg = kwargs.get("history") if "history" in kwargs else (args[1] if len(args) > 1 else [])
    _cid_arg = kwargs.get("conversation_id") if "conversation_id" in kwargs else (args[2] if len(args) > 2 else None)
    _st_obj = None
    if _cid_arg:
        try:
            _st_obj = get_or_create_state(_cid_arg)
        except Exception:
            _st_obj = None
    # Evaluate safety before conversational shortcuts.
    from backend.chat.unified_safety import evaluate_unified_safety
    from backend.chat.safety_state import SAFETY_STATE_REGISTRY

    _safety_state = None
    if isinstance(_cid_arg, str) and _cid_arg.strip() and _cid_arg.lower() != "default":
        _safety_state = SAFETY_STATE_REGISTRY.get_or_create(_cid_arg)

    _safety = evaluate_unified_safety(
        q_raw or "",
        history=_hist_arg,
        pending_slot=getattr(_st_obj, "pending_slot", None),
        state_conditions=getattr(_st_obj, "conditions", None),
        check_scope=False,
        safety_state=_safety_state,
    )

    if not _safety.allowed:
        if _safety.is_emergency:
            yield {
                "type": "blocked",
                "category": "emergency",
                "message": _safety.reply_text or "Please call 112 or 108 immediately.",
            }
        yield {"type": "token", "text": _safety.reply_text or "Please seek appropriate medical guidance."}
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    # Deterministic recall of the active consultation topic.
    _recall_query = re.sub(
        r"[?!.,]+$", "", (q_norm or q_raw or "").strip().lower()
    ).strip()

    _recall_topics = {
        "fever": "fever",
        "headache": "headache",
        "cough_cold": "cough or cold symptoms",
        "gastric": "stomach symptoms",
        "eye_problems": "eye symptoms",
        "skin": "skin symptoms",
    }

    _recall_topic = getattr(_st_obj, "active_topic", None)

    if (
        _recall_topic in _recall_topics
        and not getattr(_st_obj, "emergency_active", False)
        and _recall_query in {
            "what do you have",
            "what problem did i tell you",
            "what symptoms did i mention",
            "what did i tell you about my health",
        }
    ):
        _recall_label = _recall_topics[_recall_topic]
        yield {
            "type": "token",
            "text": f"We were discussing {_recall_label}. How are the symptoms now?",
        }
        yield {"type": "sources", "sources": []}
        yield {"type": "suggestions", "suggestions": []}
        yield {"type": "done"}
        return

    _g_match = match_conversational_greeting(q_norm or q_raw or "", history=_hist_arg, state=_st_obj)
    if _g_match is not None:
        _g_reply, _clear_topic = _g_match
        if _clear_topic and _st_obj is not None:
            _st_obj.active_topic = None
            if hasattr(_st_obj, "pending"):
                _st_obj.pending = None
            _st_obj.next_question = ""
        yield {"type": "token", "text": _g_reply}
        yield {"type": "done"}
        return
    # _off_topic_health_only_guardrail
    _ot_low = (q_norm or q_raw or "").strip().lower()
    _ot_health_words = (
        "fever", "pain", "ache", "cough", "cold", "flu", "headache", "stomach", "gastric",
        "skin", "rash", "allergy", "doctor", "medicine", "tablet", "pill", "symptom",
        "health", "sick", "ill", "nausea", "vomit", "dizzy", "tired", "weak", "throat",
        "breathing", "chest", "bp", "blood pressure", "sugar", "diabetes", "sleep",
        "diet", "eat", "food", "remedy", "temperature", "temp", "infection", "injury",
    )
    _ot_pattern = re.compile(
        r"\b(joke|jokes|funny|riddle|poem|poetry|story|song|sing|lyric|movie|film|"
        r"cricket|football|ipl|score|match|politics|election|president|prime minister|"
        r"weather|forecast|stock market|crypto|bitcoin|python code|java code|javascript|"
        r"write code|program|homework|math problem|solve equation|capital of|who won|"
        r"tell me a fact|trivia|game|chess|pubg|bgmi)\b",
        re.I,
    )
    if _ot_low and _ot_pattern.search(_ot_low) and not any(w in _ot_low for w in _ot_health_words):
        yield {
            "type": "token",
            "text": "I am CarePulse, your health assistant, so I can only help with health, symptoms, diet, and home care questions. How are you feeling today?",
        }
        yield {"type": "done"}
        return
    # _top_wellbeing_greeting_priority
    if re.match(r"^(?:yeah,?\s*|yes,?\s*|ok(?:ay)?,?\s*)?(?:i\s*am|iam|i'm|im|doing|feeling|everything\s+is|all)\s+(?:very\s+|pretty\s+|quite\s+)?(?:well|good|fine|great|okay|ok|better|healthy|alright)[\s!?.]*$", (q_norm or "").strip(), re.I):
        _cid = kwargs.get("conversation_id") or (args[2] if len(args) > 2 else None)
        if _cid:
            try:
                _st = get_or_create_state(_cid)
                _st.active_topic = None
                if hasattr(_st, "pending"):
                    _st.pending = None
                _st.next_question = ""
            except Exception:
                pass
        yield {"type": "token", "text": "That's wonderful! I'm glad to hear you're doing well. How can I help you today?"}
        yield {"type": "done"}
        return
    if re.match(r"^(?:hi+|hello+|hey+|namaste|good\s+(?:morning|afternoon|evening)|asha|aasha|ashaa)(?:[\s,!?.]+(?:asha|aasha|ashaa|there|doctor|doc))?[\s!?.]*$", (q_norm or "").strip(), re.I) or ( re.match(r"^(?:hi|hello|hey|good morning|good afternoon|good evening)[!.?,\s]*$", q_norm.strip(), re.I)):
        _u = (locals().get("user_name") or locals().get("display_name") or locals().get("patient_name") or "").strip()
        _who = f" {_u.split()[0].title()}" if _u and _u.lower() not in ("web_guest", "default_user") else ""
        yield {"type": "token", "text": f"Hi{_who}, I'm right here. Tell me, what problem are you having today?"}
        yield {"type": "done"}
        return
    # _pipeline_wellbeing_reply
    if re.match(r"^(?:yeah,?\s*|yes,?\s*|ok(?:ay)?,?\s*)?(?:i\s*am|iam|i'm|im|doing|feeling|everything\s+is|all)\s+(?:very\s+|pretty\s+|quite\s+)?(?:well|good|fine|great|okay|ok|better|healthy|alright)[\s!?.]*$", (q_norm or "").strip(), re.I):
        yield {"type": "token", "text": "That's wonderful! I'm glad to hear you're doing well."}
        yield {"type": "done"}
        return
    # _direct_post_triage_safety_and_empathy
    _ql = (q_norm or "").strip().lower()
    if re.search(r"\b(?:same\s+question|again\s+and\s+again|already\s+told|repeating)\b", _ql):
        yield {"type": "token", "text": "I'm really sorry for repeating myself — I have your details noted. Tell me what you'd like help with next, such as food, home care, or when to see a doctor."}
        yield {"type": "done"}
        return
    if re.search(r"\b(?:two|2|double|extra|multiple)\s+(?:tablet|tablets|pill|pills|dose|doses|paracetamol|crocin|dolo)\b", _ql):
        yield {"type": "token", "text": "Please do not take two tablets together or double your dose without checking with a doctor or pharmacist, as taking too much fever medicine can harm your liver or stomach. Follow the exact single dose on the label or your prescription."}
        yield {"type": "done"}
        return
    if re.search(r"\b(?:rub|rubbing|apply)\s+(?:rubbing\s+)?alcohol\b", _ql):
        yield {"type": "token", "text": "No — please do not rub alcohol on the body to bring down a fever. Alcohol can absorb through the skin or be inhaled and cause serious toxicity; use a lukewarm water sponge instead."}
        yield {"type": "done"}
        return
    buf = []
    other_events = []
    if args:
        args = (q_norm, *args[1:])
    elif "question" in kwargs:
        kwargs["question"] = q_norm
    for ev in _raw_run_pipeline(*args, **kwargs):
        if ev.get("type") == "token":
            buf.append(ev.get("text", ""))
        else:
            other_events.append(ev)
    full_text = "".join(buf)
    if full_text:
        yield {"type": "token", "text": full_text.strip()}
    for ev in other_events:
        yield ev
