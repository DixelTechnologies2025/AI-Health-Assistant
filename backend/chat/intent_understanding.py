# intent_understanding.py - Understand exact user question first (time-based food, 1 remedy, disease-specific)
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Optional

_TOPIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("fever", re.compile(r"\b(?:fever|high\s+temp(?:erature)?|jwaram|bukhar|10[0-5](?:\.\d)?)\b", re.I)),
    ("headache", re.compile(r"\b(?:head\s*ache|migraine|head\s+pain|thalainoppi|tala\s*noppi)\b", re.I)),
    ("cold_cough", re.compile(r"\b(?:cold|cough|sore\s+throat|runny\s+nose|blocked\s+nose|sneezing|throat\s+pain)\b", re.I)),
    ("stomach", re.compile(r"\b(?:stomach|gastric|acidity|gas|indigestion|loose\s+motion|diarrh(?:o)?ea|constipation|vomit(?:ing)?|nausea)\b", re.I)),
    ("diabetes", re.compile(r"\b(?:diabetes|diabetic|blood\s+sugar|sugar\s+level|high\s+sugar)\b", re.I)),
    ("skin", re.compile(r"\b(?:skin|rash|allergy|itching|itchy|hives|eczema|acne|pimple)\b", re.I)),
    ("eye", re.compile(r"\b(?:eye|eyes|red\s+eye|eye\s+pain|watery\s+eye|conjunctivitis)\b", re.I)),
    ("bp", re.compile(r"\b(?:high\s+bp|low\s+bp|blood\s+pressure|hypertension|\bbp\b)\b", re.I)),
    ("body_pain", re.compile(r"\b(?:body\s+pain|muscle\s+pain|joint\s+pain|back\s+pain|body\s+ache|fatigue)\b", re.I)),
]

TIME_FOOD_BY_TOPIC: dict[str, dict[str, str]] = {
    "fever": {
        "morning": "For this morning with a fever, have soft idli or thin ragi porridge with warm water.",
        "afternoon": "For this afternoon with a fever, have warm moong dal khichdi and sip ORS.",
        "evening": "For this evening with a fever, have warm rice kanji or clear moong dal soup.",
        "night": "For tonight with a fever, have soft moong dal khichdi with warm water.",
    },
    "headache": {
        "morning": "For this morning with a headache, have warm oats or soaked almonds with plain water.",
        "afternoon": "For this afternoon with a headache, have light roti with dal and fresh buttermilk.",
        "evening": "For this evening with a headache, have a ripe banana and a glass of coconut water.",
        "night": "For tonight with a headache, have light vegetable khichdi and warm water.",
    },
    "cold_cough": {
        "morning": "For this morning with a cold or cough, have soft idli with warm pepper rasam.",
        "afternoon": "For this afternoon with a cold or cough, have warm rice with pepper rasam or dal soup.",
        "evening": "For this evening with a cold or cough, sip warm ginger-tulsi tea or clear soup.",
        "night": "For tonight with a cold or cough, have warm vegetable soup and a cup of turmeric milk.",
    },
    "stomach": {
        "morning": "For this morning with stomach trouble, have plain soft idli or a ripe banana.",
        "afternoon": "For this afternoon with stomach trouble, have plain curd rice with a pinch of salt.",
        "evening": "For this evening with stomach trouble, sip plain buttermilk or ORS slowly.",
        "night": "For tonight with stomach trouble, have light moong dal khichdi or plain rice kanji.",
    },
    "diabetes": {
        "morning": "For this morning with diabetes, have vegetable oats or two moong dal chillas.",
        "afternoon": "For this afternoon with diabetes, have ragi or jowar roti with dal and leafy greens.",
        "evening": "For this evening with diabetes, have roasted chana or a small bowl of sprouts.",
        "night": "For tonight with diabetes, have two phulkas with sauteed vegetables and plain curd.",
    },
    "skin": {
        "morning": "For this morning with a skin allergy, have plain poha or oats with plenty of water.",
        "afternoon": "For this afternoon with a skin allergy, have simple home rice, dal, and cucumber.",
        "evening": "For this evening with a skin allergy, have fresh papaya or coconut water.",
        "night": "For tonight with a skin allergy, have light roti with bottle gourd curry.",
    },
    "eye": {
        "morning": "For this morning for eye care, have fresh papaya or a spinach omelette with water.",
        "afternoon": "For this afternoon for eye care, have dal with leafy greens and carrot salad.",
        "evening": "For this evening for eye care, have fresh carrot slices or amla with water.",
        "night": "For tonight for eye care, have light vegetable dalia with steamed greens.",
    },
    "bp": {
        "morning": "For this morning for blood pressure, have unsalted oats with banana and soaked almonds.",
        "afternoon": "For this afternoon for blood pressure, have low-salt dal, brown rice, and green salad.",
        "evening": "For this evening for blood pressure, have coconut water or a fresh guava.",
        "night": "For tonight for blood pressure, have two low-salt phulkas with steamed lauki curry.",
    },
    "body_pain": {
        "morning": "For this morning with body pain, have warm ragi porridge or soft eggs with water.",
        "afternoon": "For this afternoon with body pain, have warm khichdi with ghee and spinach dal.",
        "evening": "For this evening with body pain, sip warm turmeric milk or vegetable soup.",
        "night": "For tonight with body pain, have light dal rice with steamed vegetables.",
    },
}

SINGLE_REMEDY_BY_TOPIC: dict[str, str] = {
    "fever": "One simple remedy: place a cool, damp cloth on your forehead for 10 minutes and rest.",
    "headache": "One simple remedy: rest your eyes in a dark room with a cool cloth on your forehead.",
    "cold_cough": "One simple remedy: inhale warm steam for 5 minutes or gargle with warm salt water.",
    "stomach": "One simple remedy: sip warm water slowly or take plain buttermilk with roasted cumin.",
    "diabetes": "One simple habit: take a gentle 10-minute walk after your meal to steady blood sugar.",
    "skin": "One simple remedy: apply a cool damp compress or plain aloe vera gel on the itchy area.",
    "eye": "One simple remedy: rest away from screens and place a clean cool cloth over closed eyes.",
    "bp": "One simple remedy: sit quietly and take slow, deep breaths for 5 minutes to relax.",
    "body_pain": "One simple remedy: apply a warm compress to the aching muscles for 10 minutes and rest.",
}

PROBLEM_BY_TOPIC: dict[str, str] = {
    "fever": (
        "A fever is usually your body fighting a viral infection like seasonal flu or a mild bacterial infection. "
        "See a doctor if it crosses 103F or lasts over 3 days."
    ),
    "headache": (
        "A headache is most often linked to tension, dehydration, poor sleep, eye strain, or sinus pressure. "
        "See a doctor urgently if it is sudden and severe or comes with fever or stiff neck."
    ),
    "cold_cough": (
        "Cold and cough are commonly caused by a viral upper respiratory infection or throat irritation. "
        "See a doctor if you get a high fever, chest pain, or trouble breathing."
    ),
    "stomach": (
        "Stomach pain, gas, or loose motions are commonly caused by acidity, indigestion, or a mild stomach bug. "
        "Seek medical care for severe pain, persistent vomiting, or dehydration."
    ),
    "diabetes": (
        "Fluctuating blood sugar can cause tiredness, frequent thirst, or dizziness and needs steady meal timing. "
        "Consult your doctor if readings stay persistently high or very low."
    ),
    "skin": (
        "Skin itching or rashes are commonly caused by a contact allergy, heat rash, or dry skin irritation. "
        "Get urgent care if a rash spreads fast or causes lip or face swelling."
    ),
    "eye": (
        "Redness or eye irritation is commonly caused by dryness, screen strain, allergy, or viral conjunctivitis. "
        "See an eye doctor promptly for severe pain or blurred vision."
    ),
    "bp": (
        "Blood pressure shifts can be linked to stress, high salt intake, dehydration, or missed medication. "
        "Seek medical care if readings stay very high or come with chest pain or dizziness."
    ),
    "body_pain": (
        "Body or muscle pain is commonly linked to viral fatigue, dehydration, or physical strain. "
        "See a doctor if pain is severe, localized with swelling, or lasts several days."
    ),
}

_FOOD_Q_RE = re.compile(
    r"\b(?:suggest(?:ing)?\s+(?:any\s+)?food|what\s+(?:can|should|am|do)?\s*i\s+eat|what\s+to\s+eat|"
    r"food\s+(?:during|for|in|when)|foods\s+(?:during|for|in)|diet\s+(?:during|for|in)|"
    r"eat\s+(?:during|for|in|when)|meal\s+(?:during|for|in))\b",
    re.I,
)

_PROBLEM_Q_RE = re.compile(
    r"\b(?:what\s+is\s+(?:the|my)\s+problem|what'?s\s+(?:the|my)\s+problem|what\s+problem|"
    r"why\s+(?:do\s+i\s+have|am\s+i\s+having)|cause\s+of|what\s+happened|"
    r"is\s+it\s+serious|what\s+does\s+\d+\s*(?:fever|temp)?\s*mean)\b",
    re.I,
)

_REMEDY_Q_RE = re.compile(
    r"\b(?:home\s+remedy|remedy\s+(?:for|during|in)|natural\s+remedy|simple\s+remedy|"
    r"suggest(?:ing)?\s+(?:any\s+)?(?:home\s+)?remedy|how\s+to\s+(?:reduce|relieve|cure|stop))\b",
    re.I,
)

_UNLISTED_COND_RE = re.compile(
    r"\b(?:during|for|in|with)\s+(?:a\s+|an\s+|my\s+)?([a-z][a-z\s]{2,25})\b",
    re.I,
)

_GENERIC_NOUNS = {"me", "now", "today", "tonight", "morning", "afternoon", "evening", "night", "breakfast", "lunch", "dinner", "health", "this", "that", "it"}

_YES_NO_ONLY_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|please|go\s+ahead|tell\s+me|no|nope|nah|not\s+really|nothing\s+else)[\s!?.]*$",
    re.I,
)


def current_time_slot_ist() -> str:
    h = datetime.now(timezone(timedelta(hours=5, minutes=30))).hour
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 17:
        return "afternoon"
    if 17 <= h < 21:
        return "evening"
    return "night"


def detect_explicit_topic(text: str) -> Optional[str]:
    low = (text or "").strip()
    for topic, pat in _TOPIC_PATTERNS:
        if pat.search(low):
            return topic
    return None


def detect_topic_in_text(text: str, fallback_topic: Optional[str] = None) -> Optional[str]:
    found = detect_explicit_topic(text)
    if found:
        return found
    return fallback_topic


def _has_unlisted_condition(text: str) -> bool:
    for m in _UNLISTED_COND_RE.finditer(text or ""):
        phrase = re.sub(r"[^a-z\s]", "", m.group(1).lower()).strip()
        if phrase and phrase not in _GENERIC_NOUNS and not all(w in _GENERIC_NOUNS for w in phrase.split()):
            return True
    return False


def extract_temp_f(text: str) -> Optional[str]:
    m = re.search(r"\b(9[7-9](?:\.\d)?|10[0-6](?:\.\d)?)\s*(?:°?\s*[fF]|degrees?|fever)?\b", text or "")
    return f"{m.group(1)}°F" if m else None


def resolve_direct_question(
    text: str,
    current_topic: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    # Returns (intent_type, direct_reply, resolved_topic, llm_hint)
    clean = (text or "").strip()
    if not clean or _YES_NO_ONLY_RE.match(clean):
        return None, None, current_topic, None

    explicit = detect_explicit_topic(clean)
    unlisted = (explicit is None) and _has_unlisted_condition(clean)
    topic = explicit if explicit else (None if unlisted else (current_topic if current_topic in TIME_FOOD_BY_TOPIC else None))
    slot = current_time_slot_ist()

    if _FOOD_Q_RE.search(clean):
        if topic and topic in TIME_FOOD_BY_TOPIC:
            return "food_query", TIME_FOOD_BY_TOPIC[topic][slot], topic, None
        hint = (
            f"STRICT INSTRUCTION: First understand the exact disease or symptom in the user's question: '{clean}'. "
            f"Give ONLY ONE time-based Indian food suggestion specifically for {slot} tailored to that exact condition "
            "(1 short sentence, under 20 words). Do NOT list multiple meals, do NOT give a generic fever answer, and do NOT give remedies."
        )
        return "food_query", None, None, hint

    if _REMEDY_Q_RE.search(clean):
        if topic and topic in SINGLE_REMEDY_BY_TOPIC:
            return "remedy_query", SINGLE_REMEDY_BY_TOPIC[topic], topic, None
        hint = (
            f"STRICT INSTRUCTION: First understand the exact disease or symptom in the user's question: '{clean}'. "
            "Give ONLY ONE simple, safe home remedy tailored specifically to that exact condition in 1 short sentence (under 18 words). "
            "Do NOT give multiple remedies, food lists, or a generic answer."
        )
        return "remedy_query", None, None, hint

    if _PROBLEM_Q_RE.search(clean):
        temp = extract_temp_f(clean)
        if topic == "fever" and temp:
            ans = (
                f"A {temp} temperature is a moderate fever, usually from a viral infection like flu or a mild bacterial infection. "
                "Would you like me to share the solution?"
            )
            return "problem_query", ans, "fever", None
        if topic and topic in PROBLEM_BY_TOPIC:
            return "problem_query", f"{PROBLEM_BY_TOPIC[topic]} Would you like me to share the solution?", topic, None
        hint = (
            f"STRICT INSTRUCTION: First understand the exact symptom or health question: '{clean}'. "
            "Explain the likely cause clearly in 1 to 2 short sentences specific to that exact condition, then ask if they want the solution."
        )
        return "problem_query", None, None, hint

    if "?" in clean or re.match(r"^(?:what|why|how|when|which|who|can|could|should|is|are|do|does|tell|explain)\b", clean, re.I):
        hint = (
            f"STRICT INSTRUCTION: First understand exactly what the user asked: '{clean}'. "
            "Answer that exact question directly in 1 to 2 clear, condition-specific sentences without repeating generic templates."
        )
        return "open_question", None, topic, hint

    return None, None, topic, None
