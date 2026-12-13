"""intent_understanding.py - Understand direct health questions before stage shortcuts."""
from __future__ import annotations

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
]

FOOD_BY_TOPIC: dict[str, str] = {
    "fever": (
        "During a fever, eat light, easy-to-digest foods like warm rice kanji, soft idli, moong dal khichdi, "
        "vegetable soup, and fruits like papaya, orange, or pomegranate, and sip water, coconut water, or ORS often. "
        "Avoid oily, spicy, fried, and heavy foods."
    ),
    "headache": (
        "For a headache, stay well hydrated with plain water, coconut water, or buttermilk, and eat light, balanced meals "
        "like whole-wheat roti with dal, oats, banana, or a few soaked almonds. "
        "Avoid skipping meals, excess tea or coffee, and very salty or processed foods."
    ),
    "cold_cough": (
        "During a cold or cough, choose warm, soothing foods like pepper rasam, ginger-tulsi tea, warm moong dal soup, "
        "soft idli, or turmeric milk, and sip warm water. Avoid cold drinks, ice cream, and oily or fried snacks."
    ),
    "stomach": (
        "For stomach discomfort or acidity, eat bland, gentle foods like plain curd rice, soft moong dal khichdi, "
        "plain idli, ripe banana, or toast, and sip ORS or buttermilk. Avoid spicy, oily, sour, and outside junk food."
    ),
    "diabetes": (
        "For diabetes, focus on high-fiber, low-glycemic foods like ragi or jowar roti, leafy vegetables, dal, sprouts, "
        "plain curd, and small portions of whole fruits like guava or apple. Avoid sweets, sugary drinks, fruit juices, and maida."
    ),
    "skin": (
        "For skin allergy or rashes, eat fresh, simple home-cooked meals like rice, dal, seasonal vegetables, cucumber, "
        "and plenty of water. Avoid known trigger foods, very spicy dishes, and packaged snacks."
    ),
    "eye": (
        "For eye health and recovery, include vitamin-A and antioxidant-rich foods like carrots, leafy greens, papaya, "
        "eggs, and plenty of water. Avoid excessive sugary and deep-fried foods."
    ),
    "general": (
        "When you are unwell, stick to light, warm home-cooked meals like soft idli, moong dal khichdi, rice kanji, "
        "clear vegetable soup, and plenty of water or coconut water. Avoid oily, spicy, and heavy foods."
    ),
}

PROBLEM_BY_TOPIC: dict[str, str] = {
    "fever": (
        "A fever is usually your body's natural immune response to a common viral infection (such as seasonal flu) "
        "or a mild bacterial infection. Rest and stay hydrated, and see a doctor if it crosses 103°F, lasts more than 3 days, "
        "or comes with severe headache, rash, or trouble breathing."
    ),
    "headache": (
        "A common headache is most often linked to tension, dehydration, lack of sleep, eye strain, or sinus congestion. "
        "See a doctor urgently if it is sudden and severe, follows a head injury, or comes with fever, stiff neck, or vision changes."
    ),
    "cold_cough": (
        "Cold and cough symptoms are most commonly caused by a viral upper respiratory infection or mild throat irritation. "
        "See a doctor if you develop a high fever, chest pain, wheezing, or trouble breathing."
    ),
    "stomach": (
        "Stomach pain, gas, or loose motions are commonly caused by mild acidity, indigestion, or a short-term stomach bug. "
        "Seek medical care if you notice severe abdominal pain, persistent vomiting, blood in stool, or signs of dehydration."
    ),
    "diabetes": (
        "Fluctuating blood sugar can cause tiredness, frequent thirst, or dizziness and needs consistent meal timing and monitoring. "
        "Consult your doctor if readings stay persistently high or very low."
    ),
    "skin": (
        "Skin itching or rashes are commonly caused by a mild contact allergy, heat rash, or dry skin irritation. "
        "Get urgent medical care if a rash spreads rapidly or comes with fever or swelling of the lips or face."
    ),
    "eye": (
        "Redness or irritation in the eyes is commonly caused by mild strain, dryness, allergy, or viral conjunctivitis. "
        "See an eye doctor promptly if you have severe eye pain, blurred vision, or sensitivity to light."
    ),
    "general": (
        "Your symptoms point to a mild everyday health issue that usually improves with rest, hydration, and light food, "
        "though a doctor should evaluate you if symptoms worsen or persist."
    ),
}

REMEDY_BY_TOPIC: dict[str, str] = {
    "fever": "One simple remedy: place a cool, damp cotton cloth on your forehead for 10 minutes and rest in a well-ventilated room.",
    "headache": "One simple remedy: place a cool, damp cloth on your forehead and rest your eyes in a quiet, dark room for 15 minutes.",
    "cold_cough": "One simple remedy: inhale warm steam for 5 minutes or gargle with warm salt water to soothe your throat.",
    "stomach": "One simple remedy: sip warm water slowly or take a small glass of plain buttermilk with a pinch of roasted cumin.",
    "diabetes": "One simple habit: take a gentle 10 to 15 minute walk after meals to help keep post-meal blood sugar steady.",
    "skin": "One simple remedy: apply a cool compress or plain aloe vera gel gently on the itchy area and wear loose cotton clothes.",
    "eye": "One simple remedy: rest your eyes away from screens and place a clean, cool damp cloth over closed eyelids for 10 minutes.",
    "general": "One simple remedy: rest comfortably and sip warm water or ORS slowly to stay hydrated.",
}

_FOOD_Q_RE = re.compile(
    r"\b(?:suggest\s+food|what\s+(?:can|should|am|do)?\s*i\s+eat|what\s+to\s+eat|"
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
    r"\b(?:home\s+remedy|remedy\s+(?:for|during|in)|natural\s+remedy|how\s+to\s+(?:reduce|relieve|cure|stop))\b",
    re.I,
)

_YES_NO_ONLY_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|please|go\s+ahead|tell\s+me|no|nope|nah|not\s+really|nothing\s+else)[\s!?.]*$",
    re.I,
)


def detect_topic_in_text(text: str, fallback_topic: Optional[str] = None) -> str:
    low = (text or "").strip()
    for topic, pat in _TOPIC_PATTERNS:
        if pat.search(low):
            return topic
    return fallback_topic or "general"


def extract_temp_f(text: str) -> Optional[str]:
    m = re.search(r"\b(9[7-9](?:\.\d)?|10[0-6](?:\.\d)?)\s*(?:°?\s*[fF]|degrees?|fever)?\b", text or "")
    return f"{m.group(1)}°F" if m else None


def resolve_direct_question(text: str, current_topic: Optional[str] = None) -> tuple[Optional[str], Optional[str], str]:
    """
    Returns (intent_type, direct_reply, resolved_topic).
    intent_type is one of: 'food_query', 'problem_query', 'remedy_query', 'open_question', or None.
    """
    clean = (text or "").strip()
    if not clean or _YES_NO_ONLY_RE.match(clean):
        return None, None, current_topic or "general"

    topic = detect_topic_in_text(clean, fallback_topic=current_topic)

    if _FOOD_Q_RE.search(clean):
        food_ans = FOOD_BY_TOPIC.get(topic, FOOD_BY_TOPIC["general"])
        return "food_query", food_ans, topic

    if _PROBLEM_Q_RE.search(clean):
        temp = extract_temp_f(clean)
        base = PROBLEM_BY_TOPIC.get(topic, PROBLEM_BY_TOPIC["general"])
        if topic == "fever" and temp:
            base = (
                f"A temperature of {temp} is a moderate fever, most commonly caused by a viral infection "
                f"(such as seasonal flu) or a mild bacterial infection as your body fights off germs. "
                f"Rest and stay hydrated, and see a doctor if it crosses 103°F or lasts more than 3 days."
            )
        return "problem_query", f"{base} Would you like me to share the solution?", topic

    if _REMEDY_Q_RE.search(clean):
        rem_ans = REMEDY_BY_TOPIC.get(topic, REMEDY_BY_TOPIC["general"])
        return "remedy_query", rem_ans, topic

    # Any other explicit question (ends with '?' or starts with question word) should not be hijacked by yes/no stages
    if "?" in clean or re.match(r"^(?:what|why|how|when|which|who|can|could|should|is|are|do|does|tell|explain)\b", clean, re.I):
        return "open_question", None, topic

    return None, None, topic
