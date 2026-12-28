# intent_understanding.py - Understand greeting/smalltalk, direct questions, ASR numbers, and condition-specific guidance first
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Optional

_TOPIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("fever", re.compile(r"\b(?:fever|high\s+temp(?:erature)?|jwaram|bukhar|10[0-5](?:\.\d)?)\b", re.I)),
    ("headache", re.compile(r"\b(?:head\s*ache|migraine|head\s+pain|thalainoppi|tala\s*noppi)\b", re.I)),
    ("cold_cough", re.compile(r"\b(?:cold|cough|sore\s+throat|runny\s+nose|blocked\s+nose|sneezing|throat\s+pain)\b", re.I)),
    ("stomach", re.compile(r"\b(?:stomach|gastric|acidity|gas|indigestion|loose\s+motion|diarrh(?:o)?ea|constipation|vomit(?:ing)?|nausea)\b", re.I)),
    ("skin", re.compile(r"\b(?:skin|rash|itching|itchy|hives|eczema|acne|pimple)\b", re.I)),
    ("eye", re.compile(r"\b(?:eye|eyes|red\s+eye|eye\s+pain|watery\s+eye|conjunctivitis)\b", re.I)),
    ("bp", re.compile(r"\b(?:high\s+bp|low\s+bp|blood\s+pressure|hypertension|\bbp\b)\b", re.I)),
    ("body_pain", re.compile(r"\b(?:body\s+pain|muscle\s+pain|joint\s+pain|back\s+pain|body\s+ache|fatigue)\b", re.I)),
]

_SAFETY_BYPASS_RE = re.compile(
    r"\b(?:kidney|renal|dialysis|heart\s+attack|chest\s+pain|trouble\s+breathing|shortness\s+of\s+breath|"
    r"pregnan(?:t|cy)|medicine|tablet|dosage|dose|paracetamol|dolo|ibuprofen|antibiotic|insulin|restriction)\b",
    re.I,
)

_SPOKEN_TEMP_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:one|won)\s+(?:not|naught|nought|zero|oh)\s+zero\b", re.I), "100°F"),
    (re.compile(r"\b(?:one|won)\s+(?:not|naught|nought|zero|oh)\s+(?:one|won)\b", re.I), "101°F"),
    (re.compile(r"\b(?:one|won)\s+(?:not|naught|nought|zero|oh)\s+(?:two|to|too)\b", re.I), "102°F"),
    (re.compile(r"\b(?:one|won)\s+(?:not|naught|nought|zero|oh)\s+three\b", re.I), "103°F"),
    (re.compile(r"\b(?:one|won)\s+(?:not|naught|nought|zero|oh)\s+(?:four|for)\b", re.I), "104°F"),
    (re.compile(r"\b(?:one|won)\s+(?:not|naught|nought|zero|oh)\s+five\b", re.I), "105°F"),
    (re.compile(r"\bninety[\s-]+nine\b", re.I), "99°F"),
]

_FAMILY_SUBJ_RE = re.compile(
    r"\bmy\s+(mother|mom|mama|amma|father|dad|nanna|son|daughter|child|baby|wife|husband|brother|sister|grandmother|grandfather)\b",
    re.I,
)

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
    'fever': 'Rest, wear light clothes and drink water if you have no fluid restrictions.',
    'headache': 'Rest in a quiet, dim room and drink water if allowed.',
    'cold_cough': 'Rest and drink warm fluids if allowed.',
    'stomach': 'Sip water and eat small, light meals if you can.',
    'diabetes': "Check your blood sugar and follow your doctor's care plan; home remedies cannot replace treatment.",
    'skin': 'Avoid scratching and gently clean the affected skin.',
    'eye': 'Rest your eyes and avoid rubbing them.',
    'bp': 'Sit quietly and recheck your blood pressure after resting.',
    'body_pain': 'Rest your sore muscles and avoid heavy activity.',
}

ACTION_SOLUTION_BY_TOPIC: dict[str, str] = {
    "fever": "rest in a cool room, sip water or ORS often, and use a lukewarm sponge; see a doctor if fever crosses 103°F or lasts over 3 days.",
    "headache": "rest in a quiet, dim room, drink plenty of plain water, and avoid screens; see a doctor if it is sudden, severe, or lasts over 2 days.",
    "cold_cough": "rest well, sip warm fluids if allowed; see a doctor if high fever, wheezing, or trouble breathing develops.",
    "stomach": "sip water or ORS in small amounts, eat only light bland food, and rest; see a doctor for severe pain, repeated vomiting, or dehydration.",
    "diabetes": "check blood sugar, keep meal timing steady with high-fiber foods, and stay hydrated; consult a doctor if readings stay persistently high or low.",
    "skin": "keep the area clean and cool, avoid scratching or triggers, and wear loose cotton; seek urgent care if swelling or spreading rash appears.",
    "eye": "rest eyes away from screens, avoid rubbing them, and rinse gently with clean cool water; see an eye doctor for severe pain or blurred vision.",
    "bp": "sit calmly, avoid salty foods, stay hydrated, and recheck blood pressure after resting; seek medical care if readings stay very high or dizziness occurs.",
    "body_pain": "rest the sore muscles, drink enough water or ORS, and use a gentle warm compress; see a doctor if pain is severe or lasts over 3 days.",
}

PROBLEM_BY_TOPIC: dict[str, str] = {
    'fever': 'Fever can be caused by infections or other health problems; the exact cause needs more information.',
    'headache': 'Headaches can be caused by stress, poor sleep, dehydration or other health problems.',
    'cold_cough': 'Cough and cold symptoms may come from infections, allergies or irritation.',
    'stomach': 'Stomach problems may come from indigestion, infections or other causes.',
    'diabetes': 'Blood sugar changes can be related to food, illness, activity or medicines.',
    'skin': 'Skin problems may come from allergies, irritation or infections.',
    'eye': 'Eye problems may come from irritation, allergies, infection or other causes.',
    'bp': 'Blood pressure can change due to stress, activity, medicines or health problems.',
    'body_pain': 'Body pain may come from muscle strain, infections or other health problems.',
}

_FOOD_Q_RE = re.compile(
    r"\b(?:suggest(?:ing)?\s+(?:any\s+|to\s+)?food|what\s+(?:can|should|am|do)?\s*i\s+eat|what\s+to\s+eat|"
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
    r"\b(?:home\s+remed(?:y|ies)|remed(?:y|ies)\s+(?:for|during|in)|natural\s+remed(?:y|ies)|"
    r"simple\s+remed(?:y|ies)|suggest(?:ing)?\s+(?:any\s+|to\s+)?(?:home\s+)?remed(?:y|ies)|"
    r"what\s+(?:is\s+the\s+|are\s+the\s+)?(?:home\s+)?remed(?:y|ies)|any\s+(?:home\s+)?remed(?:y|ies)|"
    r"give\s+(?:me\s+)?(?:a\s+|one\s+)?(?:home\s+)?remed(?:y|ies)|how\s+to\s+(?:reduce|relieve|cure|stop))\b",
    re.I,
)

_REMEDY_NEG_RE = re.compile(r"\b(?:no|not|don'?t\s+want|skip)\s+(?:any\s+)?(?:home\s+)?remed", re.I)

_ACTION_Q_RE = re.compile(
    r"\b(?:what\s+(?:should|can|do|shall|must)\s+i\s+do|what\s+to\s+do|"
    r"what\s+i\s+(?:am|should|can)\s+do(?:ing)?|what\s+am\s+i\s+do(?:ing)?|"
    r"what\s+do\s+i\s+do|how\s+(?:should|can)\s+i\s+(?:treat|handle|manage|care))\b",
    re.I,
)


# Expanded natural English question variants.
_FOOD_Q_RE = re.compile(
    _FOOD_Q_RE.pattern
    + r"|\b(?:suggest|recommend|give|tell)\s+(?:me\s+)?(?:some\s+|any\s+|healthy\s+|suitable\s+)?(?:foods?|diet|meals?)\b"
    + r"|\bwhat\s+i\s+(?:am|can|should)\s+eat\b"
    + r"|\bwhich\s+foods?\s+(?:can|should)\s+i\s+eat\b",
    re.I,
)

_PROBLEM_Q_RE = re.compile(
    _PROBLEM_Q_RE.pattern
    + r"|\bwhat\s+(?:could|might|can|would)\s+be\s+(?:the\s+)?(?:reason|cause)\b"
    + r"|\bwhy\s+(?:is\s+)?(?:this|it)\s+happening\b"
    + r"|\bwhat\s+(?:is|are)\s+the\s+(?:reason|reasons|causes?)\b",
    re.I,
)

_REMEDY_Q_RE = re.compile(
    _REMEDY_Q_RE.pattern
    + r"|\b(?:suggest|give|recommend|tell)\s+(?:me\s+)?(?:some\s+|any\s+)?(?:natural\s+|home\s+)?remed(?:y|ies|is)\b"
    + r"|\b(?:any|natural|home)\s+remedis\b",
    re.I,
)

_ACTION_Q_RE = re.compile(
    _ACTION_Q_RE.pattern
    + r"|\b(?:tell|give|suggest)\s+(?:me\s+)?(?:the\s+|a\s+|some\s+)?solutions?\b"
    + r"|\bhow\s+(?:can|do|should)\s+i\s+get\s+relief\b"
    + r"|\bhow\s+can\s+i\s+feel\s+better\b",
    re.I,
)

_SMALLTALK_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"^\s*(?:what\s+(?:are|r)\s+(?:you|u)\s+doing|whatcha\s+doing|what'?s\s+up)\s*[?!.]*\s*$", re.I),
        "I'm right here, ready to help you with any health questions, food ideas, or home remedies. How are you feeling today?",
    ),
    (
        re.compile(r"^\s*(?:how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?|how\s+is\s+it\s+going)\s*[?!.]*\s*$", re.I),
        "I'm doing great, thank you for asking! How are you feeling today?",
    ),
    (
        re.compile(r"^\s*(?:who\s+(?:are|r)\s+(?:you|u)|what\s+is\s+your\s+name|what'?s\s+your\s+name)\s*[?!.]*\s*$", re.I),
        "I'm CarePulse AI, your personal health assistant. How can I help you today?",
    ),
    (
        re.compile(r"^\s*(?:are\s+you\s+there|you\s+there|hello\s+are\s+you\s+there)\s*[?!.]*\s*$", re.I),
        "Yes, I'm right here with you. Tell me, how can I help today?",
    ),
]

_UNLISTED_COND_RE = re.compile(
    r"\b(?:during|for|in|with)\s+(?:a\s+|an\s+|my\s+)?([a-z][a-z\s]{2,25})\b",
    re.I,
)

_GENERIC_NOUNS = {
    "me", "now", "today", "tonight", "morning", "afternoon", "evening", "night",
    "breakfast", "lunch", "dinner", "health", "this", "that", "it",
}

_YES_NO_ONLY_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|please|go\s+ahead|tell\s+me|no|nope|nah|not\s+really|nothing\s+else)[\s!?.]*$",
    re.I,
)


_ASR_MISWORD_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(9[7-9](?:\.\d)?|10[0-6](?:\.\d)?)\s*(?:decrease|decree|decrees|degree|degrees)\b", re.I), r"\1"),
    (re.compile(r"\b(?:yes[,\s]+)?giu\b\??", re.I), "yes give"),
    (re.compile(r"\b(?:wester\s+day|west\s+today|yester\s+day)\b", re.I), "yesterday"),
    (re.compile(r"\b(?:feaver|fiver)\b", re.I), "fever"),
    (re.compile(r"\b(have\s+a|having|during|for|with|got)\s+fewer\b", re.I), r"\1 fever"),
    (re.compile(r"\b(?:head\s+deck|hedache|head\s+ache)\b", re.I), "headache"),
    (re.compile(r"\b(cold\s+and|have\s+a|having|during|for)\s+(?:calf|cuff|kaf)\b", re.I), r"\1 cough"),
    (re.compile(r"\b(?:calf|cuff|kaf)\s+and\s+cold\b", re.I), "cough and cold"),
    (re.compile(r"\b(?:remady|ramadi|ramady|remedie)\b", re.I), "remedy"),
    (re.compile(r"\b(?:kanjee|congee)\b", re.I), "kanji"),
    (re.compile(r"\b(?:stomac|stomak)\b", re.I), "stomach"),
    (re.compile(r"\b(?:paracitamol|paracetmol)\b", re.I), "paracetamol"),
    (re.compile(r"\b(?:suggest\s+to|suggesting\s+to)\s+(home\s+remedy|food)\b", re.I), r"suggest \1"),
]


def normalize_spoken_health_text(text: str) -> str:
    out = (text or "").strip()
    for pat, repl in _SPOKEN_TEMP_MAP:
        out = pat.sub(repl.rstrip(chr(176) + "F"), out)
    out = re.sub(r"(?<=\d)\s*(?:degrees?|decrees?)\s+(?=fahrenheit|celsius|[fc]\b)", " ", out, flags=re.I)
    for pat, repl in _ASR_MISWORD_FIXES:
        out = pat.sub(repl, out)
    return out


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
    low = normalize_spoken_health_text(text)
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
    norm = normalize_spoken_health_text(text)
    m = re.search(r"\b(9[7-9](?:\.\d)?|10[0-6](?:\.\d)?)\s*(?:°?\s*[fF]|degrees?|fever)?\b", norm)
    return f"{m.group(1)}°F" if m else None


def resolve_direct_question(
    text: str,
    current_topic: Optional[str] = None,
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    clean = normalize_spoken_health_text(text)
    if not clean or _YES_NO_ONLY_RE.match(clean):
        return None, None, current_topic, None

    # Step 1: Natural small talk (only when no symptom is mentioned)
    if detect_explicit_topic(clean) is None:
        for pat, reply in _SMALLTALK_RULES:
            if pat.match(clean):
                return "smalltalk", reply, current_topic, None

    # Step 2: Do not override clinical safety / special-population checks
    if _SAFETY_BYPASS_RE.search(clean):
        return None, None, current_topic, None

    # Translate dialogue topics to intent lookup keys.
    topic_aliases = {
        "eye_problem": "eye",
        "eye_problems": "eye",
        "gastric": "stomach",
        "cough_cold": "cold_cough",
    }
    original_topic = current_topic
    current_topic = topic_aliases.get(current_topic, current_topic)

    explicit = detect_explicit_topic(clean)
    unlisted = (explicit is None) and not current_topic and _has_unlisted_condition(clean)
    topic = explicit if explicit else (None if unlisted else (current_topic if current_topic in TIME_FOOD_BY_TOPIC else None))
    slot = current_time_slot_ist()

    # Context-sensitive requests must not receive unrelated fixed answers.
    low = clean.lower().replace(chr(8217), "'")

    food_preference = re.search(
        r"\b(?:suggest|recommend|give|tell)\s+"
        r"(?:me\s+)?(?:some\s+|any\s+)?"
        r"(?:healthy|suitable|another|alternative|different)\s+"
        r"(?:food|foods|meal|meals|diet)\b"
        r"|\b(?:i\s+)?(?:don't|dont|do not)\s+have\s+"
        r"(?:that|this|the)\s+food\b"
        r"|\b(?:another|alternative|different)\s+food\b",
        low,
    )

    if food_preference:
        return (
            "food_query", None, topic,
            "Understand the user's food preference or availability. "
            "Use the current patient context and dietary restrictions. "
            "If the previous food is unavailable, suggest a different "
            "suitable food. Do not repeat the unavailable suggestion."
        )

    if _REMEDY_NEG_RE.search(low):
        return (
            "open_question", None, current_topic,
            "Respect the user's preference. Do not suggest unwanted "
            "home remedies or repeatedly offer them."
        )

    if re.search(
        r"\b(?:not|never)\s+(?:feeling\s+)?better\b"
        r"|\b(?:feel|feeling)\s+(?:worse|the same)\b",
        low,
    ):
        return (
            "open_question", None, current_topic,
            "The user has not recovered. Acknowledge their condition "
            "calmly and assess relevant symptoms without assuming "
            "improvement or repeating known questions."
        )

    matched_topics = [
        name for name, pattern in _TOPIC_PATTERNS
        if pattern.search(clean)
    ]

    if len(matched_topics) > 1 and (
        _FOOD_Q_RE.search(clean)
        or _REMEDY_Q_RE.search(clean)
        or _ACTION_Q_RE.search(clean)
        or _PROBLEM_Q_RE.search(clean)
    ):
        return (
            "open_question", None, current_topic,
            "Consider all reported conditions together. "
            "Answer the actual question and respect relevant "
            "medical and dietary restrictions. "
            "Do not ignore a condition or assume a diagnosis."
        )

    if explicit is None and _has_unlisted_condition(clean):
        if (
            _FOOD_Q_RE.search(clean)
            or _ACTION_Q_RE.search(clean)
            or _REMEDY_Q_RE.search(clean)
            or _PROBLEM_Q_RE.search(clean)
        ):
            return (
                "open_question", None, None,
                "Answer the condition explicitly requested by the user. "
                "Do not substitute an unrelated previous condition. "
                "Ask a short clarification only when necessary."
            )


    # Step 3: Respect explicitly requested meal times.
    if _FOOD_Q_RE.search(clean):
        requested_meals = [
            meal for meal in ("breakfast", "lunch", "dinner")
            if re.search(r"\b" + meal + r"\b", clean, re.I)
        ]

        if requested_meals:
            meals = ", ".join(requested_meals)
            hint = (
                f"Answer the requested meals: {meals}. "
                "Use the patient's reported condition and dietary restrictions. "
                "Give a practical food suggestion for every requested meal. "
                "Use short complete sentences, not Markdown tables. "
                "Do not restrict the answer to the current time. "
                "Do not invent medical facts or claim that food cures illness."
            )
            return "food_query", None, topic, hint

        if topic and topic in TIME_FOOD_BY_TOPIC:
            return "food_query", TIME_FOOD_BY_TOPIC[topic][slot], topic, None
        hint = (
            f"STRICT INSTRUCTION: First understand the exact disease or symptom in the user's question: '{clean}'. "
            f"Give ONLY ONE time-based Indian food suggestion specifically for {slot} tailored to that exact condition "
            "(1 short sentence, under 20 words). Do NOT list multiple meals, do NOT give a generic fever answer, and do NOT give remedies."
        )
        return "food_query", None, None, hint

    # Step 4: Direct single home remedy question
    if _REMEDY_Q_RE.search(clean) and not _REMEDY_NEG_RE.search(clean):
        if topic and topic in SINGLE_REMEDY_BY_TOPIC:
            return "remedy_query", SINGLE_REMEDY_BY_TOPIC[topic], topic, None
        hint = (
            f"STRICT INSTRUCTION: First understand the exact disease or symptom in the user's question: '{clean}'. "
            "Give ONLY ONE simple, safe home remedy tailored specifically to that exact condition in 1 short sentence (under 18 words). "
            "Do NOT give multiple remedies, food lists, or a generic answer."
        )
        return "remedy_query", None, None, hint

    # Step 5: Direct action / "what should I do" / "what I am do" question
    if _ACTION_Q_RE.search(clean) and (explicit or unlisted or current_topic):
        temp = extract_temp_f(clean)
        fam = _FAMILY_SUBJ_RE.search(clean)
        who_prefix = f"For your {fam.group(1).lower()}'s " if fam else "For "
        if topic and topic in ACTION_SOLUTION_BY_TOPIC:
            cond_label = f"{temp} fever" if (topic == "fever" and temp) else topic.replace("_", " ")
            sol = ACTION_SOLUTION_BY_TOPIC[topic]
            if fam:
                ans = f"{who_prefix}{cond_label}, help them {sol} Would you like a time-based food suggestion?"
            else:
                ans = f"{who_prefix}{cond_label}, {sol} Would you like a time-based food suggestion?"
            return "action_query", ans, topic, None
        hint = (
            f"STRICT INSTRUCTION: First understand what the user asked: '{clean}'. "
            "Give clear, practical first-aid care steps specifically for that person and condition in 1 to 2 short sentences, "
            "including when to see a doctor, then ask if they want a time-based food suggestion."
        )
        return "action_query", None, None, hint

    # Step 6: Direct "what is the problem / cause" question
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

    # Step 7: Any other explicit open health question
    if "?" in clean or re.match(r"^(?:what|why|how|when|which|who|can|could|should|is|are|do|does|tell|explain)\b", clean, re.I):
        hint = (
            f"STRICT INSTRUCTION: First understand exactly what the user asked: '{clean}'. "
            "Answer that exact question directly in 1 to 2 clear, condition-specific sentences without repeating generic templates."
        )
        return "open_question", None, topic, hint

    return None, None, topic, None



# Shared conversation intent classifier
_RECOVERY_RE = re.compile(
    r"\b(?:i feel better|feeling better|much better|"
    r"fever is gone|pain is gone|fever reduced|"
    r"pain reduced|i have recovered|feeling well now)\b",
    re.I,
)

_GREETING_INTENT_RE = re.compile(
    r"^(?:hi|hello|hey|hai|namaste|"
    r"good morning|good afternoon|good evening)[\s!.]*$",
    re.I,
)

_URGENT_INTENT_RE = re.compile(
    r"\b(?:chest pain|difficulty breathing|"
    r"trouble breathing|shortness of breath|"
    r"cannot breathe|can't breathe|"
    r"heavy bleeding|unconscious|"
    r"fainting|seizure)\b",
    re.I,
)


def is_explicit_symptom_denial(text: str) -> bool:
    """Recognize standalone symptom denials across supported topics."""
    from backend.chat.dialog_state import TOPIC_KEYS

    t = normalize_spoken_health_text(text)
    t = t.lower().replace(chr(8217), "'").strip(" .!?")

    symptoms = {
        key
        for keys in TOPIC_KEYS.values()
        for key in keys
        if key not in {"sneez", "my head", "my eye"}
    }

    symptoms.update({
        "chest pain", "difficulty breathing",
        "trouble breathing", "shortness of breath",
        "body pain", "body pains", "body aches",
        "stomach pain", "joint pain", "back pain",
        "muscle pain", "dizziness", "chills",
        "high blood pressure", "low blood pressure",
        "high bp", "low bp", "kidney disease",
        "heart disease", "liver disease",
        "asthma", "anxiety", "depression",
        "fatigue", "weakness", "sneezing",
        "swelling", "skin rash"
    })

    symptom = "(?:" + "|".join(
        re.escape(x)
        for x in sorted(symptoms, key=len, reverse=True)
    ) + ")"

    pattern = (
        r"i\s+(?:have no|do not have|don't have|"
        r"dont have|am not having|no longer have)\s+"
        r"(?:a\s+|any\s+)?"
        + symptom
        + r"(?:\s*(?:,|or|and)\s*(?:no\s+)?"
        + symptom
        + r")*(?:\s+(?:now|today|anymore))?"
    )

    return bool(re.fullmatch(pattern, t))



def is_health_education_question(text: str) -> bool:
    """Recognize narrowly scoped general health education."""

    clean = normalize_spoken_health_text(text)
    clean = clean.lower().strip(" .?!")

    subject = (
        r"(?:suicide prevention|mental health|mental well-being|"
        r"depression|anxiety|stress management|"
        r"diabetes|fever|blood pressure|dehydration|"
        r"nutrition|healthy eating|sleep hygiene)"
    )

    pattern = (
        r"(?:what is|what are|what causes|"
        r"explain|tell me about|how can i prevent|"
        r"how to prevent)\s+" + subject
    )

    return bool(re.fullmatch(pattern, clean, re.I))



def interpret_contextual_answer(text, history=None, state=None):
    """Interpret short positive answers without inventing symptoms."""
    clean = re.sub(r"\s+", " ", text.lower().replace(chr(8217), "'")).strip(" .!?")

    if not re.fullmatch(
        r"(?:(?:it is|it's|its|i am|iam|i'm|im|i feel|"
        r"i am feeling|i'm feeling|feeling|my day is)\s+)?"
        r"(?:very\s+|much\s+|completely\s+|pretty\s+)?"
        r"(?:fine|good|great|well|better|healthy|alright|okay)"
        r"(?:\s+(?:now|today|again|thanks|thank you))?",
        clean,
    ):
        return None

    previous = ""
    for message in reversed(history or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            previous = str(message.get("content") or "").lower()
            break

    previous = previous.replace(chr(8217), "'")

    if re.search(r"(?:how.*your day|how.*day.*going)", previous):
        return "Glad to hear that! Is there anything else on your mind?"

    stage = getattr(state, "stage", None)
    pending = getattr(state, "pending", None)

    if stage in ("confirm_solution", "confirm_food", "confirm_remedy"):
        if clean == "okay":
            return None
        return "Would you like me to continue with that suggestion?"

    if stage == "triage" and pending:
        if pending == "temp":
            return "Glad to hear that. What temperature did you measure, if you know?"

        return (
            "Thanks for letting me know. Are you feeling better, "
            "or are your earlier symptoms still present?"
        )

    if getattr(state, "topic", None) and getattr(
        state, "active_patient_identity", "self"
    ) != "self":
        return "Glad to hear that. How is your family member feeling?"

    if clean == "okay":
        return "Of course. Let me know if you need anything."

    return "That's lovely to hear! I'm glad you're doing well."


def classify_user_intent(
    text: str,
    current_topic: Optional[str] = None,
) -> str:
    clean = normalize_spoken_health_text(text)

    if not clean:
        return "clarification_needed"

    if is_explicit_symptom_denial(clean):
        return "symptom_denial"

    if _URGENT_INTENT_RE.search(clean):
        return "urgent_health_concern"

    if _SAFETY_BYPASS_RE.search(clean):
        return "clinical_safety_review"

    if _GREETING_INTENT_RE.fullmatch(clean):
        return "greeting"

    if _RECOVERY_RE.search(clean) and not re.search(
        r"\b(?:not|never)\s+(?:feeling\s+)?better\b",
        clean, re.I
    ):
        return "recovery_update"

    kind, _, topic, _ = resolve_direct_question(
        clean,
        current_topic=current_topic,
    )

    mapping = {
        "smalltalk": "small_talk",
        "food_query": "food_request",
        "remedy_query": "remedy_request",
        "action_query": "action_guidance",
        "problem_query": "problem_explanation",
        "open_question": "general_health_question",
    }

    if kind in mapping:
        return mapping[kind]

    if _FAMILY_SUBJ_RE.search(clean):
        return "family_health_concern"

    if detect_explicit_topic(clean):
        return "symptom_report"

    if current_topic:
        return "follow_up_answer"

    return "clarification_needed"
