"""
dialog_state.py - CarePulse conversation flow (voice + chat), 1-line answers, 1 question at a time.
"""
from datetime import datetime, timezone, timedelta
import difflib
import re
import unicodedata
from dataclasses import dataclass, field

REPLY_LANG_TO_STT = {"simple english": "en", "english": "en", "telugu": "te", "hindi": "hi"}
OFF_SCOPE_REPLY = "I can help with Fever, Headaches, Skin Problems, Gastric Problems, Eye Problems, and Cough & Cold."

PHRASE_FIXES = [
    (r"\bw[ea]st(?:er|ar|a)?\s*day\b", "yesterday"),
    (r"\byes?ter\s*day\b", "yesterday"),
    (r"\bf[ie]+v(?:ar|er|re|ur)\b", "fever"),
    (r"\bfi+v(?:ar|er)\b", "fever"),
    (r"\b(?:ad|a)\s+haf[ie]\b", "I have"),
    (r"\bto\s*day\b", "today"),
    (r"\blast\s*nite\b", "last night"),
    (r"\bone\s+(?:not|naught|nought)\s+one\b", "101"),
    (r"\bone\s+(?:not|naught|nought)\s+two\b", "102"),
    (r"\bone\s+(?:not|naught|nought)\s+three\b", "103"),
    (r"\bone\s+(?:not|naught|nought)\s+four\b", "104"),
    (r"\bfevr\b", "fever"),
    (r"\bi\s+have\s+if\s+you\s+are\b", "I have a fever"),
    (r"\bvested\s+debt\b", "yesterday"),
    (r"\bwest(?:er|ern)\s+day\b", "yesterday"),
    (r"\bbody\s+pants\b", "body pains"),
    (r"\btoday'?s\s+ago\b", "2 days ago"),
    (r"\btu\s+ne\s+sais\s+que\b", "2 days ago"),
    (r"\bhome\s+revenues\b", "home remedies"),
]
VOCAB = ["fever", "cough", "cold", "headache", "vomiting", "diarrhea", "pain", "yesterday", "today", "tablet",
         "medicine", "paracetamol", "stomach", "throat", "weakness", "dizzy", "breathing", "diabetes", "pressure",
         "sugar", "thyroid", "asthma", "allergy", "infection", "cholesterol", "constipation", "acidity", "itching"]
GREETING = re.compile(r"^(hi+|hey+|hello+|helo|hai|hae|hallo|haa+n?|ha|namaste|good (morning|evening|afternoon))\W*$", re.I)
GOODBYE = re.compile(r"^(?:(?:ok(?:ay)?|alright|thanks?(?: you)?|thank you(?: so much)?|fine|got it)[,\s]+)?(?:bye+|good ?bye|good ?night|see you|take care)\W*$", re.I)
SMALLTALK = re.compile(r"^(ok(ay)?|alright|fine|got it|cool)\W*$", re.I)
YES_RE = re.compile(r"^(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please|go ahead|tell me|share|alright|haan|ha)\b", re.I)
NO_RE = re.compile(r"^(?:no|nope|nah|not now|don'?t|skip|nothing|no thanks|no thank you)\b", re.I)

def permission_answer(text: str) -> str | None:
    clean = (text or "").strip().lower()
    clean = clean.replace("\u2019", "'")
    clean = re.sub(r"[,.!?;]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()

    positive = {
        "yes", "yeah", "yep", "yup", "sure",
        "ok", "okay", "please", "go ahead",
        "tell me", "share", "alright", "haan", "ha",
        "yes please", "yes sure", "okay please",
        "sure please", "please tell me",
        "yes tell me", "yeah please", "of course",
        "yes go ahead", "please go ahead",
        "sure go ahead", "yes i would",
        "yes i do", "yes i want it",
        "yes that would help"
    }

    negative = {
        "no", "nope", "nah", "not now",
        "don't", "dont", "skip", "nothing",
        "no thanks", "no thank you", "no need",
        "not really", "no please",
        "no not now", "maybe later",
        "i don't want it", "i dont want it",
        "no i don't", "no i dont",
        "no need thanks", "not necessary"
    }

    if clean in positive:
        return "yes"

    if clean in negative:
        return "no"

    return None


FOLLOWUP = re.compile(r"\b(it|this|that|these|those|why|how long|how many|can i|should i|will it|is it|does it|safe|normal|worry|serious)\b", re.I)
NEGATED = re.compile(r"\b(no|not|without|don't|dont|nothing|never)\b", re.I)
WANTS_FOOD = re.compile(r"\b(food|foods|eat|eating|diet|meal|meals|breakfast|lunch|dinner|snack|snacks|tiffin)\b", re.I)
WANTS_REMEDY = re.compile(r"\b(remed\w*|home|natural|tips?|cure|relief|treat\w*)\b", re.I)
WANTS_WHY = re.compile(r"\b(what is the problem|why|what happened|reason|cause|what is this|what is it)\b", re.I)
QUESTION_WORD = re.compile(r"\b(who|what|when|where|how|which|why)\b", re.I)
ASKS_NAME = re.compile(r"\b(what('s| is) my name|who am i|do you know my name|tell my name)\b", re.I)
WANTS_LAST_SUMMARY = re.compile(r"\b(last(?:\s+time)?\s+(?:chat|session|conversation)\s+summar\w*|summar\w*\s+(?:of\s+)?(?:my\s+)?(?:last|previous|recent)\s+(?:chat|session|conversation)|what\s+did\s+we\s+(?:talk|discuss)\s+about\s+last\s+time|recap\s+(?:our\s+)?last\s+(?:chat|conversation))\b", re.I)

HEALTH_WORDS = set(VOCAB) | {
    "sick", "ill", "bp", "food", "eat", "diet", "body", "head", "chest", "rash", "skin", "sleep", "doctor", "hospital",
    "pregnant", "pregnancy", "temperature", "weight", "hungry", "meal", "breakfast", "lunch", "dinner", "snack",
    "remedy", "tired", "hurts", "itch", "swelling", "migraine", "kidney", "liver", "heart", "cancer", "tb", "typhoid",
    "dengue", "malaria", "covid", "anemia", "anaemia", "pcos", "arthritis", "joint", "back", "knee", "eye", "eyes", "ear",
    "tooth", "urine", "acne", "pimple", "eczema", "anxiety", "stress", "bleeding", "burning", "gas", "bloating",
    "nausea", "period", "periods", "cramps", "pill", "injury", "wound", "swollen", "dizziness", "blurry", "vision",
}


def _strip_accents(s: str) -> str:
    s = s.replace("æ", "ae").replace("ð", "d").replace("þ", "th")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize_input(text: str) -> str:
    t = _strip_accents(text or "").strip()
    for pat, rep in PHRASE_FIXES:
        t = re.sub(pat, rep, t, flags=re.I)
    out = []
    for tok in t.split():
        core = re.sub(r"\W", "", tok.lower())
        # Short words such as "that" score 0.8 against unrelated medical terms.
        # Keep explicit phrase fixes, but limit fuzzy edits to long, close matches.
        if len(core) >= 6 and core not in VOCAB:
            m = difflib.get_close_matches(core, VOCAB, n=1, cutoff=0.9)
            if m:
                tok = tok.lower().replace(core, m[0])
        out.append(tok)
    return " ".join(out)


TOPIC_KEYS = {
    "body_pain": ["body pain", "body pains", "body ache", "body aches", "muscle pain"],

    "fever": ["fever", "feverish", "body feels hot", "temperature", "jwaram"],
    "headache": ["headache", "head ache", "migraine", "head pain", "thala noppi", "my head", "head hurt",
                 "head is pain", "head paining"],
    "skin_allergy": ["skin allergy", "skin allergies", "allergic skin reaction", "hives", "urticaria", "allergic rash"],
    "stomach": ["stomach", "gastric", "gastritis", "acidity", "gas", "vomit", "vomiting", "diarrhea",
                "loose motion", "constipation", "nausea", "indigestion", "bloating", "heartburn"],
    "eye_problem": ["eye problem", "dry eye", "swollen eyelid", "eye pain", "red eye", "itchy eye", "watery eye", "blurry vision",
                    "eye strain", "burning eye", "conjunctivitis", "my eye", "eyes hurt", "eyes are red"],
    "skin": ["skin", "skin disease", "rash", "itch", "itching", "eczema", "acne", "pimple", "fungal",
             "ringworm", "psoriasis", "dermatitis"],
    "cold_cough": ["cold", "cough", "runny nose", "blocked nose", "stuffy nose", "sneez", "sore throat", "jalubu", "daggu", "phlegm"],
}
LABEL = {
    "body_pain": "body pain",

    "cold_cough": "cough and cold",
    "stomach": "gastric problem",
    "skin_allergy": "skin allergy",
    "eye_problem": "eye problem",
    "skin": "skin problem",
}

SLOT_ASK = {
    "since": "When did it start?",
    "temp": "What is your temperature?",
    "reading": "What was your last sugar reading?",
    "where": "Which part of the body is it on?",
    "assoc": "Do you have any other symptoms?",
    "detail": "Can you describe the main symptom briefly?",
}
SLOT_ASK_BY_TOPIC = {
    ("body_pain", "detail"): "Is the pain all over your body or in a particular area?",
    ("body_pain", "since"): "How long have you had this body pain?",
    ("body_pain", "assoc"): "Do you also have fever, weakness, or swelling?",

    ("fever", "since"): "When did your fever start?",
    ("fever", "temp"): "What temperature did you measure, in Celsius or Fahrenheit?",
    ("fever", "assoc"): "Do you have body pain, chills, or a sore throat?",
    ("headache", "since"): "How long have you had this headache?",
    ("headache", "detail"): "Where exactly are you feeling the headache?",
    ("headache", "assoc"): "Do you have any nausea, eye strain, or light sensitivity?",
    ("diabetes", "reading"): "What was your last sugar reading, fasting or after food?",
    ("diabetes", "assoc"): "Are you feeling very thirsty, tired, or dizzy?",
    ("stomach", "since"): "When did the discomfort start?",
    ("stomach", "detail"): "Is it mostly acidity, gas, stomach pain, or loose motion?",
    ("stomach", "assoc"): "Does eating make the discomfort worse?",
    ("skin_allergy", "where"): "Which part of the body has the skin allergy?",
    ("skin_allergy", "since"): "When did it start?",
    ("skin_allergy", "assoc"): "Is it itching or swelling, or did you use a new soap or food?",
    ("eye_problem", "since"): "When did the eye symptoms start?",
    ("eye_problem", "detail"): "Are your eyes red, watery, itchy, painful, or blurry?",
    ("eye_problem", "assoc"): "Have you noticed any eye discharge?",
    ("skin", "where"): "Which part of the skin is affected?",
    ("skin", "since"): "When did it start?",
    ("skin", "assoc"): "Is it itching, burning, or spreading?",
    ("cold_cough", "since"): "When did these symptoms start?",
    ("cold_cough", "detail"): "Is the cough dry or with phlegm?",
    ("cold_cough", "assoc"): "Do you also have fever or throat pain?",
}
REQUIRED = {
    "body_pain": ["detail", "since", "assoc"],

    "fever": ["since", "temp", "assoc"],
    "diabetes": ["reading", "assoc"],
    "headache": ["detail", "since", "assoc"],
    "skin_allergy": ["where", "since", "assoc"],
    "stomach": ["since", "detail", "assoc"],
    "eye_problem": ["since", "detail", "assoc"],
    "skin": ["where", "since", "assoc"],
    "cold_cough": ["since", "detail", "assoc"],
    "general": ["since", "assoc"],
}
FOOD_REQUIRED = {"fever": ["temp"]}

PROBLEM_SUMMARY = {
    "body_pain": "Body pain can have several causes, including muscle strain or infection. The exact cause is not yet clear.",

    "fever": "With fever alone, the cause is not yet clear.",
    "diabetes": "Your symptoms may be related to blood sugar, but more information is needed.",
    "headache": "Headaches can be caused by stress, dehydration, or other health problems.",
    "skin_allergy": "Skin symptoms may be caused by an allergy or irritation.",
    "stomach": "Stomach problems can have several causes, including indigestion.",
    "eye_problem": "Eye symptoms can have several causes, including irritation or infection.",
    "skin": "Skin symptoms can have several causes, and the exact cause is unclear.",
    "cold_cough": "Cough and cold symptoms can have several causes, including infections.",
    "general": "There are several possible causes, and I cannot confirm the cause yet.",
}

SOLUTION_TEXT = {
    "body_pain": "Rest and avoid strenuous activity. Seek medical care if the pain is severe, worsening, or persistent.",

    "fever": "Rest in a cool room, sip water or ORS often, and use a lukewarm sponge; see a doctor if fever crosses 103F or lasts over 3 days.",
    "diabetes": "Take your prescribed medicine on time, keep regular meal intervals, and take a 10-minute walk after meals; call a doctor if sugar swings sharply.",
    "headache": "Rest in a quiet, dim room away from screens and drink a full glass of water; seek urgent care if pain is sudden and severe or blurs vision.",
    "skin_allergy": "Avoid scratching, stop any new soap or trigger food, and wear loose cotton clothes; call 108 immediately if lips or face swell.",
    "stomach": "Sip ORS or warm water slowly, eat small light meals, and avoid spicy or oily food; see a doctor if severe pain or vomiting persists.",
    "eye_problem": "Rest your eyes from screens, gently rinse with clean cool water, and avoid rubbing; see an eye doctor if vision blurs or pain worsens.",
    "skin": "Keep the area clean, dry, and unscratched, and avoid harsh soaps; see a doctor if it spreads fast or oozes.",
    "cold_cough": "Rest well, sip warm water throughout the day, and avoid cold drinks; see a doctor if breathing feels hard or cough lasts over 2 weeks.",
    "general": "Rest well, stay hydrated with water or ORS, and monitor your symptoms; see a doctor if they worsen.",
}

TIME_FOOD_BY_TOPIC = {
    "fever": {
        "morning": "For this morning, have warm soft idli with light sambar or plain oats.",
        "afternoon": "For this afternoon, have warm moong dal khichdi with a little ghee.",
        "evening": "For this evening, sip warm vegetable or moong dal soup.",
        "night": "For tonight, keep dinner light with warm rice kanji or soft khichdi.",
    },
    "stomach": {
        "morning": "For this morning, have plain soft idli or lightly toasted bread with a ripe banana.",
        "afternoon": "For this afternoon, have plain curd rice or soft moong dal khichdi.",
        "evening": "For this evening, have a small bowl of plain poha or light rice kanji.",
        "night": "For tonight, keep dinner very light with warm rice kanji or soft khichdi.",
    },
    "cold_cough": {
        "morning": "For this morning, have warm ragi porridge or soft idli with pepper rasam.",
        "afternoon": "For this afternoon, have warm rice with pepper rasam or dal soup.",
        "evening": "For this evening, sip warm vegetable or chicken clear soup.",
        "night": "For tonight, have warm moong dal khichdi and avoid cold foods.",
    },
    "headache": {
        "morning": "For this morning, have warm oats or idli so your blood sugar stays steady.",
        "afternoon": "For this afternoon, have balanced dal, rice, and cooked vegetables without skipping lunch.",
        "evening": "For this evening, have a handful of soaked almonds with a banana.",
        "night": "For tonight, have light chapati with dal or khichdi well before sleep.",
    },
    "diabetes": {
        "morning": "For this morning, have vegetable oats or 2 ragi idlis with sambar.",
        "afternoon": "For this afternoon, have 1–2 jowar or ragi rotis with dal and green vegetables.",
        "evening": "For this evening, have roasted chana or cucumber slices instead of sugary snacks.",
        "night": "For tonight, have light phulka with palak dal or sautéed vegetables.",
    },
    "skin_allergy": {
        "morning": "For this morning, have plain oats or idli and avoid eggs, prawns, or new foods.",
        "afternoon": "For this afternoon, have simple home-cooked rice, moong dal, and bottle gourd.",
        "evening": "For this evening, have fresh coconut water or a sweet apple.",
        "night": "For tonight, have light khichdi with plain curd and avoid spicy or fermented food.",
    },
    "eye_problem": {
        "morning": "For this morning, have carrot-loaded upma or poha for vitamin A support.",
        "afternoon": "For this afternoon, have dal, rice, and leafy greens like spinach or drumstick leaves.",
        "evening": "For this evening, have a fresh papaya bowl or a glass of water.",
        "night": "For tonight, have light chapati with dal and cooked carrots.",
    },
    "general": {
        "morning": "For this morning, have warm soft idli or plain oats.",
        "afternoon": "For this afternoon, have warm moong dal khichdi or curd rice.",
        "evening": "For this evening, sip warm clear soup or have a banana.",
        "night": "For tonight, keep dinner light with warm khichdi or soft rice.",
    },
}

SINGLE_REMEDY = {
    "body_pain": "Rest your sore muscles and avoid heavy activity.",

    'fever': 'Rest, wear light clothes and drink water if you have no fluid restrictions.',
    'diabetes': "Check your blood sugar and follow your doctor's care plan; home remedies cannot replace treatment.",
    'headache': 'Rest in a quiet, dim room and drink water if allowed.',
    'skin_allergy': 'Place a clean, cool cloth on the itchy skin.',
    'stomach': 'Sip water and eat small, light meals if you can.',
    'eye_problem': 'Rest your eyes and avoid rubbing them.',
    'skin': 'Avoid scratching and gently clean the affected skin.',
    'cold_cough': 'Rest and drink warm fluids if allowed.',
    'general': 'Rest and drink water if you have no fluid restrictions.',
}

TIPS = {k: [v] for k, v in SOLUTION_TEXT.items()}
FOLLOWUP_Q = {k: [] for k in SOLUTION_TEXT}
GENERIC_Q = []


def _time_slot_ist() -> str:
    ist = timezone(timedelta(hours=5, minutes=30))
    hr = datetime.now(ist).hour
    if 5 <= hr < 12:
        return "morning"
    if 12 <= hr < 16:
        return "afternoon"
    if 16 <= hr < 20:
        return "evening"
    return "night"


@dataclass
class DialogState:
    name: str | None = None
    preferred_name: str = ""
    greeted: bool = False
    topic: str | None = None
    last_topic: str | None = None
    pending: str | None = None
    stage: str = "triage"  # triage -> confirm_solution -> confirm_food -> confirm_remedy -> done
    facts: dict = field(default_factory=dict)
    symptom_memory: dict = field(default_factory=dict)
    combined_symptoms: dict = field(default_factory=dict)
    extras: list = field(default_factory=list)
    advised: bool = False
    food_flow: bool = False
    advice_now: bool = False
    tip_index: int = 0
    asked: set = field(default_factory=set)
    ask_count: dict = field(default_factory=dict)
    context: str = ""
    next_question: str = ""


_STATES: dict[str, DialogState] = {}
_LAST_USER_TOPIC: dict[str, str] = {}

PATIENT_REL_PATTERNS = [
    ("mother", re.compile(r"\b(my\s+mother|my\s+mom|amma)\b", re.I)),
    ("father", re.compile(r"\b(my\s+father|my\s+dad|nanna)\b", re.I)),
    ("child", re.compile(r"\b(my\s+child|my\s+son|my\s+daughter|my\s+baby|my\s+kid)\b", re.I)),
    ("wife", re.compile(r"\b(my\s+wife)\b", re.I)),
    ("husband", re.compile(r"\b(my\s+husband)\b", re.I)),
    ("sister", re.compile(r"\b(my\s+sister|akka|chelli)\b", re.I)),
    ("brother", re.compile(r"\b(my\s+brother|anna|tammudu)\b", re.I)),
]


def detect_patient_relation(text: str) -> str | None:
    for rel, pat in PATIENT_REL_PATTERNS:
        if pat.search(text or ""):
            return rel
    if re.search(r"\b(i\s+have|i\s+am|my\s+fever|my\s+headache|my\s+sugar|for\s+me)\b", text or "", re.I):
        return "self"
    return None


def get_state(session_id: str, name: str | None = None) -> DialogState:
    st = _STATES.setdefault(session_id, DialogState())
    if name:
        st.name = name.split()[0].title()
        if not st.last_topic and st.name.lower() in _LAST_USER_TOPIC:
            st.last_topic = _LAST_USER_TOPIC[st.name.lower()]
    return st


def detect_reported_topics(text: str) -> list[str]:
    """Select a reported health topic, excluding explicit denials."""
    t = (text or "").lower().replace(chr(8217), "'")

    clauses = re.split(
        r"[;.!?]|\b(?:but|however|although|yet)\b",
        t,
    )

    candidates = []

    _EXTRA_TOPIC_PATTERNS = (
        ("headache", r"\b(?:pain\s+in\s+(?:my\s+)?(?:forehead|temples?|head)|head\s+hurts?)\b"),
        ("cold_cough", r"\b(?:nose\s+is\s+blocked|blocked\s+nose|stuffy\s+nose)\b"),
        ("stomach", r"\b(?:bloated|bloating|upper\s+stomach\s+(?:is\s+)?burning)\b"),
        ("eye_problem", r"\b(?:(?:right|left|both)?\s*eyes?\s+(?:is|are)\s+(?:red|watering|watery|itching|itchy|burning|painful|swollen))\b"),
    )

    for clause in clauses:
        for _etopic, _epat in _EXTRA_TOPIC_PATTERNS:
            for match in re.finditer(_epat, clause):
                prefix = clause[:match.start()]
                if not re.search(
                    r"\b(?:no|without|never|do not have|don't have|dont have|does not have|doesn't have|not having|no longer have)\b[^;.!?]*$",
                    prefix,
                ):
                    candidates.append((_etopic, len(candidates)))

        for topic, keys in TOPIC_KEYS.items():
            for key in keys:
                suffix = (
                    r"\w*\b"
                    if key in ("sneez", "itch")
                    else r"(?:s|es)?\b"
                )

                pattern = r"\b" + re.escape(key) + suffix

                for match in re.finditer(pattern, clause):
                    prefix = clause[:match.start()]

                    prefix = re.split(
                        r"\b(?:and\s+(?:i\s+)?(?:have|feel|am)|"
                        r"also\s+(?:have|feel))\b",
                        prefix,
                    )[-1]

                    denied = re.search(
                        r"\b(?:no|without|never|"
                        r"do not have|don't have|dont have|"
                        r"does not have|doesn't have|"
                        r"not having|no longer have)\b"
                        r"[^;.!?]*$",
                        prefix,
                    )

                    if denied:
                        continue

                    candidates.append(
                        (topic, len(candidates))
                    )

    topics = list(dict.fromkeys(topic for topic, _ in candidates))
    if "eye_problem" in topics and "skin" in topics and re.search(r"\b(?:eye|eyes|eyelid|eyelids)\b", t):
        topics.remove("skin")
    if "headache" in topics and "body_pain" in topics:
        topics.remove("headache")
        topics.insert(0, "headache")
    if "fever" in topics and "body_pain" in topics:
        topics.remove("fever")
        topics.insert(0, "fever")
    return topics


def detect_topic(text: str) -> str | None:
    topics = detect_reported_topics(text)
    return topics[0] if topics else None



_TEMP_F = re.compile('\\b((?:9[5-9]|10[0-7])(?:\\.\\d+)?)(?:\\s*\\u00b0?\\s*(?:fahrenheit|f)\\b|\\b(?![\\d.]|\\s*(?:\\u00b0?\\s*(?:celsius|c)\\b|mg\\b|mmol\\b)))', re.I)
_TEMP_C = re.compile(r"\b((?:3[5-9]|4[0-2])(?:\.\d+)?)(?![\d.])\s*(?:\u00b0\s*)?(?:celsius|c\b|degrees?)", re.I)
_BP = re.compile(r"\b(\d{2,3})\s*(?:/|by|over)\s*(\d{2,3})\b", re.I)
_SUGAR = re.compile(r"\b(\d{2,3})\b")
_SINCE = re.compile(r"(day before yesterday|yesterday|today|last night|this morning|since\s+(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an|few|a few|couple of)\s+(?:days?|hours?|weeks?|months?|years?)\b|day before yesterday|last night|this morning|yesterday|today|\w+)|\d+\s*(?:day|days|hour|"
                    r"hours|week|weeks|month|months)|(?:one|two|three|four|five|six|seven|eight|nine|ten) days?|a day|a week|few days)", re.I)
_WHERE = re.compile(r"\b(face|hands?|arms?|legs?|back|neck|chest|stomach|scalp|feet|foot|body|thighs?|armpit|groin|"
                    r"fingers?|toes?|eyes?|lips?)\b", re.I)


def extract_facts(text: str, state: DialogState):
    f = state.facts
    if (m := _TEMP_F.search(text)) and state.topic in ("fever", None):
        f["temp"] = f"{m.group(1)}F"
    elif (m := _TEMP_C.search(text)) and state.topic in ("fever", None):
        f["temp"] = f"{m.group(1)}C"
    elif state.topic == "fever" and state.pending == "temp" and (m := re.search(r"\b(3[5-9]|4[0-2])(?:\.\d)?\b", text)):
        f["temp"] = f"{m.group(0)}C"
    if (m := _BP.search(text)):
        f["reading"] = f"{m.group(1)}/{m.group(2)}"
    elif state.topic == "diabetes" and (m := re.search(r"\b(\d+(?:\.\d+)?)\s*(mg/dl|mmol/l)\b", text, re.I)):
        f["reading"] = f"{m.group(1)} {'mg/dL' if m.group(2).lower() == 'mg/dl' else 'mmol/L'}"
    if (m := _SINCE.search(text)):
        f["since"] = m.group(1).lower()
    if state.topic in ("skin", "skin_allergy") and (m := _WHERE.search(text)):
        f["where"] = m.group(1).lower()
    # Extract relevant symptom information even before it is requested.
    low = text.lower().strip(" .!?")

    associated_patterns = {
        "fever": r"\b(?:body pains?|body aches?|chills|sore throat)\b",
        "headache": r"\b(?:nausea|eye strain|light sensitivity)\b",
        "diabetes": r"\b(?:thirsty|thirst|tired|fatigue|dizzy|dizziness)\b",
        "stomach": r"\b(?:spicy food|outside food|nausea)\b",
        "eye_problem": r"\b(?:screen time|dust|discharge)\b",
        "skin": r"\b(?:itching|itchy|burning|spreading)\b",
        "skin_allergy": r"\b(?:itching|itchy|swelling|new soap|new food)\b",
        "cold_cough": r"\b(?:fever|throat pain|sore throat)\b",
    }

    detail_patterns = {
        "body_pain": r"\b(?:all over|whole body|entire body|arms?|legs?|back|shoulders?|muscles?|joints?)\b",
        "headache": r"\b(?:one side|left side|right side|forehead|all over|back of (?:my |the )?head)\b",
        "cold_cough": r"\b(?:dry cough|dry|phlegm|mucus|wet cough)\b",
        "stomach": r"\b(?:acidity|gas|stomach pain|loose motions?|diarrhea|constipation|bloating|heartburn)\b",
        "eye_problem": r"\b(?:red|watery|itchy|painful|blurry|burning)\b",
    }

    for slot, patterns in (
        ("assoc", associated_patterns),
        ("detail", detail_patterns),
    ):
        pattern = patterns.get(state.topic)

        if pattern and re.search(pattern, low):
            # Preserve the original wording, including symptom denials.
            f[slot] = text.strip(" .")

    if state.topic == "stomach":
        burning = re.fullmatch(
            r"(?:i (?:have|feel) )?burning in (?:my |the )?(upper stomach|upper abdomen)",
            low
        )
        if burning:
            f["gastric_burning_location"] = burning.group(1)

    if state.pending and state.pending not in f:
        unknown = re.search(
            r"\b(?:don'?t know|do not know|not sure|no idea|"
            r"didn'?t check|did not check|didn'?t measure|"
            r"haven'?t (?:checked|measured)|not checked|"
            r"no thermometer|can'?t check)\b",
            low,
        )

        if unknown:
            f[state.pending] = "not known"

        elif state.pending == "assoc" and low in {
            "no", "none", "nothing", "no other symptoms",
            "no additional symptoms", "nothing else"
        }:
            f["assoc"] = "none reported"



def is_greeting(text: str) -> bool:
    return bool(GREETING.match(_strip_accents(text).strip()))


def has_health_word(text: str) -> bool:
    return any(w in HEALTH_WORDS for w in re.findall(r"[a-z]+", text.lower()))


def register_doc_topics(file_names: list[str]):
    return


STRICT_ONLY_ASKED = "Only answer what was specifically asked in 1-2 short lines. Never add unrequested food, remedies, or extra advice."

def _format_note(instr: str, question: str = "") -> str:
    q_part = (
        f'End with this exact single question: "{question}"'
        if question
        else "Do NOT ask any question."
    )
    return (
        "STYLE: Reply in 1–2 short, warm, natural lines (under 28 words before the question). "
        f"First {instr}. {q_part} No bullet points, no markdown, no long lists."
    )


def _fix_voice_homophones(text: str) -> str:
    t = text or ""
    t = re.sub(r"\bwestern\s+day\b|\bvested\s+debt\b|\byester\s+day\b", "yesterday", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*one\b", "101", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*two\b", "102", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*three\b", "103", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*four\b", "104", t, flags=re.I)
    t = re.sub(r"\bbody\s+pants\b", "body pains", t, flags=re.I)
    t = re.sub(r"\btoday'?s\s+ago\b|\btu\s+ne\s+sais\s+que\b", "2 days ago", t, flags=re.I)
    t = re.sub(r"\bhome\s+(?:reminisc\w*|remid\w*|remad\w*|remedi\w*|revenues?)\b", "home remedies", t, flags=re.I)
    return t




def _check_session_fact_recall(norm: str, state: "DialogState") -> str | None:
    low = norm.lower().replace(chr(8217), "'").strip(" ?!.")
    low = re.sub(r"\s+", " ", low)

    patient = getattr(state, "active_patient_identity", "self")

    if patient != "self":
        owner = r"my " + re.escape(patient) + r"'s"
        subject = r"my " + re.escape(patient)
        unknown = {"", "unknown", "not known", "none"}

        if re.fullmatch(
            r"(?:what is|what was|what's|tell me|do you remember) "
            + owner + r" (?:last )?(?:fever )?(?:temperature|temp)",
            low,
        ):
            temp = str(
                get_symptom_facts(state, "fever").get("temp") or ""
            ).strip()

            if temp.lower() in unknown:
                return (
                    f"I don't have a confirmed temperature "
                    f"reading for your {patient} yet."
                )

            if re.fullmatch(r"\d+(?:\.\d+)?[FC]", temp):
                temp = temp[:-1] + chr(176) + temp[-1]

            return (
                f"Your {patient}'s last reported "
                f"temperature was {temp}."
            )

        duration_match = re.fullmatch(
            r"when did " + owner
            + r" (fever|headache|cough|body pain|stomach pain) start",
            low,
        )

        if duration_match:
            topic = {
                "cough": "cold_cough",
                "body pain": "body_pain",
                "stomach pain": "stomach",
            }.get(duration_match.group(1), duration_match.group(1))

            since = str(
                get_symptom_facts(state, topic).get("since") or ""
            ).strip()

            if since.lower() in unknown:
                return (
                    f"I don't have the symptom duration "
                    f"recorded for your {patient} yet."
                )

            return (
                f"You previously reported your {patient}'s "
                f"symptom duration as {since}."
            )

        if re.fullmatch(
            r"where (?:is|was) " + owner + r" (?:headache|head pain)",
            low,
        ):
            saved = get_symptom_facts(state, "headache")

            loc = str(
                saved.get("loc")
                or saved.get("location")
                or saved.get("detail")
                or ""
            ).strip()

            if loc.lower() in unknown:
                return (
                    f"You haven't shared your {patient}'s "
                    f"exact headache location yet."
                )

            return (
                f"Your {patient}'s reported headache "
                f"location was {loc.lower()}."
            )

        if re.fullmatch(
            r"what symptoms does " + subject + r" have",
            low,
        ):
            labels = {
                "cold_cough": "cough or cold symptoms",
                "stomach": "stomach symptoms",
                "eye": "eye symptoms",
                "eye_problem": "eye symptoms",
                "bp": "blood pressure concerns",
            }

            topics = list(dict.fromkeys(
                topic for topic in [state.topic] + list(state.extras)
                if topic and topic not in unknown and topic != "general"
            ))

            if topics:
                concerns = ", ".join(
                    labels.get(topic, topic.replace("_", " "))
                    for topic in topics
                )
                return (
                    f"Your {patient}'s most recently recorded "
                    f"health concerns are {concerns}."
                )

            return (
                f"I don't have any symptoms recorded "
                f"for your {patient} yet."
            )

        # Keep personal profile recall restricted to self.
        return None

    facts = state.facts or {}

    if re.fullmatch(
        r"(?:what is|what's|tell me|do you know|do you remember) my (?:profile |account )?name|who am i",
        low,
    ):
        name = str(state.name or "").strip()

        if name:
            return f"Your name is {name.title()}."

        return "I don't have your name yet. What should I call you?"

    if re.fullmatch(
        r"(?:what is|what's|tell me|do you remember|do you know) my age|how old am i|my age|age",
        low,
    ):
        age = getattr(state, "profile_age", None) or facts.get("age")

        if age:
            return f"You told me you are {age} years old."

        return "I don't have your age yet. How old are you?"

    if re.fullmatch(
        r"(?:what is|what was|what's|tell me|do you remember) my (?:fever )?(?:temperature|temp)",
        low,
    ):
        temp = get_symptom_facts(state, "fever").get("temp")

        if temp and str(temp).lower() not in ("unknown", "not known", "none"):
            temp = str(temp)

            if re.fullmatch(r"\d+(?:\.\d+)?[FC]", temp):
                temp = temp[:-1] + chr(176) + temp[-1]

            return f"Your last reported temperature was {temp}."

        return "I don't have a confirmed temperature reading in this consultation."

    if re.fullmatch(
        r"what (?:other )?symptoms (?:did i (?:tell you|mention|report)|do i have)|what are my symptoms|do you remember my symptoms",
        low,
    ):
        unknown = {"", "unknown", "not known", "none", "general"}

        active = []
        resolved = []
        historical = []

        def symptom_label(topic):
            return {
                "cold_cough": "cough or cold symptoms",
                "stomach": "stomach symptoms",
                "eye": "eye symptoms",
                "bp": "blood pressure concerns",
            }.get(topic, topic.replace("_", " "))

        for topic in [state.topic] + list(state.extras):
            if topic and topic not in unknown:
                label = symptom_label(topic)
                if label not in active:
                    active.append(label)

        for topic, saved in state.symptom_memory.items():
            if not topic or topic in unknown:
                continue

            label = symptom_label(topic)

            if label in active:
                continue

            if saved.get("reported_resolved"):
                if label not in resolved:
                    resolved.append(label)
            elif label not in historical:
                historical.append(label)

        parts = []

        if active:
            _detail_bits = []
            if st.facts.get("since"):
                _detail_bits.append(f"since {st.facts['since']}")
            if st.facts.get("temp"):
                _detail_bits.append(f"with a temperature of {st.facts['temp']}")
            if st.facts.get("location"):
                _detail_bits.append(f"in {st.facts['location']}")
            if st.facts.get("severity"):
                _detail_bits.append(f"({st.facts['severity']})")
            _detail_str = (" " + ", ".join(_detail_bits)) if _detail_bits else ""
            parts.append(
                "You mentioned having "
                + ", ".join(active)
                + _detail_str
                + "."
            )

        if resolved:
            parts.append(
                "You previously reported "
                + ", ".join(resolved)
                + ", which you said had settled."
            )

        if historical:
            parts.append(
                "You also previously mentioned "
                + ", ".join(historical) + "."
            )

        assoc = str(facts.get("assoc") or "").strip()

        if assoc.lower() not in unknown:
            parts.append("Your recorded additional details: " + assoc + ".")

        if parts:
            return " ".join(parts)

        return "I don't have any symptoms recorded in this consultation yet."

    if re.fullmatch(
        r"when did (?:my )?(?:fever|headache|cough|body pain|pain|symptoms|acidity|itching|rash|eye problem|heartburn|bloating|stomach pain) start|how long have i had (?:a |my )?(?:fever|headache|cough|body pain|pain)",
        low,
    ):
        recall_topic = state.topic

        for word, topic in (
            ("fever", "fever"),
            ("headache", "headache"),
            ("cough", "cold_cough"),
            ("body pain", "body_pain"),
            ("acidity", "stomach"), ("heartburn", "stomach"), ("bloating", "stomach"),
            ("stomach pain", "stomach"), ("itching", "skin"), ("rash", "skin"),
            ("eye problem", "eye_problem"),
        ):
            if word in low:
                recall_topic = topic
                break

        since = get_symptom_facts(state, recall_topic).get("since")

        if since:
            return f"You previously reported the duration as {since}."

        return "I don't have the symptom duration recorded yet."

    if any(k in low for k in (
        "where the head pain",
        "where is my headache",
        "where was my head pain",
        "head pain for me",
    )):
        facts = get_symptom_facts(state, "headache")

        loc = (
            facts.get("loc")
            or facts.get("location")
            or facts.get("detail")
        )

        if loc:
            return f"You mentioned your headache pain was on your {loc}."

        return "You have not shared the exact spot yet."

    return None



def save_symptom_memory(state):
    if not state.topic:
        return

    from copy import deepcopy

    state.symptom_memory[state.topic] = {
        "facts": deepcopy(state.facts),
        "pending": state.pending,
        "stage": state.stage,
        "asked": set(state.asked),
        "ask_count": dict(state.ask_count),
    }


def get_symptom_facts(state, topic):
    from copy import deepcopy

    if state.topic == topic:
        return deepcopy(state.facts)

    saved = state.symptom_memory.get(topic, {})
    return deepcopy(saved.get("facts", {}))


def _snapshot_facts(state):
    if getattr(state, 'facts', None):
        state.all_facts = {**getattr(state, 'all_facts', {}), **state.facts}

def prepare_turn(user_text: str, state: DialogState):
    """Returns (normalized_text, notes_for_the_LLM, in_scope). Also sets state.next_question / state.advice_now."""
    from backend.chat.human_style import looks_unclear, clean_user_text, UNCLEAR_REPLY

    norm = clean_user_text(normalize_input(_fix_voice_homophones(user_text)))
    state.advice_now = False
    state.next_question = ""

    if looks_unclear(norm) and not (state.pending in ("temp", "reading") and re.search(r"\d", norm)):
        state.next_question = UNCLEAR_REPLY
        return norm, f'The words were not clear. Only say: "{UNCLEAR_REPLY}"', True

    if (
        is_greeting(norm)
        or re.match(r"^(?:hi+|hey+|hello+|helo|hai|hae|hallo|haa+n?|ha|ok(?:ay)?|namaste)?[\s,]*(?:asha|aasha|ashaa|assistant)[\s,!?.]*$", norm, re.I)
    ):
        caretaker_intro = f"Hi {state.name}, I'm right here." if state.name else "Hi, I'm right here."
        if state.topic and state.stage not in ("done", "triage"):
            q = SLOT_ASK_BY_TOPIC.get((state.topic, state.pending), SLOT_ASK.get(state.pending or "", "")) or "Tell me, what problem are you having today?"
            state.next_question = q
            return norm, f'Say warmly in 1-2 short lines: "{caretaker_intro} {q}"', True
        if state.topic and state.stage == "triage" and state.facts:
            q = SLOT_ASK_BY_TOPIC.get((state.topic, state.pending), SLOT_ASK.get(state.pending or "", "")) or "Tell me, what problem are you having today?"
            state.next_question = q
            return norm, f'Say warmly in 1-2 short lines: "{caretaker_intro} {q}"', True
        # Reset any stale completed/empty topic on a fresh greeting
        state.topic = None
        state.pending = None
        state.stage = "triage"
        state.greeted = True
        state.next_question = "Tell me, what problem are you having today?"
        return norm, f'Say exactly: "{caretaker_intro} Tell me, what problem are you having today?"', True

    if not state.topic and re.search(
        r"\b(?:i(?:'m| am)|feeling|doing)\s+(?:very\s+|pretty\s+|quite\s+)?(?:well|good|fine|great|okay|ok|better|healthy|alright)\b|\ball\s+good\b|\bno\s+(?:problem|issue|issues|symptoms)\b",
        norm,
        re.I,
    ):
        state.next_question = ""
        who = f" {state.name}" if state.name else ""
        return norm, (
            f'Say warmly in 1-2 short lines: "That is wonderful to hear{who}! I am glad you are feeling well. '
            'Let me know anytime if you need help with symptoms, food ideas, or home remedies."'
        ), True

    low_clean = norm.lower().strip(" ?!.,")
    # Handle negative / "nothing wrong" prompts when not answering a specific active symptom slot
    if not state.topic and low_clean in {
        "no", "nope", "nah", "nothing", "nothing else", "no problem", "no issues",
        "not really", "none", "all good", "nothing much", "just checking", "i am fine",
        "i'm fine", "im fine", "i am good", "i'm good", "im good", "doing well", "no thanks", "no thank you"
    }:
        state.next_question = ""
        who = f" {state.name}" if state.name else ""
        return norm, (
            f'Say strictly in 1 short line: "Got it{who}! Let me know anytime if you need help with symptoms, food, or remedies." '
            "Do NOT ask any follow-up question. Do NOT give unsolicited tips."
        ), True

    # If consultation is at stage == "done" and user says a negative reply ("no", "nothing", "nope"), close cleanly
    if state.stage == "done" and low_clean in {"no", "nope", "nah", "nothing", "nothing else", "no thanks", "no thank you", "none", "all good"}:
        state.topic = None
        state.pending = None
        state.next_question = ""
        who = f" {state.name}" if state.name else ""
        return norm, (
            f'Say strictly in 1 short line: "Okay{who}, take good care of yourself! Reach out anytime you need help." '
            "Do NOT ask any question. Do NOT give extra tips."
        ), True

    if re.search(r"^(?:yeah,?\s*|yes,?\s*|ok(?:ay)?,?\s*)?(?:i\s*am|iam|i'm|im|doing|feeling|everything\s+is|all)\s+(?:very\s+|pretty\s+|quite\s+)?(?:well|good|fine|great|okay|ok|better|healthy|alright)\b", norm.strip(), re.I):
        state.topic = None
        state.pending = None
        state.next_question = ""
        who = f" {state.name}" if state.name else ""
        return norm, (
            f'Say warmly in 1 short line: "That is wonderful to hear{who}! I am glad you are feeling well." '
            "Do NOT ask when a symptom started. Do NOT give unsolicited tips."
        ), True

    incoming_topic = detect_topic(norm)
    has_new_topic = bool(
        incoming_topic and incoming_topic != state.topic
    )

    if state.pending == "since" and not has_new_topic:
        _low_s = norm.lower().strip(" ?!.,")
        if re.search(r"\b(?:tomorrow|tommorow|tomorow|tommrow|next\s+day|next\s+week)\b", _low_s):
            q = "That sounds like a future time. When did it actually start — today, yesterday, or this morning?"
            state.next_question = q
            return norm, f'Say politely in 1 short line: "{q}"', True
        if not re.search(
            r"\b(?:today|yesterday|yestraday|yesatraday|tonight|last\s+night|this\s+morning|this\s+evening|this\s+afternoon|morning|evening|afternoon|night|just\s+now|now|since|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an|few|couple(?:\s+of)?)\s*(?:day|days|night|nights|hr|hrs|hour|hours|week|weeks|month|months)(?:\s+ago)?)\b",
            _low_s,
        ):
            q = SLOT_ASK_BY_TOPIC.get(
                (state.topic, "since"),
                "How long have you had these symptoms?"
            )
            state.next_question = q
            return norm, f'Say politely in 1 short line: "{q}"', True

    if GOODBYE.match(norm) or re.match(r"^(?:ok(?:ay)?\s+)?(?:thank\s*you|thanks|thx|dhanyavadalu)(?:\s+(?:so\s+much|very\s+much|asha|doctor|bye|goodbye))?[.!\s]*$", norm, re.I):
        state.next_question = ""
        who = f" {state.name}" if state.name else ""
        return norm, (
            f'Say warmly and politely in 1–2 short lines: "You are very welcome{who}! Take good care of yourself, and feel free to come back and ask anytime—I will always be right here to help." '
            "Do NOT ask a question. Do NOT give medical tips."
        ), True

    new_topic = detect_topic(norm)
    is_yes = bool(YES_RE.match(norm)) and len(norm.split()) <= 5
    is_no = bool(NO_RE.match(norm)) and len(norm.split()) <= 6
    wants_food = bool(WANTS_FOOD.search(norm))
    wants_remedy = bool(WANTS_REMEDY.search(norm))
    asks_name = bool(ASKS_NAME.search(norm))

    in_scope = (
        bool(new_topic)
        or has_health_word(norm)
        or state.pending is not None
        or state.stage in ("confirm_solution", "confirm_food", "confirm_remedy")
        or is_yes
        or is_no
        or SMALLTALK.match(norm) is not None
        or asks_name
        or WANTS_LAST_SUMMARY.search(norm) is not None
        or (state.topic is not None and len(norm.split()) <= 8 and not QUESTION_WORD.search(norm))
        or (state.topic is not None and (bool(FOLLOWUP.search(norm)) or bool(re.search(r"\d", norm))))
    )
    if not in_scope:
        q = "How are you feeling today?"
        state.next_question = q
        return norm, "", False

    answered, first_mention, extra_label = state.pending, False, None

    fever_denied = (
        state.topic == "fever"
        and new_topic
        and new_topic != "fever"
        and re.search(
            r"\b(?:no fever|don't have fever|do not have fever|"
            r"no longer have fever)\s*(?:now)?\s*"
            r"(?:,?\s*but|,?\s*however)\b",
            norm.lower().replace(chr(8217), "'"),
        )
        and not state.facts.get("_high_fever_alert")
        and not state.facts.get("_temp_correction")
    )

    _is_associated_addon = bool(
        state.topic == "fever"
        and new_topic in {"body_pain", "cold_cough", "headache", "stomach"}
        and re.search(r"\b(?:also|along\s+with|as\s+well)\b", norm)
        and not fever_denied
    )
    if _is_associated_addon:
        if new_topic not in state.extras:
            state.extras.append(new_topic)
        new_topic = None

    if new_topic and new_topic != state.topic and (
        fever_denied or not (state.pending and NEGATED.search(norm))
    ):
        if state.topic and state.stage == "triage":
            if (
                state.facts.get("_high_fever_alert")
                or state.facts.get("_temp_correction")
            ):
                if new_topic not in state.extras:
                    state.extras.append(new_topic)
                state.next_question = ""
                return norm, "Prioritize the unresolved high temperature alert.", True

            previous_topic = state.topic
            save_symptom_memory(state)

            saved = state.symptom_memory.get(new_topic, {})

            from copy import deepcopy

            state.topic = new_topic
            state.last_topic = new_topic
            state.facts = deepcopy(saved.get("facts", {}))
            state.pending = None
            state.stage = "triage"
            state.asked = set(saved.get("asked", set()))
            state.ask_count = {}
            state.advised = False
            state.food_flow = False
            state.tip_index = 0
            answered = None
            first_mention = True

            state.extras = [
                topic for topic in state.extras
                if topic != new_topic
            ]

            if fever_denied:
                state.extras = [
                    topic for topic in state.extras
                    if topic != previous_topic
                ]
                state.symptom_memory[previous_topic]["reported_resolved"] = True
            elif previous_topic not in state.extras:
                state.extras.append(previous_topic)

            extra_label = LABEL.get(new_topic, new_topic.replace("_", " "))
        else:
            if state.topic:
                save_symptom_memory(state)
            state.topic, state.pending, state.facts, state.advised = new_topic, None, {}, False
            state.stage = "triage"
            state.extras, state.tip_index, state.asked, state.ask_count = [], 0, set(), {}
            state.food_flow, state.context, answered, first_mention = False, "", None, True
            state.last_topic = new_topic
            if state.name:
                _LAST_USER_TOPIC[state.name.lower()] = new_topic
    elif state.topic is None:
        state.topic, state.facts, first_mention, state.stage = "general", {}, True, "triage"

    state.context = (state.context + " " + norm)[-400:]
    extract_facts(norm, state)
    answering = bool(answered and answered in state.facts)
    if answering:
        wants_food = False
        wants_remedy = False

    if wants_food and state.topic and state.stage == "triage":
        state.food_flow = True

    notes: list[str] = []
    if norm.lower() != (user_text or "").lower().strip():
        notes.append(f'Speech-to-text may have misheard. They meant: "{norm}". Do not mention any correction.')
    if state.name:
        notes.append(f"Patient name is {state.name}. Address them warmly by their first name ({state.name}) naturally.")
    if state.facts:
        notes.append("Already known (never ask again): " + "; ".join(f"{k}: {v}" for k, v in state.facts.items()))

    # Answer explicit food and remedy questions using patient context.
    if (wants_food or wants_remedy) and not answering:
        state.advice_now = True
        state.advised = True
        state.stage = "done"
        state.pending = None
        state.next_question = ""

        notes.append(
            "Answer the exact food or remedy question directly. "
            "Consider all known conditions, allergies and restrictions. "
            "Respect the patient's preferences. "
            "Do not recommend unwanted remedies. "
            "Do not force a fixed meal or offer another service. "
            "Ask only if essential information is missing."
        )

        return norm, "\n".join(notes), True

    # Stage 1: Triage (2-3 questions, 1 at a time)
    if state.stage == "triage":
        required = (FOOD_REQUIRED.get(state.topic, []) if state.food_flow else REQUIRED.get(state.topic, ["since", "assoc"]))
        missing = next((s for s in required if s not in state.facts), None)
        if missing and state.ask_count.get(missing, 0) >= 1:
            state.facts[missing] = "not known"
            missing = next((s for s in required if s not in state.facts), None)

        if missing:
            q = SLOT_ASK_BY_TOPIC.get((state.topic, missing), SLOT_ASK[missing])
            if state.topic == "cold_cough" and missing == "detail" and "cough" not in state.context.lower():
                q = "Do you also have a cough?"
            state.pending = missing
            state.ask_count[missing] = state.ask_count.get(missing, 0) + 1
            if asks_name:
                instr = f"say their name is {state.name}" if state.name else "say you don't know their name yet"
            elif extra_label:
                instr = f"acknowledge the {extra_label} gently in a few words"
            elif first_mention:
                instr = 'express brief warmth like "Sorry to hear that"'
            elif answering:
                instr = "acknowledge briefly in two words"
            else:
                instr = "reply gently in a few words"
            state.next_question = q
            notes.append(_format_note(instr, q))
            return norm, "\n".join(notes), True

        # Complete intake without forcing a permission question.
        state.pending = None
        state.stage = "confirm_solution"
        state.next_question = ""

        notes.append(
            "Use the reported symptoms and known patient details. "
            "Explain possible causes without confirming a diagnosis. "
            "Provide practical next steps and relevant warning signs. "
            "Do not ask permission to provide guidance. "
            "Do not automatically offer food or remedies."
        )

        return norm, "\n".join(notes), True

    # Only explicit permission can advance confirmation stages.
    if state.stage in ("confirm_solution", "confirm_food", "confirm_remedy"):
        permission = permission_answer(norm)

        if permission is None:
            state.stage = "done"
            state.pending = None
            state.next_question = None
            notes.append(
                "Answer the current user message using patient context. "
                "Do not assume permission or force the previous stage. "
                "Prioritize medical safety."
            )
            return norm, "\n".join(notes), True

        is_yes = permission == "yes"
        is_no = permission == "no"

    # Stage 2: Permission gate for solution
    if state.stage == "confirm_solution":
        topic_key = state.topic or "general"
        if is_no:
            state.stage = "confirm_food"
            q = "No problem. Would you like a time-based food suggestion instead?"
            state.next_question = q
            notes.append(_format_note("respect their choice politely in 2 words without giving medical steps", q))
            return norm, "\n".join(notes), True
        # Default / Yes -> deliver concise solution, then offer time-based food
        sol = SOLUTION_TEXT.get(topic_key, SOLUTION_TEXT["general"])
        state.advice_now = True
        state.advised = True
        state.stage = "confirm_food"
        q = "Shall I suggest some food?"
        state.next_question = q
        notes.append(_format_note(f'share this concise solution: "{sol}"', q))
        return norm, "\n".join(notes), True

    # Stage 3: Permission gate for time-based food suggestion
    if state.stage == "confirm_food":
        topic_key = state.topic or "general"
        if is_no:
            state.stage = "confirm_remedy"
            q = "Okay, no food suggestions. Shall I suggest a home remedy?"
            state.next_question = q
            notes.append(_format_note("acknowledge politely in 2 words without listing foods", q))
            return norm, "\n".join(notes), True
        meal = TIME_FOOD_BY_TOPIC.get(topic_key, TIME_FOOD_BY_TOPIC["general"])[_time_slot_ist()]
        state.advice_now = True
        state.stage = "confirm_remedy"
        q = "Shall I suggest a home remedy?"
        state.next_question = q
        notes.append(_format_note(f'give ONLY this 1 time-based food suggestion: "{meal}"', q))
        return norm, "\n".join(notes), True

    # Stage 4: Permission gate for 1 home remedy
    if state.stage == "confirm_remedy":
        topic_key = state.topic or "general"
        state.stage = "done"
        if is_no:
            q = "No problem! Take care and rest well. Let me know anytime if you need help with any health concern."
            state.next_question = q
            notes.append(_format_note("acknowledge warmly in 2 words without giving remedies", q))
            return norm, "\n".join(notes), True
        rem = SINGLE_REMEDY.get(topic_key, SINGLE_REMEDY["general"])
        state.advice_now = True
        q = "Is there anything else troubling you?"
        state.next_question = q
        notes.append(_format_note(f'give ONLY this 1 home remedy: "{rem}"', q))
        return norm, "\n".join(notes), True

    # Stage 5: Done / general follow-up
    if asks_name:
        instr = f"say their name is {state.name}" if state.name else "say you don't know their name yet"
    elif WANTS_WHY.search(norm):
        topic_key = state.topic or "general"
        instr = f'explain briefly: "{PROBLEM_SUMMARY.get(topic_key, PROBLEM_SUMMARY["general"])}"'
    else:
        instr = "answer their question directly in 1–2 short, warm lines without repeating previous tips"
    state.next_question = ""
    notes.append(
        instr + ". Ask a follow-up question only when necessary."
    )
    return norm, "\n".join(notes), True
