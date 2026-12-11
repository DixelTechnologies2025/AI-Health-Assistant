"""
dialog_state.py - CarePulse conversation flow (voice + chat), any disease.
"""
import difflib
import re
import unicodedata
from dataclasses import dataclass, field

REPLY_LANG_TO_STT = {"simple english": "en", "english": "en", "telugu": "te", "hindi": "hi"}
OFF_SCOPE_REPLY = "I can help with Fever, Diabetes, Headaches, Skin Allergies, Gastric Problems, Skin Diseases, and Cough & Cold."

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
    (r"\bi\s+have\s+a\s+feeling\b", "I have a fever"),
    (r"\bi\s+have\s+if\s+you\s+are\b", "I have a fever"),
    (r"\bvested\s+debt\b", "yesterday"),
    (r"\bwest(?:er|ern)\s+day\b", "yesterday"),
]
VOCAB = ["fever", "cough", "cold", "headache", "vomiting", "diarrhea", "pain", "yesterday", "today", "tablet",
         "medicine", "paracetamol", "stomach", "throat", "weakness", "dizzy", "breathing", "diabetes", "pressure",
         "sugar", "thyroid", "asthma", "allergy", "infection", "cholesterol", "constipation", "acidity", "itching"]
GREETING = re.compile(r"^(hi+|hey+|hello+|helo|hai|hae|hallo|namaste|good (morning|evening|afternoon))\W*$", re.I)
GOODBYE = re.compile(r"^(?:(?:ok(?:ay)?|alright|thanks?(?: you)?|thank you(?: so much)?|fine|got it)[,\s]+)?(?:bye+|good ?bye|good ?night|see you|take care)\W*$", re.I)
SMALLTALK = re.compile(r"^(ok(ay)?|thanks?( you)?|thank you( so much)?|alright|fine|got it|cool)\W*$", re.I)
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
    "dengue", "malaria", "covid", "anemia", "anaemia", "pcos", "arthritis", "joint", "back", "knee", "eye", "ear",
    "tooth", "urine", "acne", "pimple", "eczema", "anxiety", "stress", "bleeding", "burning", "gas", "bloating",
    "nausea", "period", "periods", "cramps", "pill", "injury", "wound", "swollen", "dizziness",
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
        if len(core) >= 4 and core not in VOCAB:
            m = difflib.get_close_matches(core, VOCAB, n=1, cutoff=0.8)
            if m:
                tok = tok.lower().replace(core, m[0])
        out.append(tok)
    return " ".join(out)


TOPIC_KEYS = {
    "fever": ["fever", "temperature", "jwaram"],
    "diabetes": ["diabetes", "diabetic", "sugar", "blood sugar"],
    "headache": ["headache", "head ache", "migraine", "head pain", "thala noppi", "my head", "head hurt",
                 "head is pain", "head paining"],
    "skin_allergy": ["skin allergy", "allergy", "allergic", "hives", "urticaria", "allergic rash"],
    "stomach": ["stomach", "gastric", "gastritis", "acidity", "gas", "vomit", "vomiting", "diarrhea",
                "loose motion", "constipation", "nausea", "indigestion", "bloating", "heartburn"],
    "skin": ["skin", "skin disease", "rash", "itch", "itching", "eczema", "acne", "pimple", "fungal",
             "ringworm", "psoriasis", "dermatitis"],
    "cold_cough": ["cold", "cough", "runny nose", "sneez", "sore throat", "jalubu", "daggu", "phlegm"],
}
LABEL = {
    "cold_cough": "cough and cold",
    "stomach": "gastric trouble",
    "skin_allergy": "skin allergy",
    "skin": "skin problem",
}

SLOT_ASK = {"since": "Since when do you have it?", "temp": "Do you know your temperature?",
            "reading": "What was your last sugar reading?", "where": "Which part of the body is it on?"}
SLOT_ASK_BY_TOPIC = {
    ("fever", "since"): "Since when do you have the fever?",
    ("headache", "since"): "Since when do you have the headache?",
    ("diabetes", "reading"): "What was your last sugar reading, fasting or after food?",
    ("stomach", "since"): "Since when do you have this gastric problem?",
    ("skin_allergy", "where"): "Which part of the body has the skin allergy?",
    ("skin", "where"): "Which part of the skin is affected?",
    ("cold_cough", "since"): "Since when do you have the cough or cold?",
}
REQUIRED = {
    "fever": ["since", "temp"],
    "diabetes": ["reading"],
    "headache": ["since"],
    "skin_allergy": ["where", "since"],
    "stomach": ["since"],
    "skin": ["where", "since"],
    "cold_cough": ["since"],
    "general": ["since"],
}
FOOD_REQUIRED = {"fever": ["temp"]}

TIPS = {
    "fever": ["Please rest and drink plenty of water or ORS.", "Wear light cotton clothes and keep the room cool.",
              "A cool, damp cloth on your forehead can help.", "Soft food like rice kanji, idli or dal soup is good now.",
              "See a doctor if the fever goes above 103 or stays more than 3 days."],
    "diabetes": ["Take your medicine exactly as your doctor said.", "Try to eat at the same times every day.",
                 "A 10 minute walk after meals really helps.", "Ragi or jowar roti with vegetables and dal is a good meal.",
                 "Call your doctor if your sugar is very high or very low."],
    "headache": ["Rest in a quiet, dim room for a while.", "Drink a full glass of water.",
                 "Take a break from your phone and screens.", "A cool cloth on your forehead can help.",
                 "Go to a doctor at once if the pain is sudden and very strong, or with weakness or blurry vision."],
    "skin_allergy": ["Avoid scratching and stay away from any new soap, food, or dust trigger.",
                     "A cool, damp cloth on the area can calm itching and redness.",
                     "Wear loose, soft cotton clothes so the skin can breathe.",
                     "Call 108 or go to a hospital at once if your lips or face swell or breathing becomes hard."],
    "stomach": ["Sip ORS or clean water slowly and often.", "Eat light food like rice kanji, soft idli, or curd rice.",
                "Avoid oily, spicy, sour, and heavy food for now.",
                "See a doctor if you see blood, have strong stomach pain, or cannot keep water down."],
    "skin": ["Please try not to scratch it.", "A cool, clean cloth can calm the itching.",
             "Keep the skin clean and dry, and avoid harsh soaps.",
             "See a doctor if it spreads fast, oozes, or comes with fever."],
    "cold_cough": ["Please rest and sip warm water often.", "Steam inhalation can ease a blocked nose.",
                   "A warm salt-water gargle helps a sore throat.", "Warm soup or rasam will feel good now.",
                   "See a doctor if you have breathing trouble, chest pain, or the cough lasts over 2 weeks."],
    "general": ["Please rest and drink enough water.", "Eat light, simple food.",
                "See a doctor if it gets worse or lasts more than 3 days."],
}
FOLLOWUP_Q = {
    "fever": ["Are you having any body pain or chills?", "Did you take any medicine today?",
              "Are you drinking enough water?", "Do you feel hungry now?"],
    "diabetes": ["Which medicine do you take?", "Did you eat on time today?", "Do you feel very thirsty or tired?"],
    "headache": ["Is the pain on one side or all over?", "Did you sleep well last night?",
                 "Did you eat on time today?", "Any vomiting or blurry vision?"],
    "skin_allergy": ["Did you try any new food, medicine, or soap?", "Is it itching or swelling?", "Is it spreading?"],
    "stomach": ["Any acidity, gas, vomiting, or loose motion?", "What did you eat last?", "Are you able to drink water?"],
    "skin": ["Is it itching or burning a lot?", "How long has it been there?", "Is it spreading?"],
    "cold_cough": ["Is it a dry cough or with phlegm?", "Do you have fever also?", "Is your throat paining?"],
    "general": ["Is it getting better or worse?", "Did you take any medicine?", "Are you able to eat and sleep?"],
}
GENERIC_Q = ["How are you feeling now?", "Would you like a food idea?", "Want a simple home remedy?",
             "Is anything else troubling you?"]


def register_doc_topics(file_names: list[str]):
    return  # Strict 7-disease scope enforced
    """Teach the flow the diseases in your ChromaDB documents, e.g. 'Thyroid_Guide.docx' -> topic 'thyroid'."""
    for fn in file_names:
        base = re.sub(r"\.(docx?|pdf|txt)$", "", fn, flags=re.I)
        base = re.sub(r"[_\-]+", " ", base)
        base = re.sub(r"\b(report|guide|notes?|document|info|information|faq|handbook|diet|plan)\b", "", base, flags=re.I)
        name = re.sub(r"\s+", " ", base).strip().lower()
        if len(name) >= 3 and not any(name in keys for keys in TOPIC_KEYS.values()):
            TOPIC_KEYS.setdefault(name.replace(" ", "_"), [name])
            HEALTH_WORDS.update(name.split())


@dataclass
class DialogState:
    name: str | None = None
    greeted: bool = False
    topic: str | None = None
    pending: str | None = None
    facts: dict = field(default_factory=dict)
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
    return st


def detect_topic(text: str) -> str | None:
    t = text.lower()
    for topic, keys in TOPIC_KEYS.items():
        if any(re.search(r"\b" + re.escape(k), t) for k in keys):
            return topic
    return None


_TEMP_F = re.compile(r"\b(9[5-9]|10[0-7])(?:\.\d)?\b")
_TEMP_C = re.compile(r"\b(3[5-9]|4[0-2])(?:\.\d)?\s*(?:c\b|°c|degrees?|celsius)", re.I)
_BP = re.compile(r"\b(\d{2,3})\s*(?:/|by|over)\s*(\d{2,3})\b", re.I)
_SUGAR = re.compile(r"\b(\d{2,3})\b")
_SINCE = re.compile(r"(day before yesterday|yesterday|today|last night|this morning|since \w+|\d+\s*(?:day|days|hour|"
                    r"hours|week|weeks|month|months)|two days|three days|a day|a week|few days)", re.I)
_WHERE = re.compile(r"\b(face|hands?|arms?|legs?|back|neck|chest|stomach|scalp|feet|foot|body|thighs?|armpit|groin|"
                    r"fingers?|toes?|eyes?|lips?)\b", re.I)


def extract_facts(text: str, state: DialogState):
    f = state.facts
    if (m := _TEMP_F.search(text)) and state.topic in ("fever", None):
        f["temp"] = f"{m.group(0)}F"
    elif (m := _TEMP_C.search(text)) and state.topic in ("fever", None):
        f["temp"] = f"{m.group(1)}C"
    elif state.topic == "fever" and state.pending == "temp" and (m := re.search(r"\b(3[5-9]|4[0-2])(?:\.\d)?\b", text)):
        f["temp"] = f"{m.group(0)}C"
    if (m := _BP.search(text)):
        f["reading"] = f"{m.group(1)}/{m.group(2)}"
    elif state.topic == "diabetes" and (m := _SUGAR.search(text)) and 40 <= int(m.group(1)) <= 600:
        f["reading"] = f"{m.group(1)} mg/dL"
    if (m := _SINCE.search(text)):
        f["since"] = m.group(1).lower()
    if state.topic in ("skin", "skin_allergy") and (m := _WHERE.search(text)):
        f["where"] = m.group(1).lower()
    if state.pending and state.pending not in f and len(text.split()) <= 10:
        if state.pending == "where":
            f["where"] = text.strip(" .")
        elif re.search(r"\b(don'?t know|not sure|no idea|didn'?t check|haven'?t (checked|measured)|not checked)\b", text, re.I):
            f[state.pending] = "not known"


def is_greeting(text: str) -> bool:
    return bool(GREETING.match(_strip_accents(text).strip()))


def has_health_word(text: str) -> bool:
    return any(w in HEALTH_WORDS for w in re.findall(r"[a-z]+", text.lower()))


def _next_followup(state: DialogState) -> str:
    topic_qs = FOLLOWUP_Q.get(state.topic or "general", FOLLOWUP_Q["general"])
    total_asked = len(state.asked) + len(state.ask_count)
    if total_asked >= 3 or len(state.asked) >= 1:
        return ""
    for q in topic_qs:
        if q not in state.asked:
            state.asked.add(q)
            return q
    return ""


def _format_note(instr: str, question: str = "") -> str:
    q_part = (
        f'End with one brief, gentle question along the lines of "{question}" (keep total questions across the whole chat to 3 or 4 max).'
        if question
        else "Do NOT ask another question; conclude warmly so the user feels calm and supported."
    )
    return (
        "STYLE: Respond quickly, warmly, and calmly like a caring family doctor friend so the user never panics. "
        f"First {instr}. {q_part} No bullet points, no markdown, no scary jargon."
    )


def _fix_voice_homophones(text: str) -> str:
    t = text or ""
    t = re.sub(r"\bwestern\s+day\b|\bvested\s+debt\b|\byester\s+day\b", "yesterday", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*one\b", "101", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*two\b", "102", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*three\b", "103", t, flags=re.I)
    t = re.sub(r"\bone\s*[,\-]?\s*(?:not|naught|nought|knot)\s*[,\-]?\s*four\b", "104", t, flags=re.I)
    t = re.sub(r"\bhome\s+(?:reminisc\w*|remid\w*|remad\w*|remedi\w*)\b", "home remedies", t, flags=re.I)
    return t


def prepare_turn(user_text: str, state: DialogState):
    """Returns (normalized_text, notes_for_the_LLM, in_scope). Also sets state.next_question / state.advice_now."""
    from backend.chat.human_style import looks_unclear, clean_user_text, UNCLEAR_REPLY

    norm = clean_user_text(normalize_input(_fix_voice_homophones(user_text)))
    state.advice_now = False
    state.next_question = ""

    if looks_unclear(norm):
        state.next_question = UNCLEAR_REPLY
        return norm, f'The words were not clear. Only say: "{UNCLEAR_REPLY}"', True

    if (is_greeting(norm) or norm.strip(' ,.!?-_').lower() in {'asha','aasha','ashaa','hi asha','hello asha','hey asha','ok asha','okay asha','namaste asha','assistant','hi assistant'}) or re.match(r"^(?:hi|hello|hey|ok(?:ay)?|namaste)?[\s,]*(?:asha|aasha|ashaa|assistant)[\s,!?.]*$", norm, re.I):
        if state.greeted or state.topic:
            q = SLOT_ASK_BY_TOPIC.get((state.topic, state.pending), SLOT_ASK.get(state.pending or "", "")) \
                or (_next_followup(state) if state.topic else "How are you feeling today?")
            state.next_question = q
            return norm, _format_note('reassure them warmly with "I\'m right here"', q), True
        state.greeted = True
        hello = f"Hi {state.name}!" if state.name else "Hi!"
        state.next_question = "How are you feeling today?"
        return norm, f'Say exactly: "{hello} How are you feeling today?"', True

    if GOODBYE.match(norm) or re.match(r"^(?:ok(?:ay)?\s+)?(?:thank\s*you|thanks|thx|dhanyavadalu)(?:\s+(?:so\s+much|very\s+much|asha|doctor|bye|goodbye))?[.!\s]*$", norm, re.I):
        state.next_question = ""
        who = f" {state.name}" if state.name else ""
        return norm, (
            f'FORMAT: reply in 1 short warm sentence (under 14 words), like '
            f'"You\'re welcome{who}! Take care and rest well. Bye!" '
            "Do NOT ask a question. Do NOT give medical tips."
        ), True

    if SMALLTALK.match(norm):
        q = "How are you feeling now?"
        state.next_question = q
        return norm, _format_note("reply warmly in two or three words", q), True

    new_topic = detect_topic(norm)
    in_scope = (bool(new_topic) or has_health_word(norm) or state.pending is not None
                or ASKS_NAME.search(norm) is not None
                or WANTS_LAST_SUMMARY.search(norm) is not None
                or (state.topic is not None and len(norm.split()) <= 8 and not QUESTION_WORD.search(norm))
                or (state.topic is not None and (bool(FOLLOWUP.search(norm)) or bool(re.search(r"\d", norm)))))
    if not in_scope:
        q = "How are you feeling today?"
        state.next_question = q
        return norm, "", False

    answered, first_mention, extra_label = state.pending, False, None
    if new_topic and new_topic != state.topic and not (state.pending and NEGATED.search(norm)):
        if state.topic and not state.advised:
            if new_topic not in state.extras:
                state.extras.append(new_topic)
            extra_label = LABEL.get(new_topic, new_topic.replace("_", " "))
        else:
            state.topic, state.pending, state.facts, state.advised = new_topic, None, {}, False
            state.extras, state.tip_index, state.asked, state.ask_count = [], 0, set(), {}
            state.food_flow, state.context, answered, first_mention = False, "", None, True
    elif state.topic is None:
        state.topic, state.facts, first_mention = "general", {}, True
    state.context = (state.context + " " + norm)[-400:]

    extract_facts(norm, state)
    answering = bool(answered and answered in state.facts)
    wants_food = bool(WANTS_FOOD.search(norm)) and not answering
    wants_remedy = bool(WANTS_REMEDY.search(norm)) and not answering
    asks_name = bool(ASKS_NAME.search(norm))
    if wants_food and state.topic and not state.advised:
        state.food_flow = True

    required = (FOOD_REQUIRED.get(state.topic, []) if (state.food_flow and not state.advised)
                else REQUIRED.get(state.topic, ["since"]))
    missing = next((s for s in required if s not in state.facts), None)
    if missing and state.ask_count.get(missing, 0) >= 1:
        state.facts[missing] = "not known"
        missing = next((s for s in required if s not in state.facts), None)

    notes: list[str] = []
    if norm.lower() != (user_text or "").lower().strip():
        notes.append(f'Speech-to-text may have misheard. They meant: "{norm}". Do not mention any correction.')
    if state.name:
        notes.append(f"Patient name is {state.name}. Address them warmly by their first name ({state.name}) naturally.")
    if state.facts:
        notes.append("Already known (never ask again): " + "; ".join(f"{k}: {v}" for k, v in state.facts.items()))

    if missing:
        q = SLOT_ASK_BY_TOPIC.get((state.topic, missing), SLOT_ASK[missing])
        state.pending = missing
        state.ask_count[missing] = state.ask_count.get(missing, 0) + 1
        if asks_name:
            instr = f"say their name is {state.name}" if state.name else "say you don't know their name yet"
        elif extra_label:
            instr = f"show care for the {extra_label} too, in a few words"
        elif first_mention:
            instr = 'say a few caring words, like "Oh no, sorry to hear that" (vary the words)'
        elif answered and answered in state.facts:
            instr = "thank them in two or three words"
        elif state.ask_count[missing] > 1:
            instr = "say a few gentle words and ask again in different words"
        else:
            instr = "say a few caring words"
        state.next_question = q
        notes.append(_format_note(instr, q))
        return norm, "\n".join(notes), True

    state.pending = None
    tips = TIPS.get(state.topic, TIPS["general"])
    if asks_name:
        q = _next_followup(state)
        instr = f"say their name is {state.name}" if state.name else "say you don't know their name yet"
    elif wants_food or wants_remedy:
        state.advice_now = True
        state.food_flow = False
        state.advised = True
        q = _next_followup(state)
        instr = ("name 2 simple Indian foods for this time of day directly in one short sentence without stating the clock time"
                 if wants_food else "give 1 safe home remedy directly in one short sentence")
    elif WANTS_WHY.search(norm):
        q = _next_followup(state)
        instr = "explain in one short sentence what it may be, and say you can't be sure"
    elif state.tip_index < len(tips):
        tip = tips[state.tip_index]
        state.tip_index += 1
        state.advised = True
        state.food_flow = False
        q = _next_followup(state)
        lead = ""
        if extra_label:
            lead = f"first reassure them warmly about the {extra_label} too, then "
        elif answered and answered in state.facts:
            lead = "reassure them calmly so they don't panic, then "
        instr = (
            f'{lead}give practical care starting with "{tip}", plus 1 simple Indian food idea, '
            "1 safe home remedy, and clear warning signs for when to consult a doctor"
        )
    else:
        q = ""
        instr = "respond directly and warmly to what they just said, keeping the conversation natural and supportive"
    state.next_question = q
    notes.append(_format_note(instr, q))
    return norm, "\n".join(notes), True
