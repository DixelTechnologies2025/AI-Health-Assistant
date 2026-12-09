"""
dialog_state.py - the CarePulse conversation flow (voice + chat), for ANY disease.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

from backend.chat.human_style import UNCLEAR_REPLY, clean_user_text, looks_unclear

REPLY_LANG_TO_STT = {"simple english": "en", "english": "en", "telugu": "te", "hindi": "hi"}
OFF_SCOPE_REPLY = "I can help with health, symptoms and food. Tell me how you are feeling."

PHRASE_FIXES = [
    (r"\bw[ea]st(?:er|ar|a)?\s*day\b", "yesterday"),
    (r"\byes?ter\s*day\b", "yesterday"),
    (r"\bf[ie]+v(?:ar|er|re|ur)\b", "fever"),
    (r"\bfi+v(?:ar|er)\b", "fever"),
    (r"\b(?:ad|a)\s+haf[ie]\b", "I have"),
    (r"\bto\s*day\b", "today"),
    (r"\blast\s*nite\b", "last night"),
]
VOCAB = [
    "fever", "cough", "cold", "headache", "vomiting", "diarrhea", "pain", "yesterday", "today", "tablet",
    "medicine", "paracetamol", "stomach", "throat", "weakness", "dizzy", "breathing", "diabetes", "pressure",
    "sugar", "thyroid", "asthma", "allergy", "infection", "cholesterol", "constipation", "acidity", "itching",
]
GREETING = re.compile(r"^(hi+|hey+|hello+|helo|hai|hae|hallo|namaste|good (morning|evening|afternoon))\W*$", re.I)
SMALLTALK = re.compile(r"^(ok(ay)?|thanks?( you)?|thank you( so much)?|bye|good ?night|alright|fine|got it|cool)\W*$", re.I)
FOLLOWUP = re.compile(r"\b(it|this|that|these|those|why|how long|how many|can i|should i|will it|is it|does it|safe|normal|worry|serious)\b", re.I)
NEGATED = re.compile(r"\b(no|not|without|don't|dont|nothing|never)\b", re.I)
WANTS_FOOD = re.compile(r"\b(food|foods|eat|eating|diet|meal|meals|breakfast|lunch|dinner|snack|snacks|tiffin)\b", re.I)
WANTS_REMEDY = re.compile(r"\b(remed\w*|home|natural|tips?|cure|relief|treat\w*)\b", re.I)
WANTS_WHY = re.compile(r"\b(what is the problem|why|what happened|reason|cause|what is this|what is it)\b", re.I)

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
    "cold_cough": ["cold", "cough", "runny nose", "sneez", "sore throat", "jalubu", "daggu"],
    "headache": ["headache", "head ache", "migraine", "head pain", "thala noppi"],
    "stomach": ["stomach", "acidity", "gas", "vomit", "diarrhea", "loose motion", "constipation", "nausea",
                "indigestion", "bloating"],
    "skin": ["skin", "rash", "itch", "eczema", "acne", "pimple", "fungal", "ringworm", "hives", "allergy"],
    "diabetes": ["diabetes", "diabetic", "sugar"],
    "high_bp": ["bp", "blood pressure", "hypertension"],
    "period": ["period", "periods", "menstrual", "cramps"],
}

SLOT_Q = {
    "since": "when it started",
    "temp": "their temperature (for example 101)",
    "reading": "their latest reading",
    "where": "which part of the body it is on",
}
REQUIRED = {
    "fever": ["since", "temp"],
    "cold_cough": ["since"],
    "headache": ["since"],
    "stomach": ["since"],
    "skin": ["where", "since"],
    "diabetes": ["reading"],
    "high_bp": ["reading"],
    "period": ["since"],
    "general": ["since"],
}
SLOT_Q_BY_TOPIC = {
    ("diabetes", "reading"): "their latest sugar reading, and whether it was fasting or after food",
    ("high_bp", "reading"): "their latest BP reading",
}
FOOD_REQUIRED = {"fever": ["temp"]}

ADVICE = {
    "fever": "rest, drink fluids or ORS, paracetamol only as the label or doctor says; see a doctor if fever is above "
             "103F, lasts more than 3 days, or comes with trouble breathing, rash, a baby or an elderly person",
    "cold_cough": "rest, warm fluids, steam, warm salt-water gargle; see a doctor for trouble breathing, wheezing, "
                  "fever over 3 days, cough over 2 weeks, or blood in phlegm",
    "headache": "rest in a quiet room, drink water, eat on time; call 108 or see a doctor at once for a sudden very "
                "severe headache, after a head injury, with stiff neck, fever, vision or speech trouble, or weakness",
    "stomach": "sip ORS or clean water, eat light food, rest; see a doctor for blood, black stool, severe pain, "
               "not able to keep fluids down, signs of dehydration, more than 2 days, or a baby, elderly or pregnant person",
    "skin": "keep the skin clean and dry, wear loose cotton clothes, do not scratch, use a cool compress; see a doctor "
            "if it spreads fast, has pus, comes with fever, lasts more than a week, or the lips or face swell or "
            "breathing is hard (call 108 for that)",
    "diabetes": "keep meal times regular, take medicine exactly as the doctor said, light walking; contact the doctor "
                "soon for very high readings (above about 300) or low readings (below 70); call 108 for confusion, "
                "fainting, or heavy sweating with shaking",
    "high_bp": "sit and rest 5 minutes then measure again, use less salt, take medicine as the doctor said; call 108 "
               "if BP is very high with chest pain, bad headache, vision change, breathlessness, or weakness",
    "period": "warm compress, rest, fluids; see a doctor for very heavy bleeding (a pad every hour), severe pain, "
              "fainting, or if pregnancy is possible",
    "general": "simple comfort care and rest, say clearly you cannot be sure what it is, and say when to see a doctor "
               "or go to a hospital",
}


def register_doc_topics(file_names: list[str]):
    """Teach the flow the diseases in your ChromaDB documents, e.g. 'Thyroid_Guide.docx' -> topic 'thyroid'."""
    for fn in file_names:
        base = re.sub(r"\.(docx?|pdf|txt|md)$", "", fn, flags=re.I)
        base = re.sub(r"[_\-]+", " ", base)
        base = re.sub(r"\b(report|guide|notes?|document|info|information|faq|handbook|diet|plan)\b", "", base, flags=re.I)
        name = re.sub(r"\s+", " ", base).strip().lower()
        if len(name) >= 3 and not any(name in keys for keys in TOPIC_KEYS.values()):
            key = name.replace(" ", "_")
            TOPIC_KEYS.setdefault(key, [name])
            HEALTH_WORDS.update(name.split())


@dataclass
class DialogState:
    name: str | None = None
    greeted: bool = False
    topic: str | None = None
    pending: str | None = None
    facts: dict = field(default_factory=dict)
    advised: bool = False
    food_flow: bool = False
    advice_now: bool = False
    context: str = ""


_STATES: dict[str, DialogState] = {}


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
_SINCE = re.compile(
    r"(day before yesterday|yesterday|today|last night|this morning|since \w+|\d+\s*(?:day|days|hour|"
    r"hours|week|weeks|month|months)|two days|three days|a day|a week|few days)",
    re.I,
)
_WHERE = re.compile(
    r"\b(face|hands?|arms?|legs?|back|neck|chest|stomach|scalp|feet|foot|body|thighs?|armpit|groin|"
    r"fingers?|toes?|eyes?|lips?)\b",
    re.I,
)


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
    if state.topic == "skin" and (m := _WHERE.search(text)):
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


def prepare_turn(user_text: str, state: DialogState):
    """Returns (normalized_text, notes_for_the_LLM, in_scope)."""
    norm = clean_user_text(normalize_input(user_text))
    notes: list[str] = []
    state.advice_now = False

    if looks_unclear(norm):
        return norm, f'The words were not clear. Only say: "{UNCLEAR_REPLY}"', True

    if is_greeting(norm):
        hello = (
            f'Say: "Hi {state.name}! How are you feeling today?"'
            if state.name
            else 'Say: "Hi! How are you feeling today?"'
        )
        if state.greeted:
            notes.append(
                'They greeted again. Do NOT repeat the earlier greeting. Say one short friendly line like '
                '"I\'m here." and continue.'
            )
            notes.append(f"Continue with the open topic ({state.topic})." if state.topic else "Ask how they feel.")
        else:
            state.greeted = True
            notes.append(hello + " Keep it that short and warm.")
        return norm, "\n".join(notes), True

    if SMALLTALK.match(norm):
        return norm, "Reply warmly in one short line and ask if they need anything else. Do not repeat earlier advice.", True

    new_topic = detect_topic(norm)
    in_scope = (
        bool(new_topic)
        or has_health_word(norm)
        or state.pending is not None
        or (state.topic is not None and (bool(FOLLOWUP.search(norm)) or bool(re.search(r"\d", norm))))
    )
    if not in_scope:
        return norm, "", False

    answered, first_mention = state.pending, False
    if new_topic and new_topic != state.topic and not (state.pending and NEGATED.search(norm)):
        state.topic, state.pending, state.facts, state.advised = new_topic, None, {}, False
        state.food_flow = False
        state.context, answered, first_mention = "", None, True
    elif state.topic is None:
        state.topic, state.facts, first_mention = "general", {}, True
    state.context = (state.context + " " + norm)[-400:]

    extract_facts(norm, state)
    answering = bool(answered and answered in state.facts)
    wants_food = bool(WANTS_FOOD.search(norm)) and not answering
    wants_remedy = bool(WANTS_REMEDY.search(norm)) and not answering
    if wants_food and state.topic and not state.advised:
        state.food_flow = True

    if norm.lower() != (user_text or "").lower().strip():
        notes.append(f'Speech-to-text may have misheard. They meant: "{norm}". Do not mention any correction.')
    if state.facts:
        notes.append("Already known (never ask again): " + "; ".join(f"{k}: {v}" for k, v in state.facts.items()))
    if answered and answered in state.facts:
        notes.append(f"They just answered your question about '{answered}'. Say thanks in 2-3 words first.")

    required = (
        FOOD_REQUIRED.get(state.topic, [])
        if (state.food_flow and not state.advised)
        else REQUIRED.get(state.topic, ["since"])
    )
    missing = next((s for s in required if s not in state.facts), None)

    if missing:
        state.pending = missing
        q = SLOT_Q_BY_TOPIC.get((state.topic, missing), SLOT_Q[missing])
        if first_mention:
            notes.append(
                'Start with a caring reaction like "Oho no, sorry to hear that." (vary the words), '
                "then ask the question."
            )
        notes.append(f"Ask exactly ONE short question, about {q}. Do NOT give food, remedies or advice yet.")
    else:
        state.pending = None
        state.advice_now = (not state.advised) or wants_food or wants_remedy
        if not state.advised and state.food_flow:
            state.advised, state.food_flow = True, False
            notes.append(
                "They asked what to eat, so ANSWER DIRECTLY now. In simple words, max 4 short sentences: "
                "2-3 food ideas for this time of day (use the notes), 1 home remedy, and when to see a doctor. "
                f"Safety points: {ADVICE.get(state.topic, ADVICE['general'])}. Do not ask more questions first."
            )
        elif not state.advised:
            state.advised = True
            notes.append(
                "You have what you need, so ANSWER DIRECTLY now. In simple words, max 5 short sentences: "
                "(1) one caring line, (2) what it may be, saying you can't be sure, (3) 2-3 food ideas for this time "
                "of day, (4) 1-2 home remedies, (5) when to see a doctor. Safety points: "
                f"{ADVICE.get(state.topic, ADVICE['general'])}. "
                "End with one gentle question: do they have any other signs?"
            )
        elif wants_food or wants_remedy:
            notes.append(
                "Answer their food or remedy question directly in 3 short sentences, using the notes. "
                "Do not repeat the earlier advice. Do not ask them anything first."
            )
        else:
            notes.append(
                "You already gave the main advice. Answer their new question directly and briefly. "
                "Do not repeat the same advice."
            )

    if WANTS_WHY.search(norm) and not missing:
        notes.append("They want to know why. Explain simply in 2 sentences what it may be, say you can't be sure.")
    return norm, "\n".join(notes), True
