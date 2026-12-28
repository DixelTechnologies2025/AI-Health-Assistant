# disease_registry.py - Modular disease category registry for active & future clinical domains.
#
# Design:
#  * One Complaint record per problem (fever, headache, ...) with its own duration/severity/location.
#    Multiple complaints live side by side; adding one never wipes another.
#  * Existing conditions, medicines and allergies are stored separately from complaints, so
#    "I have diabetes too" or "I have a kidney problem" never hijacks the topic.
#  * Slots are filled by TYPED parsers: an answer only fills the slot it is valid for
#    (102F can only be a temperature; 7/10 can only be severity). If an answer cannot be
#    parsed, the question is repeated once politely, then skipped - never guessed.
#  * Which questions are asked comes from the registry (DiseaseCategory.intake_slots).
#    A new disease document needs no code here.

from __future__ import annotations
from backend.chat.greeting_engine import match_conversational_greeting

import re
from dataclasses import dataclass, field
from typing import ClassVar


@dataclass(frozen=True)
class DiseaseCategory:
    key: str
    display_name: str
    doc_type: str
    active: bool
    keywords: tuple[str, ...]
    # --- optional intake tuning (defaults work for any new disease) ---
    label: str = ""                                   # how the patient-facing question names it
    intake_slots: tuple[str, ...] = ("duration", "severity")
    followup_slots: tuple[str, ...] = ()              # additional slots after initial intake
    detail_hint: str = "what you notice most"
    question_overrides: tuple[tuple[str, str], ...] = ()
    aliases: tuple[str, ...] = ()                     # additional matching terms
    safety_rules: tuple[str, ...] = ()                # category-specific safety guidance
    nutrition_context: str = ""                       # food/drink guidance context

    @property
    def symptom_label(self) -> str:
        return self.label or self.display_name.lower()

    @property
    def all_keywords(self) -> tuple[str, ...]:
        """All keywords including aliases for matching."""
        return self.keywords + self.aliases

    @property
    def question_overrides_dict(self) -> dict[str, str]:
        """Convert question_overrides to dict for easy lookup."""
        return dict(self.question_overrides)


DISEASE_CATEGORIES: dict[str, DiseaseCategory] = {
    "fever": DiseaseCategory(
        key="fever",
        display_name="Fever",
        doc_type="fever",
        active=True,
        label="fever",
        intake_slots=("duration", "temperature", "severity"),
        followup_slots=("warning", "conditions"),
        detail_hint="any chills, sweating, or other symptoms",
        question_overrides=(
            ("temperature", "Have you been able to check {poss} temperature?"),
            ("duration", "When did the fever start?"),
            ("severity", "How high has the fever seemed?"),
            ("warning", "Have you noticed any trouble breathing, confusion, or signs of dehydration?"),
        ),
        keywords=(
            "fever", "fevr", "fiver", "feverish", "temperature", "temprature", "tempature",
            "high temp", "chills", "shivering", "jwaram", "bukhar", "bukar",
            "pyrexia", "febrile", "running temperature", "temp",
        ),
        aliases=(
            "fevr", "fiver", "feverish", "temperature", "temprature", "tempature",
            "high temp", "chills", "shivering", "jwaram", "bukhar", "bukar",
            "pyrexia", "febrile", "running temperature", "temp",
        ),
        safety_rules=(
            "Never assume fever is viral - state clearly that fever can have many different causes and cannot be diagnosed from temperature alone.",
            "If temperature >= 104°F (40°C) or fever with stiff neck/confusion/difficulty breathing, escalate to emergency immediately.",
            "With kidney/heart/liver conditions, advise prompt medical assessment for fever.",
            "Do not recommend NSAIDs without doctor guidance if kidney disease present.",
        ),
        nutrition_context=(
            "Focus on hydration: water, coconut water, ORS, clear soups, diluted juices. "
            "Light foods: khichdi, dal rice, idli, toast, banana. Avoid heavy, spicy, fried foods. "
            "If kidney disease: do NOT recommend extra fluids, ORS, juices, potassium-rich foods without doctor guidance."
        ),
    ),
    "diabetes": DiseaseCategory(
        key="diabetes",
        display_name="Diabetes",
        doc_type="diabetes",
        active=False,
        label="diabetes",
        intake_slots=("diagnosis", "glucose", "duration"),
        followup_slots=("warning", "conditions", "meal_relation"),
        detail_hint="any symptoms like thirst, frequent urination, fatigue, blurred vision",
        question_overrides=(
            ("diagnosis", "Has a doctor confirmed diabetes for {obj}, and if so, which type?"),
            ("glucose", "What was {poss} latest blood sugar reading?"),
            ("duration", "How long {subj_has} been managing these blood sugar levels?"),
            ("meal_relation", "Do {poss} blood sugar levels tend to spike after certain meals?"),
        ),
        keywords=(
            "diabetes", "diabets", "diabetic", "blood sugar", "sugar", "glucose", "insulin", 
            "hba1c", "fasting sugar", "postprandial", "madhumeham", "madhumeha",
            "type 1", "type 2", "t1d", "t2d", "diabetes mellitus", "high sugar",
            "sugar problem", "sugar level", "glucose level",
        ),
        aliases=(
            "diabets", "diabetic", "blood sugar", "sugar", "glucose", "insulin", 
            "hba1c", "fasting sugar", "postprandial", "madhumeham", "madhumeha",
            "type 1", "type 2", "t1d", "t2d", "diabetes mellitus", "high sugar",
            "sugar problem", "sugar level", "glucose level",
        ),
        safety_rules=(
            "Never advise stopping or changing diabetes medication (insulin, metformin, etc.).",
            "If blood sugar very high (>300 mg/dL / 16.7 mmol/L) or very low (<70 mg/dL / 3.9 mmol/L), escalate urgently.",
            "With kidney disease: do not recommend high potassium foods, extra fluids without doctor guidance.",
            "Hypoglycemia symptoms (sweating, shaking, confusion) need immediate sugar and medical review.",
        ),
        nutrition_context=(
            "Focus on: complex carbs (whole grains, millets), fiber (vegetables, dal), lean protein, healthy fats. "
            "Limit: refined carbs, sugary drinks, sweets, white rice, maida. "
            "Meal timing: regular meals, don't skip. Portion control. "
            "If kidney disease: restrict potassium (banana, orange, coconut water, tomato), phosphate, sodium, protein per doctor advice."
        ),
    ),
    "headache": DiseaseCategory(
        key="headache",
        display_name="Headache",
        doc_type="headache",
        active=True,
        label="headache",
        intake_slots=("duration", "location", "severity"),
        followup_slots=("detail", "warning", "conditions"),
        detail_hint="is it throbbing, pressing, one-sided, or all over; any nausea, light/sound sensitivity",
        question_overrides=(
            ("duration", "When did the headache start?"),
            ("location", "Where are you feeling the headache?"),
            ("severity", "How would you describe the pain?"),
            ("detail", "Is there any nausea, vomiting, or sensitivity to light or sound?"),
        ),
        keywords=(
            "headache", "hedache", "headche", "headach", "migraine", "head pain", "forehead pain", 
            "temple pain", "talanoppi", "thalano", "sar dard", "sir dard",
            "cluster headache", "tension headache", "sinus headache", "head ache",
            "pounding head", "throbbing head", "pressure in head",
        ),
        aliases=(
            "hedache", "headche", "headach", "migraine", "head pain", "forehead pain", 
            "temple pain", "talanoppi", "thalano", "sar dard", "sir dard",
            "cluster headache", "tension headache", "sinus headache", "head ache",
            "pounding head", "throbbing head", "pressure in head",
        ),
        safety_rules=(
            "Thunderclap headache (sudden worst headache of life) = emergency.",
            "Headache with fever + stiff neck = possible meningitis, escalate immediately.",
            "Headache with confusion, vision changes, weakness, slurred speech = stroke signs, emergency.",
            "New severe headache in older adult or with cancer history = urgent evaluation.",
            "Avoid recommending NSAIDs if kidney disease, ulcer, or on blood thinners.",
        ),
        nutrition_context=(
            "Hydration: water, coconut water, herbal tea. Avoid caffeine withdrawal if regular consumer. "
            "Magnesium-rich foods (nuts, seeds, leafy greens) may help. Regular meals to avoid hunger headaches. "
            "If migraine: identify triggers (aged cheese, processed meats, alcohol, MSG, skipped meals)."
        ),
    ),
    "skin": DiseaseCategory(
        key="skin",
        display_name="Skin Allergies",
        doc_type="skin",
        active=True,
        label="skin problem",
        intake_slots=("location", "duration", "severity", "detail"),
        followup_slots=("warning", "conditions", "meal_relation"),
        detail_hint="is it red, itchy, scaly, blistering, oozing, or dry; any spreading or color change",
        question_overrides=(
            ("location", "Where on the body is the rash or itching?"),
            ("duration", "When did {subj} first notice this skin problem?"),
            ("severity", "How much is it bothering {obj} — mild itching, moderate, or severe discomfort?"),
            ("detail", "What does the skin look like — red patches, dry scales, small bumps, or blisters?"),
        ),
        keywords=(
            "skin", "rash", "rashes", "allergy", "allergies", "allegries", "itching", "itchng", 
            "itchy", "eczema", "ringworm", "hives", "urticaria", "dermatitis", "blister",
            "dry skin", "flaky", "charma", "khujli", "skin rash", "skin allergy",
            "red spots", "red patches", "bumps", "welts", "swelling", "contact dermatitis",
            "atopic dermatitis", "fungal infection", "tinea", "psoriasis", "acne",
        ),
        aliases=(
            "rash", "rashes", "allergy", "allergies", "allegries", "itching", "itchng", 
            "itchy", "eczema", "ringworm", "hives", "urticaria", "dermatitis", "blister",
            "dry skin", "flaky", "charma", "khujli", "skin rash", "skin allergy",
            "red spots", "red patches", "bumps", "welts", "swelling", "contact dermatitis",
            "atopic dermatitis", "fungal infection", "tinea", "psoriasis", "acne",
        ),
        safety_rules=(
            "Signs of infection (increasing redness, warmth, pus, fever) = need medical evaluation.",
            "Rapidly spreading rash, facial swelling, difficulty breathing = allergic emergency.",
            "Widespread blistering, mucosal involvement (mouth, eyes) = Stevens-Johnson/TEN, emergency.",
            "Do not recommend steroid creams without doctor guidance.",
        ),
        nutrition_context=(
            "Identify and avoid food triggers if known. Hydration for skin health. "
            "Anti-inflammatory: omega-3 (fish, flaxseed), antioxidants (colorful vegetables, fruits). "
            "If eczema: common triggers - dairy, eggs, nuts, wheat, soy (but only if personally identified). "
            "Avoid hot showers, harsh soaps. Moisturize regularly."
        ),
    ),
    "gastric": DiseaseCategory(
        key="gastric",
        display_name="Gastric Problems",
        doc_type="gastric",
        active=True,
        label="stomach discomfort",
        intake_slots=("duration", "meal_relation", "severity", "detail"),
        followup_slots=("warning", "conditions", "temperature"),
        detail_hint="burning, bloating, pain location, nausea, belching, appetite changes",
        question_overrides=(
            ("duration", "When did this stomach discomfort start?"),
            ("meal_relation", "Does it feel worse on an empty stomach, or after eating spicy or heavy meals?"),
            ("severity", "How uncomfortable is it?"),
            ("warning", "Have you noticed any severe chest pain, trouble swallowing, vomiting blood, or black stools?"),
            ("detail", "{subj_is_cap} feeling burning, bloating, sour burps, or nausea?"),
        ),
        keywords=(
            "gastric", "acidity", "gas", "heartburn", "acid reflux", "indigestion",
            "stomach burning", "bloating", "stomach pain", "dyspepsia", "gerd",
            "acid peptic", "gastritis", "reflux", "burping", "belching", "sour taste",
            "stomach upset", "digestion problem", "gastro", "acidity problem",
        ),
        aliases=(
            "gastric", "acidity", "gas", "heartburn", "acid reflux", "indigestion",
            "stomach burning", "bloating", "stomach pain", "dyspepsia", "gerd",
            "acid peptic", "gastritis", "reflux", "burping", "belching", "sour taste",
            "stomach upset", "digestion problem", "gastro", "acidity problem",
        ),
        safety_rules=(
            "Severe abdominal pain, vomiting blood, black/tarry stools = emergency.",
            "Unintentional weight loss, difficulty swallowing, persistent vomiting = urgent evaluation.",
            "Chest pain with gastric symptoms = rule out cardiac first.",
            "Avoid NSAIDs, aspirin if ulcer/GERD history. PPIs need doctor guidance for long-term use.",
        ),
        nutrition_context=(
            "Small frequent meals. Avoid: spicy, fried, oily, acidic (citrus, tomato), caffeine, alcohol, chocolate, mint. "
            "Favor: bland foods (rice, khichdi, toast, banana, curd, boiled vegetables), ginger, fennel. "
            "Don't lie down for 2-3 hours after eating. Elevate head while sleeping. "
            "If kidney disease: avoid high sodium foods, consult doctor for antacid choices."
        ),
    ),
    "eye_problems": DiseaseCategory(
        key="eye_problems",
        display_name="Eye Problems",
        doc_type="eye_problems",
        active=True,
        label="eye problem",
        intake_slots=("duration", "detail", "severity"),
        followup_slots=("warning", "conditions", "location"),
        detail_hint="are the eyes red, itchy, watery, painful, blurry, or sensitive to light; any discharge",
        question_overrides=(
            ("duration", "When did this eye discomfort start?"),
            ("detail", "Are the eyes red, itchy, watery, painful, or blurry?"),
            ("severity", "How much is it bothering {obj} — mild irritation, moderate discomfort, or severe pain?"),
        ),
        keywords=(
            "eye", "eyes", "eye pain", "red eye", "itchy eyes", "watery eyes", "blurry vision",
            "blurred vision", "conjunctivitis", "pink eye", "dry eyes", "eye strain",
            "swollen eyelid", "stye", "eye discharge", "burning eyes", "photophobia",
            "light sensitivity", "double vision", "floaters", "eye infection", "eye allergy",
            "chalazion", "blepharitis", "corneal abrasion", "foreign body",
        ),
        aliases=(
            "eye", "eyes", "eye pain", "red eye", "itchy eyes", "watery eyes", "blurry vision",
            "blurred vision", "conjunctivitis", "pink eye", "dry eyes", "eye strain",
            "swollen eyelid", "stye", "eye discharge", "burning eyes", "photophobia",
            "light sensitivity", "double vision", "floaters", "eye infection", "eye allergy",
            "chalazion", "blepharitis", "corneal abrasion", "foreign body",
        ),
        safety_rules=(
            "Sudden vision loss, severe eye pain, chemical exposure, penetrating injury = emergency.",
            "Flash of lights + new floaters + curtain over vision = retinal detachment, emergency.",
            "Contact lens wearer with pain/redness/blurry vision = remove lenses, urgent review.",
            "Never recommend steroid eye drops without ophthalmologist guidance.",
        ),
        nutrition_context=(
            "Eye health: vitamin A (carrots, sweet potato, leafy greens), omega-3 (fish, flaxseed), "
            "lutein/zeaxanthin (spinach, kale, eggs), vitamin C, vitamin E, zinc. "
            "Hydration for dry eyes. 20-20-20 rule for screen strain. "
            "If diabetic: strict sugar control prevents retinopathy."
        ),
    ),
    "cough_cold": DiseaseCategory(
        key="cough_cold",
        display_name="Cough & Cold",
        doc_type="cough_cold",
        active=True,
        label="cough or cold",
        intake_slots=("duration", "detail", "severity"),
        followup_slots=("warning", "conditions", "temperature"),
        detail_hint="is it a dry cough or with phlegm, and do you have a sore throat, runny nose, or fever",
        question_overrides=(
            ("duration", "How long {subj_has} had this cough or cold?"),
            ("detail", "How has the cough been affecting you?"),
            ("warning", "Have you noticed any trouble breathing, chest pain, or blood in the cough?"),
            ("severity", "How uncomfortable is it?"),
            ("warning", "Have you noticed any severe chest pain, trouble swallowing, vomiting blood, or black stools?"),
        ),
        keywords=(
            "cough", "cold", "cough and cold", "runny nose", "blocked nose", "stuffy nose",
            "nasal congestion", "sneezing", "sore throat", "throat pain", "phlegm", "mucus",
            "dry cough", "wet cough", "productive cough", "common cold", "sinus", "sinusitis",
            "post nasal drip", "hoarse voice", "lost voice", "chest congestion", "wheezing",
            "flu", "influenza", "viral", "seasonal cold", "allergic rhinitis",
        ),
        aliases=(
            "cough", "cold", "cough and cold", "runny nose", "blocked nose", "stuffy nose",
            "nasal congestion", "sneezing", "sore throat", "throat pain", "phlegm", "mucus",
            "dry cough", "wet cough", "productive cough", "common cold", "sinus", "sinusitis",
            "post nasal drip", "hoarse voice", "lost voice", "chest congestion", "wheezing",
            "flu", "influenza", "viral", "seasonal cold", "allergic rhinitis",
        ),
        safety_rules=(
            "Difficulty breathing, wheezing, blue lips, chest pain = emergency.",
            "Cough > 3 weeks, coughing blood, weight loss, night sweats = urgent evaluation (TB, cancer).",
            "High fever > 103°F (39.5°C) with cough = possible pneumonia, needs evaluation.",
            "Infant/elderly/immunocompromised with respiratory symptoms = lower threshold for care.",
            "Do not recommend codeine/cough suppressants for productive cough without doctor guidance.",
        ),
        nutrition_context=(
            "Hydration: warm water, herbal tea, clear soups, broth. Honey (if >1 year) for cough. "
            "Ginger, turmeric, tulsi, black pepper for immunity. Vitamin C (amla, citrus, guava). "
            "Avoid: cold drinks, ice cream, fried foods, excess dairy if increases phlegm. "
            "Soft foods if sore throat: khichdi, dal rice, upma, porridge."
        ),
    ),
}


# ------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------

_REQUIRED_FIELDS = (
    "key", "display_name", "doc_type", "active", "keywords", "label",
    "intake_slots", "followup_slots", "detail_hint", "question_overrides",
    "aliases", "safety_rules", "nutrition_context",
)

def _validate_categories() -> None:
    """Validate all categories have required fields and consistency."""
    for key, cat in DISEASE_CATEGORIES.items():
        if cat.key != key:
            raise ValueError(f"Category key mismatch: {cat.key} != {key}")
        if not cat.doc_type:
            raise ValueError(f"Category {key} missing doc_type")
        if not cat.keywords:
            raise ValueError(f"Category {key} missing keywords")
        # Ensure intake slots are valid
        valid_slots = {
            "duration", "severity", "location", "temperature", "glucose",
            "diagnosis", "detail", "meal_relation", "warning", "conditions"
        }
        for slot in cat.intake_slots:
            if slot not in valid_slots:
                raise ValueError(f"Category {key} has invalid intake_slot: {slot}")
        for slot in cat.followup_slots:
            if slot not in valid_slots:
                raise ValueError(f"Category {key} has invalid followup_slot: {slot}")

# Run validation on import
_validate_categories()


# ------------------------------------------------------------------
# Matching helpers (word-boundary based; no bare substring matches)
# ------------------------------------------------------------------

# Phrases where "cold" is NOT the illness (cold water, "I feel cold", ...)
_NOT_ILLNESS = re.compile(
    r"\b(?:feel(?:ing)?|felt|very|so|too|getting)\s+cold\b"
    r"|\bcold\s+(?:water|drinks?|food|weather|shower|bath|tea|coffee|milk|sweat|hands|feet|air|ac|storage)\b"
)

_CORE_WORDS = {
    "eye", "eyes", "headache", "fever", "cough", "cold", "gastric",
    "acidity", "diabetes", "sugar", "rash", "skin", "allergy",
}

_PATTERN_CACHE: dict[str, re.Pattern] = {}


def _kw_pattern(keyword: str) -> re.Pattern:
    pat = _PATTERN_CACHE.get(keyword)
    if pat is None:
        body = re.escape(keyword).replace(r"\ ", r"\s+")
        # Allow optional plural 's' or 'es'
        pat = re.compile(rf"(?<![a-z0-9]){body}(?:es|s)?(?![a-z0-9])")
        _PATTERN_CACHE[keyword] = pat
    return pat


def _clean(text: str) -> str:
    return _NOT_ILLNESS.sub(" ", f" {text.lower().strip()} ")


def _score_and_position(cat: DiseaseCategory, cleaned: str) -> tuple[int, int]:
    score = 0
    first = 10**9
    # Avoid treating eye-localized itching as a separate skin complaint.
    search_text = cleaned

    if cat.key == "skin":
        search_text = re.sub(
            r"\b(?:itchy|itching)\s+(?:red\s+|watery\s+)?eyes?\b",
            " ",
            search_text,
        )
        search_text = re.sub(
            r"\beyes?\s+(?:(?:is|are|feel|feels|very|red|watery|dry|swollen|and|also)\s+)*(?:itchy|itching)\b",
            " ",
            search_text,
        )
        search_text = re.sub(
            r"\b(?:itching|itchiness)\s+(?:in|around|of)\s+(?:(?:my|the|both)\s+)*eyes?\b",
            " ",
            search_text,
        )

    for kw in cat.all_keywords:  # Use all_keywords including aliases
        m = _kw_pattern(kw).search(search_text)
        if m:
            # Weight: longer phrases + core words score higher
            word_count = len(kw.split())
            score += word_count * 2 + (5 if kw in _CORE_WORDS else 1)
            first = min(first, m.start())
    return score, first


def get_active_categories() -> list[DiseaseCategory]:
    return [cat for cat in DISEASE_CATEGORIES.values() if cat.active]


def get_active_doc_types() -> list[str]:
    return [cat.doc_type for cat in get_active_categories()]


def get_category(key: str) -> DiseaseCategory | None:
    return DISEASE_CATEGORIES.get(key)


def detect_categories(text: str) -> list[DiseaseCategory]:
    """All active categories mentioned in the text, in the order the patient mentioned them."""
    cleaned = _clean(text)
    hits: list[tuple[int, DiseaseCategory]] = []
    for cat in get_active_categories():
        score, first = _score_and_position(cat, cleaned)
        if score:
            hits.append((first, cat))
    hits.sort(key=lambda h: h[0])
    return [cat for _, cat in hits]


def detect_category(text: str) -> DiseaseCategory | None:
    """Single best category (kept for backward compatibility)."""
    cleaned = _clean(text)
    best_cat: DiseaseCategory | None = None
    best_score = 0
    for cat in get_active_categories():
        score, _ = _score_and_position(cat, cleaned)
        _q_low = (locals().get("query") or locals().get("text") or locals().get("message") or locals().get("user_message") or "").lower().strip(" ?!.,")
        if re.match(r"^(?:yeah,?\s*|yes,?\s*|ok(?:ay)?,?\s*)?(?:(?:i\s*am|iam|i'm|im|doing|feeling|everything\s+is|all)\s+(?:very\s+|pretty\s+|quite\s+)?(?:well|good|fine|great|okay|ok|better|healthy|alright)|(?:no|nope|nah|nothing|nothing\s+else|nothing\s+much|no\s+problem|no\s+issues|not\s+really|none|no\s+thanks|no\s+thank\s+you)|(?:hi+|hello+|hey+|asha|aasha|ashaa|haa+n?|ha)(?:\s+asha)?)$", _q_low):
            pass
        _asha_greet_bypass = (locals().get("question") or locals().get("query") or locals().get("text") or locals().get("message") or "").strip()
        if re.match(r"^(?:hi+|hello+|hey+|namaste|good\s+(?:morning|afternoon|evening)|asha|aasha|ashaa)(?:[\s,!?.]+(?:asha|aasha|ashaa|there|doctor|doc))?[\s!?.]*$", _asha_greet_bypass, re.I):
            pass
        elif score > best_score:
            best_score = score
            best_cat = cat
    return best_cat


def get_out_of_scope_message() -> str:
    return (
        "I can only help with health, symptom, and nutrition questions. "
        "What health concern can I help you with today?"
    )


def is_inactive_category_query(text: str) -> DiseaseCategory | None:
    cleaned = _clean(text)
    for cat in DISEASE_CATEGORIES.values():
        if cat.active:
            continue
        for kw in cat.all_keywords:  # Check aliases too
            if _kw_pattern(kw).search(cleaned):
                return cat
    return None
