# nutrition.py - Enhanced IST time-aware nutrition context + patient-specific safety restrictions

import re
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Optional

from backend.chat.disease_registry import get_category, DISEASE_CATEGORIES


# ==========================================================
# CONDITION-SPECIFIC FOOD DATABASES (with Telugu/Hindi names)
# ==========================================================

# These are fallback suggestions when retrieved notes don't specify foods.
# The LLM should ALWAYS prefer retrieved notes over these.

_CONDITION_FOODS = {
    "fever": {
        "recommended": [
            "water", "coconut water", "ORS", "clear vegetable soup", "dal water (rasam)",
            "rice kanji/ganji", "khichdi", "dal rice", "idli", "steamed rice",
            "banana", "apple (steamed)", "pomegranate juice (diluted)",
            "buttermilk (chaas/majjiga)", "barley water", "herbal tea (tulsi, ginger)",
        ],
        "avoid": [
            "spicy food", "fried food", "heavy curries", "red meat", "processed food",
            "cold drinks", "ice cream", "citrus fruits (if throat sore)", "alcohol",
            "caffeine", "raw salads", "nuts (hard to digest)",
        ],
        "telugu": {
            "water": "neellu", "coconut water": "kobbari bondam", "ORS": "ORS",
            "rice kanji": "ganji", "khichdi": "kichidi", "dal rice": "pappu annam",
            "idli": "idli", "banana": "arati pandu", "buttermilk": "majjiga",
        },
        "hindi": {
            "water": "paani", "coconut water": "nariyal paani", "ORS": "ORS",
            "rice kanji": "chawal ka pani", "khichdi": "khichdi", "dal rice": "dal chawal",
            "idli": "idli", "banana": "kela", "buttermilk": "chaas",
        },
    },
    "diabetes": {
        "recommended": [
            "whole grains (brown rice, millets, oats, quinoa)", "dal/lentils", "chana/rajma",
            "leafy greens (spinach, methi, amaranth)", "bitter gourd (karela)",
            "bottle gourd (lauki)", "ridge gourd (turai)", "cucumber", "tomato",
            "guava", "apple", "papaya", "berries", "jamun",
            "buttermilk (unsweetened)", "curd/yogurt", "paneer (low fat)",
            "nuts (almonds, walnuts - few)", "seeds (flax, chia, methi)",
            "green tea", "herbal tea (no sugar)",
        ],
        "avoid": [
            "white rice", "maida/refined flour", "sugar", "jaggery", "honey",
            "sweet fruits (mango, grapes, chikoo, banana - limit)", "fruit juices",
            "soft drinks", "sweets", "fried snacks", "pakora", "samosa",
            "coconut water (high potassium)", "coconut flesh", "dates",
        ],
        "telugu": {
            "millets": "chirudhanyalu", "bitter gourd": "kakara", "bottle gourd": "sorakaya",
            "ridge gourd": "beerakaya", "guava": "jaama", "jamun": "neredu",
            "buttermilk": "majjiga", "curd": "perugu", "flax seeds": "avise ginjalu",
        },
        "hindi": {
            "millets": "bajra/jowar/ragi", "bitter gourd": "karela", "bottle gourd": "lauki",
            "ridge gourd": "turai", "guava": "amrood", "jamun": "jamun",
            "buttermilk": "chaas", "curd": "dahi", "flax seeds": "alsi ke beej",
        },
    },
    "headache": {
        "recommended": [
            "water", "herbal tea (peppermint, chamomile, ginger)", "magnesium-rich foods",
            "almonds (5-6)", "pumpkin seeds", "spinach", "banana", "avocado",
            "whole grains", "fatty fish", "olive oil", "turmeric milk (haldi doodh)",
        ],
        "avoid": [
            "aged cheese", "processed meats", "alcohol (especially red wine)",
            "chocolate", "artificial sweeteners", "MSG", "excess caffeine",
            "skipping meals", "dehydration", "citrus (if migraine trigger)",
        ],
        "telugu": {
            "water": "neellu", "almonds": "badam", "spinach": "palakura",
            "banana": "arati pandu", "turmeric milk": "pasupu paalu",
        },
        "hindi": {
            "water": "paani", "almonds": "badam", "spinach": "palak",
            "banana": "kela", "turmeric milk": "haldi doodh",
        },
    },
    "gastric": {
        "recommended": [
            "rice kanji/ganji", "moong dal khichdi", "idli", "steamed rice",
            "boiled vegetables (carrot, bottle gourd, pumpkin)", "banana",
            "apple (stewed)", "papaya", "curd/yogurt", "buttermilk (chaas)",
            "ginger tea", "fennel water (saunf)", "cumin water (jeera)",
            "coconut water (small amounts)", "toast", "plain roti",
        ],
        "avoid": [
            "spicy food", "fried food", "chillies", "garlic", "onion (raw)",
            "tomato (excess)", "citrus fruits", "coffee", "tea (strong)",
            "alcohol", "carbonated drinks", "chocolate", "mint",
            "heavy meals", "late night eating", "raw salads",
        ],
        "telugu": {
            "rice kanji": "ganji", "khichdi": "kichidi", "idli": "idli",
            "bottle gourd": "sorakaya", "buttermilk": "majjiga", "ginger tea": "allam thea",
            "fennel water": "sopu neellu", "cumin water": "jeelakarra neellu",
        },
        "hindi": {
            "rice kanji": "chawal ka pani", "khichdi": "khichdi", "idli": "idli",
            "bottle gourd": "lauki", "buttermilk": "chaas", "ginger tea": "adrak chai",
            "fennel water": "saunf pani", "cumin water": "jeera pani",
        },
    },
    "cough_cold": {
        "recommended": [
            "warm water", "turmeric milk (haldi doodh)", "ginger honey tea",
            "tulsi tea", "black pepper honey", "chicken soup / vegetable soup",
            "khichdi", "dal rice", "idli", "upma", "porridge",
            "amla (vitamin C)", "guava", "orange (if tolerated)", "lemon water",
            "garlic (cooked)", "onion (cooked)", "carom seeds (ajwain) water",
        ],
        "avoid": [
            "cold water", "ice cream", "cold drinks", "fried food", "spicy food",
            "excess dairy (if phlegm increases)", "banana (if triggers cough)",
            "citrus (if throat irritated)", "processed food", "sugar",
        ],
        "telugu": {
            "warm water": "kayam neellu", "turmeric milk": "pasupu paalu",
            "ginger honey": "allam tene", "tulsi tea": "tulasi thea",
            "soup": "soup", "khichdi": "kichidi", "amla": "usiri",
        },
        "hindi": {
            "warm water": "garam paani", "turmeric milk": "haldi doodh",
            "ginger honey": "adrak shahad", "tulsi tea": "tulsi chai",
            "soup": "soup", "khichdi": "khichdi", "amla": "amla",
        },
    },
    "skin": {
        "recommended": [
            "water", "coconut water", "buttermilk", "fresh vegetables",
            "omega-3 (fish, flaxseed, walnuts)", "vitamin C (amla, guava, citrus)",
            "vitamin E (almonds, sunflower seeds)", "zinc (pumpkin seeds, dal)",
            "probiotic (curd, buttermilk)", "turmeric", "neem (if tolerated)",
        ],
        "avoid": [
            "spicy food", "fried food", "excess sugar", "processed food",
            "alcohol", "known allergens", "excess dairy (if trigger)",
            "nightshades (if eczema trigger)", "gluten (if sensitive)",
        ],
        "telugu": {
            "water": "neellu", "coconut water": "kobbari bondam",
            "buttermilk": "majjiga", "flaxseed": "avise ginjalu",
            "turmeric": "pasupu", "neem": "vepaku",
        },
        "hindi": {
            "water": "paani", "coconut water": "nariyal paani",
            "buttermilk": "chaas", "flaxseed": "alsi",
            "turmeric": "haldi", "neem": "neem",
        },
    },
    "eye_problems": {
        "recommended": [
            "vitamin A (carrots, sweet potato, pumpkin, spinach, kale)",
            "lutein/zeaxanthin (spinach, kale, corn, eggs)",
            "vitamin C (amla, guava, orange, lemon)",
            "vitamin E (almonds, sunflower seeds, peanuts)",
            "omega-3 (fish, flaxseed, walnuts)", "zinc (pumpkin seeds, dal, eggs)",
            "water", "herbal tea", "blueberries", "grapes",
        ],
        "avoid": [
            "excess sugar", "trans fats", "processed food", "high sodium",
            "alcohol", "smoking", "excess caffeine",
        ],
        "telugu": {
            "carrots": "gajjara", "spinach": "palakura", "amla": "usiri",
            "almonds": "badam", "flaxseed": "avise ginjalu",
        },
        "hindi": {
            "carrots": "gajar", "spinach": "palak", "amla": "amla",
            "almonds": "badam", "flaxseed": "alsi",
        },
    },
}


# ==========================================================
# MEAL TIMING WINDOWS (IST)
# ==========================================================

_MEAL_WINDOWS = [
    (4, 6, "Early Morning Hydration", "Warm water, herbal tea, soaked nuts"),
    (6, 9, "Breakfast", "Idli, dosa, upma, poha, paratha, eggs, milk, fruit"),
    (9, 11, "Mid-Morning", "Buttermilk, coconut water, fruit, nuts"),
    (11, 13, "Pre-Lunch", "Light snack if hungry, hydration"),
    (13, 15, "Lunch", "Rice/roti, dal, sabzi, curd, salad, pickle"),
    (15, 17, "Evening Snacks", "Tea/coffee (limit), murukku, fruit, chana"),
    (17, 19, "Pre-Dinner", "Soup, buttermilk, light fruit"),
    (19, 21, "Dinner", "Lighter than lunch: roti, dal, sabzi, curd, khichdi"),
    (21, 22, "Late Evening", "Warm milk (haldi), herbal tea, few nuts"),
    (22, 4, "Night", "Water only if thirsty, avoid heavy food"),
]


# ==========================================================
# FASTING / RELIGIOUS CONSIDERATIONS
# ==========================================================

_FASTING_KEYWORDS = {
    "fasting", "fast", "vratham", "vrath", "upvas", "roza", "ramadan", "navratri",
    "ekadashi", "karva chauth", "somvar", "shravan", "lent", "intermittent",
    "time restricted", "16:8", "14:10", "omad",
}


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def _joined(items) -> str:
    return " ".join(str(i).lower() for i in (items or []))


def _get_condition_key(state) -> Optional[str]:
    """Get the primary active condition from state."""
    if state.active_topic and state.active_topic in DISEASE_CATEGORIES:
        return state.active_topic
    # Fallback: check complaints
    for c in state.complaints.values():
        if c.kind == "topic" and not c.resolved and c.key in DISEASE_CATEGORIES:
            return c.key
    return None


def _get_disease_nutrition_context(state) -> str:
    """Get nutrition context from disease registry + state restrictions."""
    lines = []
    
    # Get disease-specific context from registry
    condition_key = _get_condition_key(state)
    if condition_key:
        cat = get_category(condition_key)
        if cat and cat.nutrition_context:
            lines.append(cat.nutrition_context)
    
    # Add patient-specific restrictions
    restrictions = get_patient_restrictions(state)
    if restrictions["fluid_restricted"]:
        lines.append(
            "CRITICAL: Patient has kidney/heart/liver condition. "
            "Do NOT suggest extra fluids, ORS, coconut water, juices, potassium-rich foods, or painkillers. "
            "Say these depend on their condition and ask them to check with their doctor first."
        )
    if restrictions["sugar_caution"]:
        lines.append(
            "CRITICAL: Patient has diabetes. Do NOT suggest sugary drinks, sweetened ORS, juices, or sweets. "
            "Never advise changing insulin or diabetes medication."
        )
    if restrictions["pregnancy"]:
        lines.append("CRITICAL: Patient is pregnant. No medicine/remedy advice; recommend contacting their doctor.")
    if restrictions["painkiller_caution"] and not restrictions["fluid_restricted"]:
        lines.append("Do not suggest any painkiller or medicine; advise asking their doctor or pharmacist.")
    if restrictions["allergies"]:
        lines.append(f"ALLERGIES (exclude these): {', '.join(restrictions['allergies'])}.")
    if restrictions["gout_caution"]:
        lines.append("Patient has gout/high uric acid: avoid organ meats, red meat, shellfish, alcohol, beer, high-fructose foods.")
    if restrictions["ulcer_caution"]:
        lines.append("Patient has ulcer: avoid spicy, fried, acidic foods, caffeine, alcohol, NSAIDs; favor bland, small meals.")
    if restrictions["celiac_caution"]:
        lines.append("Patient has celiac/gluten intolerance: strictly avoid wheat, barley, rye, maida, suji, sevai; use rice, millets, besan.")
    if restrictions["lactose_caution"]:
        lines.append("Patient is lactose intolerant: avoid milk, soft cheese, ice cream; use lactose-free milk, curd (often tolerated), plant milks.")
    if restrictions["blood_thinner_caution"]:
        lines.append("Patient on blood thinners: avoid sudden large changes in vitamin K foods (leafy greens), avoid NSAIDs, cranberry juice excess.")
    
    return "\n".join(lines)


# ==========================================================
# MAIN EXPORTED FUNCTIONS
# ==========================================================

def get_patient_restrictions(state) -> dict:
    """Return flags describing what must NOT be suggested automatically for this patient."""
    conditions = _joined(getattr(state, "conditions", []))
    medicines = _joined(getattr(state, "medicines", []))
    allergies = list(getattr(state, "allergies", []) or [])

    fluid_risk_conditions = ("kidney", "renal", "heart", "cardiac", "liver")
    fluid_restricted = any(w in conditions for w in fluid_risk_conditions)
    
    diabetic = "diabet" in conditions
    pregnant = "pregnan" in conditions
    on_blood_thinner_or_bp = any(
        w in medicines 
        for w in ("warfarin", "aspirin", "amlodipine", "telmisartan", "losartan", 
                  "atenolol", "metoprolol", "rivaroxaban", "apixaban", "dabigatran")
    )
    
    # Additional restrictions
    gout = "gout" in conditions or "uric acid" in conditions
    ulcer = "ulcer" in conditions or "gastric ulcer" in conditions
    celiac = "celiac" in conditions or "gluten" in allergies
    lactose_intolerant = "lactose" in allergies or "dairy" in allergies

    return {
        "fluid_restricted": fluid_restricted,
        "painkiller_caution": fluid_restricted or pregnant or on_blood_thinner_or_bp or diabetic,
        "sugar_caution": diabetic,
        "pregnancy": pregnant,
        "allergies": allergies,
        "gout_caution": gout,
        "ulcer_caution": ulcer,
        "celiac_caution": celiac,
        "lactose_caution": lactose_intolerant,
        "blood_thinner_caution": on_blood_thinner_or_bp,
    }


def patient_safety_notes(state) -> list[str]:
    """Short, plain constraints for the prompt. Empty list when nothing special applies."""
    r = get_patient_restrictions(state)
    notes: list[str] = []
    if r["fluid_restricted"]:
        notes.append(
            "Patient has a kidney/heart/liver condition: do NOT recommend extra water, ORS, coconut water, "
            "juices, potassium-rich foods or painkillers. Say these depend on their condition and ask them to "
            "check with their doctor first."
        )
    if r["sugar_caution"]:
        notes.append(
            "Patient has diabetes: do not suggest sugary drinks, juices or sweetened ORS as automatic advice, "
            "never suggest changing insulin or diabetes medicine, and mention checking blood sugar with their doctor if unwell."
        )
    if r["pregnancy"]:
        notes.append("Patient is pregnant: no medicine or remedy advice; recommend contacting their doctor.")
    if r["painkiller_caution"] and not r["fluid_restricted"]:
        notes.append("Do not suggest any painkiller or medicine; advise asking their doctor or pharmacist.")
    if r["allergies"]:
        notes.append("Patient allergies (exclude these): " + ", ".join(r["allergies"]) + ".")
    if r["gout_caution"]:
        notes.append("Patient has gout/high uric acid: avoid organ meats, red meat, shellfish, alcohol, beer, high-fructose foods.")
    if r["ulcer_caution"]:
        notes.append("Patient has ulcer: avoid spicy, fried, acidic foods, caffeine, alcohol, NSAIDs; favor bland, small meals.")
    if r["celiac_caution"]:
        notes.append("Patient has celiac/gluten intolerance: strictly avoid wheat, barley, rye, maida, suji, sevai; use rice, millets, besan.")
    if r["lactose_caution"]:
        notes.append("Patient is lactose intolerant: avoid milk, soft cheese, ice cream; use lactose-free milk, curd (often tolerated), plant milks.")
    if r["blood_thinner_caution"]:
        notes.append("Patient on blood thinners: avoid sudden large changes in vitamin K foods (leafy greens), avoid NSAIDs, cranberry juice excess.")
    
    return notes


def wants_full_day_meal_plan(question: str) -> bool:
    """True when user asks for a full-day / daily meal plan."""
    q = question.lower()
    single_meal = any(re.search(rf"\b{m}\b", q) for m in ("breakfast", "lunch", "dinner", "snack", "snacks"))
    full_terms = ("full day", "whole day", "daily meal", "meal plan", "all meals", "schedule", "routine", "day plan")
    return any(t in q for t in full_terms) and not single_meal


def wants_full_or_specific_meals(question: str) -> bool:
    """True when user explicitly asks for breakfast, lunch, snacks, dinner, cooking, fruits, or a full-day plan."""
    q = question.lower()
    explicit_terms = (
        "breakfast", "lunch", "dinner", "snack", "snacks",
        "full day", "whole day", "daily meal", "meal plan", "all meals", "schedule", "routine",
        "cook", "prepare", "fruit", "fruits", "what to eat", "give her", "give him",
    )
    return any(re.search(rf"\b{re.escape(t)}\b", q) for t in explicit_terms)


def is_fasting_query(question: str) -> bool:
    """Check if user is asking about fasting or religious dietary restrictions."""
    q = question.lower()
    return any(re.search(rf"\b{re.escape(k)}\b", q) for k in _FASTING_KEYWORDS)


def get_ist_meal_context(question: str = "") -> str:
    """Concise IST meal-timing guidance scoped to the current time unless the user asks for more."""
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    hour = now_ist.hour
    time_str = now_ist.strftime("%I:%M %p IST")

    # Find current meal window
    current_slot = "Late Night"
    for start, end, name, _ in _MEAL_WINDOWS:
        if start <= end:
            if start <= hour < end:
                current_slot = name
                break
        else:  # overnight window (22-4)
            if hour >= start or hour < end:
                current_slot = name
                break

    if wants_full_day_meal_plan(question):
        return (
            f"Current IST Time: {time_str}. MODE: FULL-DAY MEAL PLAN. "
            "Provide a practical, everyday Indian full-day plan clearly organized into: "
            "Morning, Breakfast, Mid-morning, Lunch, Evening snack, and Dinner, "
            "plus 1-2 foods to avoid, tailored strictly to the condition and REFERENCE MEDICAL NOTES."
        )
    if wants_full_or_specific_meals(question):
        return (
            f"Current IST Time: {time_str}. MODE: SPECIFIC FOOD OR MEAL REQUEST. "
            "Answer the exact meal, cooking, or fruit question directly using familiar Indian foods "
            "grounded in the REFERENCE MEDICAL NOTES, briefly explain why they help, and mention 1-2 items to limit or avoid."
        )
    if is_fasting_query(question):
        return (
            f"Current IST Time: {time_str} -> Active Meal Window: {current_slot}. "
            "MODE: FASTING QUERY. Provide fasting-appropriate guidance based on REFERENCE MEDICAL NOTES only."
        )
    
    return (
        f"Current IST Time: {time_str} -> Active Meal Window: {current_slot}. "
        "MODE: CURRENT TIME ONLY. Give practical, gentle food and drink suggestions for right now "
        "using familiar Indian foods grounded in the REFERENCE MEDICAL NOTES, briefly why they help, and what to avoid."
    )


def get_condition_nutrition_guardrails(topic: str | None, state=None, question: str = "") -> str:
    """Condition-aware nutrition guardrails grounded in retrieved notes and patient safety state."""
    lines = [
        "NUTRITION RULES: Prioritize foods and drinks supported by the REFERENCE MEDICAL NOTES. "
        "Tailor choices specifically to the active medical condition — never give the same generic diet for fever, diabetes, acidity, or headache. "
        "Use familiar, affordable everyday Indian home foods (e.g., idli, pesarattu, oats, moong dal khichdi, roti, dal, sabzi, buttermilk, curd, local fruits). "
        "Never claim any food cures a disease or replaces prescribed medicines.",
    ]

    eff_topic = topic or (_get_condition_key(state) if state is not None else None)
    if eff_topic:
        cat = get_category(eff_topic)
        if cat and cat.nutrition_context:
            lines.append(f"Condition nutrition focus ({cat.display_name}): {cat.nutrition_context}")

    if state is not None:
        if getattr(state, "subject_relation", "self") != "self" and getattr(state, "subject_label", ""):
            lines.append(f"Prepare guidance for {state.subject_label} (the user is asking for {state.subject_label}).")
        for note in patient_safety_notes(state):
            lines.append("SAFETY: " + note)
        if state.emotional_cue:
            lines.append(f"The user seems {state.emotional_cue}; keep the tone extra warm, calm, and practical.")

    return "\n".join(lines)


# ==========================================================
# INTERNAL HELPERS FOR LLM PROMPTS (not directly called by pipeline)
# ==========================================================

def _get_fallback_foods(condition: str, lang: str = "english") -> dict:
    """Get fallback foods for a condition when retrieved notes are empty."""
    foods = _CONDITION_FOODS.get(condition, {})
    if not foods:
        return {"recommended": [], "avoid": [], "telugu": {}, "hindi": {}}
    
    result = {
        "recommended": foods.get("recommended", []),
        "avoid": foods.get("avoid", []),
    }
    
    if lang == "telugu" and "telugu" in foods:
        result["local_names"] = foods["telugu"]
    elif lang == "hindi" and "hindi" in foods:
        result["local_names"] = foods["hindi"]
    
    return result


def get_meal_window_for_hour(hour: int) -> tuple[str, str]:
    """Get meal window name and typical foods for a given hour."""
    for start, end, name, foods in _MEAL_WINDOWS:
        if start <= end:
            if start <= hour < end:
                return name, foods
        else:
            if hour >= start or hour < end:
                return name, foods
    return "Night", "Water only"


def format_nutrition_response(
    recommended: list[str], 
    avoid: list[str], 
    restrictions: dict,
    lang: str = "english"
) -> str:
    """Format nutrition response in natural language."""
    lines = []
    
    if recommended:
        rec_text = ", ".join(recommended[:5])  # Limit to 5 items
        if lang == "telugu":
            lines.append(f"తీసుకోవచ్చు: {rec_text}.")
        elif lang == "hindi":
            lines.append(f"खा सकते हैं: {rec_text}.")
        else:
            lines.append(f"You can have: {rec_text}.")
    
    if avoid:
        avoid_text = ", ".join(avoid[:3])
        if lang == "telugu":
            lines.append(f"తాకవద్దు: {avoid_text}.")
        elif lang == "hindi":
            lines.append(f"नहीं खाना चाहिए: {avoid_text}.")
        else:
            lines.append(f"Avoid: {avoid_text}.")
    
    # Add restriction note
    if restrictions.get("fluid_restricted"):
        if lang == "telugu":
            lines.append("నీరు/జూస్/ORS తీసుకోవద్దు - డాక్టర్ సలహా తీసుకోండి.")
        elif lang == "hindi":
            lines.append("पानी/जूस/ORS न लें - डॉक्टर से पूछें.")
        else:
            lines.append("Check with your doctor before extra fluids, ORS, or juices.")
    
    return " ".join(lines)

def build_condition_food_context(topic: str | None, state=None) -> str:
    """Provide structured Indian household food guidance for the active condition when retrieved chunks are sparse."""
    eff_topic = topic or (_get_condition_key(state) if state is not None else None)
    if not eff_topic or eff_topic not in _CONDITION_FOODS:
        return ""
    data = _CONDITION_FOODS[eff_topic]
    rec = ", ".join(data.get("recommended", [])[:12])
    avoid = ", ".join(data.get("avoid", [])[:8])
    return (
        f"Report: CarePulse Indian Household Nutrition Guide ({eff_topic})\n"
        f"Content:\n"
        f"Recommended everyday Indian foods & fluids for {eff_topic}: {rec}.\n"
        f"Foods & drinks to limit or avoid for {eff_topic}: {avoid}.\n"
        f"Note: Use simple home-cooked Indian meals, explain briefly why they help, and never claim food cures illness."
    )
