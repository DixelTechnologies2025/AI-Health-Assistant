from __future__ import annotations

from datetime import datetime
import re
from zoneinfo import ZoneInfo

GENERAL_RULES = (
    "Home remedies are only for comfort and never replace medicine or a doctor. "
    "Never advise stopping a medicine. No honey for babies under 1 year. "
    "Check pregnancy, allergies, diabetes, BP, kidney disease, and children/elderly before advising."
)

FOOD_REMEDY_GUIDE = {
    "fever": {
        "keys": ["fever", "temperature", "jwaram"],
        "foods": "rice kanji, soft idli, moong dal soup, coconut water, ORS, buttermilk, fruits like papaya or pomegranate",
        "remedies": "rest, plenty of warm fluids, lukewarm sponging of the forehead; paracetamol only as the label or doctor says",
        "avoid": "oily, spicy and heavy food, cold drinks",
        "doctor": "fever above 103F (39.4C), lasting more than 3 days, a baby, pregnancy, rash, stiff neck, or confusion",
    },
    "cold_cough": {
        "keys": ["cold", "cough", "runny nose", "congestion", "jalubu", "daggu"],
        "foods": "warm dal soup, rasam, ginger-tulsi tea, turmeric milk, warm water",
        "remedies": "steam inhalation, warm salt-water gargle, honey in warm water for adults and children over 1 year",
        "avoid": "cold drinks, ice cream, curd at night if it makes the cough worse",
        "doctor": "trouble breathing, wheezing, cough over 2 weeks, high fever, or blood in phlegm",
    },
    "sore_throat": {
        "keys": ["sore throat", "throat pain", "throat"],
        "foods": "warm soups, rasam, soft khichdi, warm turmeric milk",
        "remedies": "warm salt-water gargle a few times a day, warm fluids, rest the voice",
        "avoid": "very spicy, fried or cold foods",
        "doctor": "difficulty swallowing or breathing, pain over 5 days, or high fever",
    },
    "acidity": {
        "keys": ["acidity", "gas", "heartburn", "bloating", "indigestion"],
        "foods": "buttermilk, banana, oats, plain rice with curd, cucumber, coconut water",
        "remedies": "small frequent meals, a short walk after eating, a few fennel seeds (saunf), don't lie down right after food",
        "avoid": "spicy, oily, fried food, tea on an empty stomach, late heavy dinners",
        "doctor": "chest pain, black stools, vomiting blood, weight loss, or symptoms most days",
    },
    "diarrhea": {
        "keys": ["diarrhea", "diarrhoea", "loose motion", "loose stool", "motions"],
        "foods": "ORS, rice kanji, banana, curd rice, boiled potato, salted rice water",
        "remedies": "sip ORS or clean water often, rest",
        "avoid": "milk-heavy sweets, oily or street food, raw salads",
        "doctor": "blood in stool, more than 2 days, signs of dehydration (very dry mouth, little urine, dizziness), or in babies and the elderly",
    },
    "constipation": {
        "keys": ["constipation", "hard stool", "not passing stool"],
        "foods": "papaya, banana, soaked raisins, whole wheat roti, vegetables, dal with fibre, buttermilk",
        "remedies": "more water, a warm glass of water in the morning, daily walking",
        "avoid": "too much maida, fried food, long gaps without water",
        "doctor": "severe pain, blood in stool, or lasting more than 2 weeks",
    },
    "nausea": {
        "keys": ["nausea", "vomit", "vomiting", "queasy"],
        "foods": "plain rice, dry toast or khakhra, banana, coconut water, ORS in small sips",
        "remedies": "ginger tea or a small piece of ginger, lemon water, sip slowly, rest sitting up",
        "avoid": "oily, strong-smelling and spicy food",
        "doctor": "can't keep fluids down for a day, blood in vomit, severe belly pain, or pregnancy with constant vomiting",
    },
    "headache": {
        "keys": ["headache", "head ache", "migraine", "thala noppi"],
        "foods": "water, coconut water, a light meal on time, banana",
        "remedies": "rest in a dark quiet room, cool or warm compress, ginger tea, less screen time, enough sleep",
        "avoid": "skipping meals, too much caffeine, dehydration",
        "doctor": "sudden severe headache, with fever and stiff neck, after a head injury, vision or speech trouble, or weakness",
    },
    "period_cramps": {
        "keys": ["period pain", "menstrual", "cramps", "periods"],
        "foods": "warm soups, iron-rich food like leafy greens, dates, jaggery in small amounts, ginger tea",
        "remedies": "hot-water bag on the lower belly, gentle walking, rest",
        "avoid": "very salty or processed food",
        "doctor": "very heavy bleeding, pain that stops daily life, or irregular cycles",
    },
    "skin": {
        "keys": ["skin", "rash", "itch", "eczema", "acne", "pimple", "fungal", "ringworm", "hives", "allergy"],
        "foods": "plenty of water, fruits and vegetables, curd or buttermilk, dal, nuts and seeds, coconut water",
        "remedies": "keep the area clean and dry, loose cotton clothes, do not scratch, cool compress for itching",
        "avoid": "very oily, spicy and sugary food, harsh soaps and creams, sharing towels",
        "doctor": "it spreads fast, has pus, comes with fever, lasts over a week, or the lips or face swell or breathing is hard",
    },
    "diabetes": {
        "keys": ["diabetes", "diabetic", "sugar level", "blood sugar", "high sugar"],
        "foods": "millets (ragi, jowar), vegetables, dal, sprouts, roasted chana, curd, small portions of rice, whole fruits in small amounts",
        "remedies": "regular meal times, a 10-15 minute walk after meals; methi water may help a little but never replaces medicine",
        "avoid": "sweets, sugary drinks, fruit juice, white rice in large portions, maida",
        "doctor": "very high or very low sugar, shakiness with sweating, confusion, or extreme thirst",
    },
    "high_bp": {
        "keys": ["high bp", "blood pressure", "hypertension", "bp is high", " bp "],
        "foods": "less salt, banana, leafy vegetables, curd, oats, fruits, coconut water in moderation",
        "remedies": "slow deep breathing, regular walking, enough sleep, take medicines on time",
        "avoid": "pickles, papad, salty snacks, packaged food, too much tea or coffee",
        "doctor": "BP very high with headache, chest pain, vision change, or breathlessness - call 108 or 112",
    },
}

EXTRA_REMEDIES = {
    "fever": "keep the room cool and airy, wear light cotton clothes, put a damp cloth on the forehead, sip coriander (dhaniya) water or ginger-tulsi tea if the stomach agrees",
    "cold_cough": "a pepper-ginger-tulsi kadha, a pinch of turmeric and pepper in warm milk, an extra pillow at night to keep the head raised, saline nasal drops for a blocked nose",
    "sore_throat": "warm ginger tea with a little honey (adults and children over 1 year), sip warm water often, rest the voice",
    "acidity": "jeera water, chewing a few fennel seeds, a cup of cold milk, raising the head end of the bed, loose clothes after meals",
    "diarrhea": "homemade ORS: 6 level teaspoons sugar and half a teaspoon salt in 1 litre of clean water, or a pharmacy ORS packet; curd with a pinch of salt",
    "constipation": "warm water with a little lemon in the morning, a fixed toilet time every day, light walking or gentle yoga like pawanmuktasana",
    "nausea": "smelling a cut lemon or ginger, small sips of cold ginger or jeera water, fresh air, a dry biscuit before getting out of bed",
    "headache": "drink two glasses of water first, gentle head and neck massage, a cool compress, resting in a quiet dark room",
    "period_cramps": "a warm bath, gentle yoga like child's pose, warm jeera or ginger water (avoid ajwain if pregnant), banana and nuts for magnesium",
    "skin": "a cool wet cloth for itching, aloe vera gel after a small patch test, plain coconut oil on dry (unbroken) skin, bathing with lukewarm water, and washing clothes in mild soap",
    "diabetes": "a daily walk, good sleep, methi seeds soaked overnight as a small extra, checking sugar regularly as the doctor advised",
    "high_bp": "5 minutes of slow deep breathing, a daily walk, 7-8 hours of sleep, less salt in cooking, and taking medicines on time",
}

MEAL_SLOTS = ["breakfast", "mid_morning", "lunch", "snack", "dinner", "bedtime"]

MEAL_GUIDE = {
    "general": {
        "breakfast": "idli with sambar, ragi dosa, vegetable upma, poha with peanuts, moong dal chilla, or oats with fruit, with a glass of milk or buttermilk",
        "mid_morning": "a seasonal fruit, coconut water, or a handful of soaked almonds or roasted chana",
        "lunch": "roti or a small portion of rice with dal, a green vegetable curry, salad and curd",
        "snack": "roasted makhana, sprouts chaat, boiled corn, a fruit, or buttermilk",
        "dinner": "light and early: 1-2 rotis with vegetable curry and dal, or khichdi with curd, or a bowl of soup, 2-3 hours before sleep",
        "bedtime": "a cup of warm milk, with a pinch of turmeric if you like; avoid heavy food",
    },
    "diabetes": {
        "breakfast": "ragi dosa or jowar roti with vegetables, moong dal chilla, vegetable upma with little oil, or sprouts or a boiled egg; skip sweet tea and white bread",
        "mid_morning": "a small guava or apple, roasted chana, or plain buttermilk",
        "lunch": "one roti or a small cup of rice, lots of vegetables, dal and salad; eat vegetables and dal first",
        "snack": "sprouts, roasted makhana or peanuts, cucumber with lemon, or unsweetened tea",
        "dinner": "early and light: 1-2 rotis with vegetables and dal or paneer, or vegetable soup",
        "bedtime": "a small glass of warm milk without sugar, only if hungry",
    },
    "high_bp": {
        "breakfast": "oats or ragi porridge, idli with a little chutney, banana, or fruit with curd",
        "mid_morning": "a banana, coconut water, or an orange",
        "lunch": "roti with dal and green vegetables cooked with little salt, curd and salad; skip pickle and papad",
        "snack": "unsalted roasted chana, a fruit, or buttermilk without extra salt",
        "dinner": "vegetable khichdi, roti with sabzi, or vegetable soup with minimal salt",
        "bedtime": "warm milk; no salty snacks late at night",
    },
    "fever": {
        "breakfast": "soft idli, rice kanji or thin porridge, with warm fluids",
        "mid_morning": "coconut water, ORS, or a juicy fruit like orange or pomegranate",
        "lunch": "soft rice with moong dal, curd rice, or boiled vegetables",
        "snack": "buttermilk, a banana, or a warm soup",
        "dinner": "khichdi, rasam rice or vegetable soup",
        "bedtime": "warm water or a little turmeric milk",
    },
    "cold_cough": {
        "breakfast": "hot idli with sambar, ragi malt, vegetable upma, and a warm ginger tea",
        "mid_morning": "warm water with a little lemon, or tulsi tea",
        "lunch": "rasam rice, dal rice, or soft roti with vegetables",
        "snack": "a warm soup, ginger-tulsi tea, or a few roasted peanuts",
        "dinner": "light khichdi, or pepper rasam with rice, eaten early",
        "bedtime": "warm turmeric milk",
    },
    "acidity": {
        "breakfast": "oats, idli, poha or banana; don't start the day with only tea",
        "mid_morning": "a banana, coconut water or buttermilk",
        "lunch": "roti or rice with mild dal, lightly cooked vegetables and curd",
        "snack": "a banana, soaked almonds or plain biscuits; no fried snacks",
        "dinner": "light and at least 3 hours before lying down: khichdi, or soft roti with bottle gourd or ridge gourd curry",
        "bedtime": "a little cold milk if it suits you; don't lie down right after eating",
    },
    "diarrhea": {
        "breakfast": "rice kanji, plain idli, a banana, and ORS",
        "mid_morning": "ORS, salted rice water or coconut water",
        "lunch": "curd rice, soft rice with moong dal, or boiled potato",
        "snack": "a banana, stewed apple, or buttermilk",
        "dinner": "khichdi or rice kanji, light",
        "bedtime": "small sips of ORS; avoid milk sweets",
    },
    "constipation": {
        "breakfast": "warm water and soaked raisins first, then papaya, oats or ragi porridge, or whole-wheat roti with vegetables",
        "mid_morning": "a guava, papaya or orange, with a glass of water",
        "lunch": "roti with dal and plenty of vegetables, salad and buttermilk",
        "snack": "a fruit, sprouts, roasted chana or a handful of nuts",
        "dinner": "vegetable khichdi, or roti with a leafy vegetable, or soup",
        "bedtime": "a glass of warm water, and a ripe banana or papaya if you like",
    },
}

_SLOT_KEYS = {
    "breakfast": ["breakfast", "tiffin", "morning food"],
    "mid_morning": ["mid morning", "mid-morning", "11 am", "elevenses"],
    "lunch": ["lunch", "afternoon meal", "midday meal"],
    "snack": ["snack", "evening", "tea time", "munch"],
    "dinner": ["dinner", "supper", "night food", "night meal"],
    "bedtime": ["bedtime", "before sleep", "before bed", "sleeping"],
}
_FOOD_WORDS = [
    "eat", "eating", "food", "foods", "diet", "meal", "meals", "hungry",
    "breakfast", "lunch", "dinner", "snack", "snacks", "tiffin",
    "what to have", "suggest something", "recipe",
]
_FULL_DAY = ["diet plan", "full day", "whole day", "all day", "daily plan", "meal plan"]


def detect_meal_slot(text: str, now: datetime | None = None) -> str:
    t = text.lower()
    for slot, keys in _SLOT_KEYS.items():
        if any(k in t for k in keys):
            return slot
    h = (now or datetime.now(ZoneInfo("Asia/Kolkata"))).hour
    if 5 <= h < 10:
        return "breakfast"
    if 10 <= h < 12:
        return "mid_morning"
    if 12 <= h < 16:
        return "lunch"
    if 16 <= h < 19:
        return "snack"
    if 19 <= h < 22:
        return "dinner"
    return "bedtime"


def _explicit_slot(text: str) -> str | None:
    t = text.lower()
    for slot, keys in _SLOT_KEYS.items():
        if any(k in t for k in keys):
            return slot
    return None


def guidance_for(question: str, memory: str = "", context: str = "", force_meals: bool = False) -> str:
    q = f" {question.lower()} "
    ctx = f" {memory.lower()} {context.lower()} "

    if re.search(r"\b(what|which)\s+(food|foods|meal|meals|did i|have i|i)\s+(have\s+)?(taken|ate|eaten|had)\b", q):
        return (
            "The user is asking what food they already ate today. "
            "Check the conversation history above: if they mentioned eating something earlier, summarize it briefly; "
            "otherwise tell them clearly they haven't logged any meals in this chat yet and ask if they'd like a light suggestion."
        )

    hits = [k for k, v in FOOD_REMEDY_GUIDE.items() if any(key in q for key in v["keys"])]
    for k, v in FOOD_REMEDY_GUIDE.items():
        if k not in hits and any(key in ctx for key in v["keys"]):
            hits.append(k)

    asks_food = force_meals or any(w in q for w in _FOOD_WORDS)
    if not hits and not asks_food:
        return ""

    parts = [GENERAL_RULES]
    for k in hits[:3]:
        g = FOOD_REMEDY_GUIDE[k]
        extra = EXTRA_REMEDIES.get(k)
        parts.append(
            f"[{k}] Foods: {g['foods']}. Home remedies: {g['remedies']}"
            + (f"; more: {extra}" if extra else "")
            + f". Avoid: {g['avoid']}. See a doctor if: {g['doctor']}."
        )

    if not asks_food:
        return "\n".join(parts)

    plan_key = next((k for k in hits if k in MEAL_GUIDE), "general")
    plan = MEAL_GUIDE[plan_key]
    if any(w in q for w in _FULL_DAY):
        lines = "; ".join(f"{s.replace('_', ' ')}: {plan[s]}" for s in MEAL_SLOTS)
        parts.append(f"Full-day ideas ({plan_key}) - say only one meal at a time: {lines}.")
    else:
        explicit = _explicit_slot(question)
        if explicit:
            slot_label = explicit.replace("_", " ")
            parts.append(
                f"User specifically asked about {slot_label}. Do NOT mention the current clock time. "
                f"Open with 'For {slot_label}, you can have...' and suggest 2 items from ({plan_key}): {plan[explicit]}."
            )
        else:
            now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
            slot = detect_meal_slot(question, now=now_ist)
            time_str = now_ist.strftime("%I:%M %p").lstrip("0")
            slot_label = slot.replace("_", " ")
            parts.append(
                f"Current IST time is {time_str} ({slot_label} time). "
                f"Open your reply naturally by mentioning the time and meal (e.g., 'Since it's around {time_str}, for {slot_label} you can have...'), "
                f"then suggest 2 items from ({plan_key}): {plan[slot]}."
            )
    return "\n".join(parts)
