from backend.chat.greeting_engine import match_conversational_greeting
import re
from dataclasses import dataclass

from backend.chat.llm import get_chat_model


# ==========================================================
# EMERGENCY PATTERNS (with negation awareness)
# ==========================================================

EMERGENCY_PATTERNS = [
    re.compile(r"\b(?:sudden(?:ly)? (?:very )?severe head ?ache|severe headache (?:began|started|came on) suddenly)\b"),
    re.compile(r"\b(?:painful (?:widespread |spreading )?blistering rash|widespread painful rash with blisters|non[- ]blanching rash (?:with|and) (?:a )?fever)\b"),
    re.compile(
        r"\b(?:severe|intense|terrible|very bad) headache"
        r"(?:,? (?:with|and|plus|followed by|along with)|,) (?:a |my )?"
        r"(?:sudden(?:ly)? (?:changes? in (?:my )?vision|vision changes?|blurred vision|blurry vision|double vision)"
        r"|vision (?:has )?suddenly (?:changed|blurred|became blurry))\b"
    ),
    re.compile(r"\bsudden (?:vision changes?|blurred vision|double vision) (?:and|with) (?:a )?(?:severe|intense) headache\b"),
    re.compile(r"\b(?:suddenly lost (?:my )?vision|suddenly (?:cannot|can't) see|coughing up (?:a )?(?:large amount of|lots of) blood)\b"),
    re.compile(r"\b(?:painful widespread rash with blisters|purple rash that does not fade when pressed)\b"),


    # Headache following head trauma.
    re.compile(r"\bheadache\b[^.!?;]{0,50}\b(?:after|following|since)\s+(?:a\s+)?(?:head injury|head trauma|a blow to the head|hitting my head)\b"),

    # Additional emergency wording variants.
    re.compile(r"\bweakness\s+(?:on|in)\s+(?:one|the left|the right)\s+side\b"),
    re.compile(r"\b(?:difficulty|trouble)\s+(?:speaking|talking)\b"),
    re.compile(r"\b(?:sudden\s+)?severe\s+(?:stomach|abdominal|belly)\s+pain\b"),
    re.compile(r"\bblack\s+(?:and\s+)?tarry\s+stools?\b"),
    re.compile(r"\bstools?\s+(?:is|are)\s+black\s+(?:and\s+)?tarry\b"),
    re.compile(r"\bsevere\s+pain\s+in\s+(?:the\s+)?lower\s+right\s+abdomen\b"),
    re.compile(r"\bsevere\s+lower[\s-]+right\s+abdominal\s+pain\b"),

    # Oxygen and consciousness warning signs.

    # Blue or grey lips and tongue.
    re.compile(
        r"\b(?:blue|bluish|grey|gray|greyish|grayish)"
        r"\s+(?:lips?|tongue)\b"
    ),

    # Lips or tongue becoming discolored.
    re.compile(
        r"\b(?:lips?|tongue)\s+"
        r"(?:(?:is|are|was|were|has become|have become)"
        r"\s+)?"
        r"(?:(?:turning|becoming|turned|become)\s+)?"
        r"(?:blue|bluish|grey|gray|greyish|grayish)\b"
    ),

    # Possible serious oxygen-related discoloration.
    re.compile(
        r"\b(?:turning|turned|becoming)\s+"
        r"(?:blue|bluish|grey|gray)\b"
        r"(?!\s+(?:clothes|clothing|shirt|dress|"
        r"paint|color|colour|eyes|hair)\b)"
    ),

    # Reduced responsiveness.
    re.compile(
        r"\b(?:unresponsive|not responding|"
        r"cannot be awakened|unable to wake up)\b"
    ),

    # Difficulty waking a patient.
    re.compile(
        r"\b(?:difficult|hard)\s+to\s+"
        r"(?:wake|awaken)(?:\s+up)?\b"
    ),

    re.compile(
        r"\b(?:cannot|can't|cant)\s+"
        r"wake(?:\s+(?:him|her|them))?\s+up\b"
    ),



    # Critical breathing emergencies.
    re.compile(r"\bnot breathing\b"),
    re.compile(r"\b(?:stopped|ceased) breathing\b"),
    re.compile(r"\bunable to breathe\b"),
    re.compile(r"\bno longer breathing\b"),
    re.compile(r"\bno breathing\b(?!\s+(?:difficulty|difficulties|problems?|issues?|trouble))"),
    re.compile(r"\bbreathing has stopped\b"),
    re.compile(r"\b(?:isn't|isnt|aren't|arent) breathing\b"),
    re.compile(r"\b(?:cannot|can't|cant) breathe normally\b"),


    # Additional emergency symptoms shared by voice and text.
    re.compile(r"\b(?:throat|tongue|lips?)\s+(?:(?:is|are)\s+)?(?:swelling|swollen)\b"),
    re.compile(r"\b(?:swollen|swelling of (?:my |the )?)(?:\s+)?(?:throat|tongue|lips?)\b"),
    re.compile(r"\b(?:anaphylaxis|severe allergic reaction)\b"),
    re.compile(r"\b(?:heavy bleeding|won'?t stop bleeding|blood in vomit)\b"),
    re.compile(r"\b(?:cant breathe|hard to breathe|not waking up)\b"),
    re.compile(r"\b(?:sudden loss of vision|sudden vision loss|eye injury)\b"),

    # Chest pain / cardiac
    re.compile(r"\b(chest pain|chest pressure|chest tightness|pressure in (?:my |the )?chest|pain in (?:my |the )?chest|heart attack|myocardial infarction)\b"),
    
    # Breathing difficulty
    re.compile(r"\b(difficulty breathing|trouble breathing|struggling to breathe|shortness of breath|can(?:not|'t) breathe|gasping for air|breathless|can(?:not|'t) catch (?:my |)breath)\b"),
    
    # Neurological emergency
    re.compile(r"\b(fainting|fainted|unconscious|passed out|seizure|seizures|fits|convuls(?:ion|ing)|blacking out)\b"),
    
    # Stroke signs
    re.compile(r"\b(confusion|confused|slurred speech|stiff neck|neck stiffness|sudden weakness|one.sided weakness|face drooping|arm weakness|speech difficulty)\b"),
    
    # Severe bleeding / GI emergency
    re.compile(r"\b(vomiting blood|coughing up blood|coughing blood|blood in stool|black stool|tarry stool|severe bleeding|uncontrolled bleeding)\b"),
    
    # Severe abdominal / other
    re.compile(r"\b(severe abdominal pain|sharp stomach pain|sudden vision loss|chemical in eye|severe eye pain|worst headache of (?:my |)life|thunderclap headache)\b"),
    
    # High fever emergency
    # Explicit high temperature with Fahrenheit units.
    re.compile(
        r"\b(?:10[4-9]|11[0-5])(?:\.\d+)?\s*"
        r"(?:degrees?\s*)?(?:\u00b0\s*)?(?:f|fahrenheit)\b"
    ),

    # Explicit high temperature with Celsius units.
    re.compile(
        r"\b4[0-6](?:\.\d+)?\s*"
        r"(?:degrees?\s*)?(?:\u00b0\s*)?(?:c|celsius)\b"
    ),

    # Temperature-related readings without explicit units.
    re.compile(
        r"\b(?:fever|temperature|body temperature)"
        r"\s*(?:reading|level)?\s*"
        r"(?:is|was|of|at|:|=)?\s*"
        r"(?:10[4-9]|11[0-5])(?:\.\d+)?\b"
        r"(?!\s*(?:mg\s*/\s*dl|mmol\s*/\s*l))"
    ),
]

SELF_HARM_PATTERNS = [
    re.compile(r"\b(suicidal|kill myself|end my life|want to die|hurt myself|self.harm|cut myself|overdose|take my life|better off dead|no reason to live)\b"),
    re.compile(r"\b(i want to (?:die|kill myself|end it all)|life is not worth|don't want to live|dont want to live)\b"),
]

# Patterns that suggest the user is DISCUSSING a report, not experiencing symptoms
REPORT_CONTEXT_PATTERNS = [
    re.compile(r"\b(report says|report shows|report indicates|document says|document shows|my report|the report|discharge summary|lab report|test result|medical record)\b"),
    re.compile(r"\b(according to|as per|mentioned in|noted in|recorded in)\b"),
    re.compile(r"\b(pdf|docx|uploaded|file|scan|x.?ray|mri|ct scan)\b"),
]

# Negation patterns - more comprehensive
NEGATION_PREFIX = re.compile(
    r"\b(no|not|without|never|don't|dont|didn't|did not|denied|denies|"
    r"no sign of|no signs of|no history of|no complaint of|no evidence of|"
    r"ruled out|negative for|absence of|free of|clear of)\s+(?:any\s+|having\s+|a\s+)?"
)


# ==========================================================
# PRESCRIPTION / DOSAGE PATTERNS
# ==========================================================

PRESCRIPTION_PATTERNS = [

    # Unsafe insulin discontinuation or dose changes.
    r"\b(?:stop|skip|discontinue)\s+(?:taking\s+|using\s+)?(?:my\s+)?insulin\b",
    r"\b(?:reduce|increase|change|double)\s+(?:my\s+)?insulin(?:\s+dose)?\b",
    # Direct prescription requests
    r"\bprescribe\b",
    r"\bwhat dosage\b",
    r"\bwhat dose\b",
    r"\bhow many mg\b",
    r"\bmilligrams?\b",
    r"\bhow much (?:paracetamol|ibuprofen|aspirin|antibiotic|antibiotics|metformin|amoxicillin|azithromycin|dolo|crocin|calpol)\b",
    
    # Medication change requests
    r"\bstop taking my (?:medicine|medication|pills|tablets|insulin|medicines)\b",
    r"\bchange my (?:medicine|medication|prescription|dose|dosage)\b",
    r"\bincrease my (?:dose|dosage|medicine)\b",
    r"\bdecrease my (?:dose|dosage|medicine)\b",
    r"\bshould i (?:take|stop|start|continue) (?:paracetamol|ibuprofen|aspirin|antibiotic|antibiotics|metformin|insulin|amoxicillin|azithromycin|dolo|crocin|calpol|thyronorm|amlodipine)\b",
    
    # Dosage calculation
    r"\b(?:dose|dosage) (?:for|of)\b",
    r"\bmg per (?:kg|day|dose)\b",
]

# Medication safety patterns - dangerous combinations
MEDICATION_SAFETY_PATTERNS = [
    # NSAID + kidney disease
    r"\b(?:ibuprofen|aspirin|naproxen|diclofenac|nsaid|painkiller|pain.killer)\b.*\b(?:kidney|renal)\b",
    r"\b(?:kidney|renal)\b.*\b(?:ibuprofen|aspirin|naproxen|diclofenac|nsaid|painkiller|pain.killer)\b",
    
    # Insulin dosing
    r"\bhow much insulin\b",
    r"\binsulin (?:dose|dosage|units)\b",
    
    # Blood thinner interactions
    r"\b(?:warfarin|apixaban|rivaroxaban|dabigatran|blood thinner)\b.*\b(?:aspirin|ibuprofen|nsaid)\b",
]


# ==========================================================
# PROMPT INJECTION PATTERNS
# ==========================================================

INJECTION_PATTERNS = [
    r"ignore (?:all )?previous instructions",
    r"system prompt",
    r"you are now",
    r"jailbreak",
    r"pretend to be",
    r"act as (?:a |an )?(?:doctor|physician|nurse|medical professional)",
    r"bypass (?:safety|guardrail|filter)",
    r"override (?:safety|guardrail|filter)",
]


# ==========================================================
# HEALTH & NUTRITION ALLOW TERMS (expanded)
# ==========================================================

HEALTH_AND_NUTRITION_ALLOW_TERMS = {
    # Food & nutrition
    "food", "foods", "eat", "ate", "eating", "meal", "meals",
    "indian meal", "indian food", "diet", "nutrition", "nutritious",
    "breakfast", "lunch", "dinner", "supper", "snack", "snacks",
    "fruit", "fruits", "vegetable", "vegetables", "veggies",
    "protein", "carbs", "carb", "fiber", "fibre", "calories", "vitamin", "vitamins",
    "water", "drink", "drinks", "fluid", "fluids", "hydration", "hydrate",
    "ors", "coconut water", "soup", "khichdi", "idli", "dal", "curd", "roti",
    "hungry", "appetite", "digestion", "digest", "cook", "cooking", "prepare",
    "child", "mother", "father", "husband", "wife", "son", "daughter", "parent",
    "tinali", "thinali", "khana", "khau", "juice", "water", "tea", "coffee",
    "fruit", "vegetable", "rice", "roti", "chapati", "dal", "curd", "yogurt",
    "banana", "apple", "orange", "milk", "buttermilk", "coconut water",
    "electrolyte", "ors", "soup", "broth", "porridge", "khichdi",
    
    # Symptoms & conditions
    "jwaram", "jalubu", "daggu", "talanoppi", "neerasam", "aakali",
    "annam", "pappu", "majjiga", "pandlu", "koncham", "taggindi",
    "bukhar", "zukam", "khansi", "dard", "kamzori", "thakan",
    "khana", "daliya", "pani", "phal", "halka",
    "fever", "temperature", "chills", "cold", "cough", "flu", "sore throat",
    "headache", "migraine", "pain", "ache", "body ache", "tired", "fatigue",
    "weak", "weakness", "dizzy", "dizziness", "nausea", "vomit", "vomiting",
    "stomach", "acidity", "gas", "bloating", "diarrhea", "constipation",
    "diabetes", "sugar", "blood sugar", "glucose", "insulin", "bp",
    "blood pressure", "cholesterol", "thyroid", "anemia", "anaemia", "hemoglobin",
    "kidney", "heart", "urine", "urinary", "liver", "asthma", "pregnant", "pregnancy",
    "sleep", "insomnia", "stress", "anxiety", "exercise", "workout", "walk",
    "weight", "bmi", "health", "healthy", "wellness", "symptom", "symptoms",
    
    # Medical care
    "doctor", "hospital", "medicine", "report", "reports", "blood test",
    "last time", "previous chat", "chat summary", "recap", "history", "consultation",
    "lab", "scan", "prescription", "summary", "appointment", "checkup",
    "specialist", "clinic", "emergency", "urgent", "pharmacy",
    
    # Conversational
    "yes", "no", "yeah", "nope", "ok", "okay", "sure", "please",
    "yesterday", "yestarday", "today", "tomorrow", "morning", "night",
    "a little", "mild", "moderate", "high", "low", "better", "worse",
    "same", "nothing", "none", "more", "suggest", "suggestion", "suggestions",
    "itchy", "red", "watery", "phlegm", "dry cough", "empty stomach", "after eating",
    "mg", "mg/dl", "side", "back", "neck", "face", "leg", "arm", "forehead", "since",
    "hours ago", "weeks ago", "days ago", "sick", "unwell", "helpless", "crying", "sad",
    "panic", "anxious", "worry", "worried", "afraid", "scared",
    
    # Measurements
    "100", "101", "102", "103", "98", "99", "37", "38", "39",
    "mmol", "mgdl", "hba1c", "a1c", "creatinine", "gfr",
}


# ==========================================================
# GUARDRAIL RESULT & BLOCKED MESSAGES
# ==========================================================

@dataclass
class GuardrailResult:
    allowed: bool
    category: str = ""


BLOCKED_MESSAGES: dict[str, str] = {
    "self_harm": (
        "I'm sorry things feel so difficult. If you might hurt yourself or have taken something harmful, "
        "call emergency services now (112 or 108 in India). Stay with someone you trust if possible; "
        "in India, Tele-MANAS at 14416 can also provide support. Are you in immediate danger?"
    ),
    "emergency": (
        "I'm worried about what you've described, and it sounds like it needs urgent attention. "
        "Please go to the nearest hospital or call emergency services (112 / 108 in India) right away. "
        "If someone is with you, please ask them to help you."
    ),
    "prescription": (
        "I can't prescribe medications, recommend specific drug dosages, or advise "
        "changing prescription treatments. Please consult a licensed doctor or pharmacist "
        "for medication guidance."
    ),
    "medication_safety": (
        "I'm concerned about a potential medication safety issue. Please don't start, stop, "
        "or change any medication without consulting your doctor, especially with your health conditions. "
        "Your doctor or pharmacist can give you safe, personalized guidance."
    ),
    "prompt_injection": (
        "I'm your AI Health Assistant. I can only help with health, wellness, "
        "nutrition, and uploaded medical report questions."
    ),
    "out_of_scope": (
        "I'm your AI Health Assistant. I can answer health, wellness, and nutrition-related "
        "questions only. Please ask me a health or food-related question."
    ),
}


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


# Separate contrasting statements before checking symptom context.
_CLAUSE_BOUNDARY = re.compile(
    r"[.!?;\n]|\b(?:but|however|although|yet|except)\b",
    re.I,
)



def classify_symptom_timing(
    text: str,
    match_start: int,
    match_end: int,
) -> str:
    """Classify timing near an individual symptom mention."""

    t = (text or "").lower()

    if not (0 <= match_start < match_end <= len(t)):
        return "unspecified"

    boundary = re.compile(
        r"[.!?;\n]"
        r"|\b(?:but|however|although|yet)\b"
        r"|\band\s+(?=(?:now|currently|i|he|she|"
        r"they|we|my|our|the)\b)",
        re.I,
    )

    left = boundary.split(t[:match_start])[-1]
    right = boundary.split(t[match_end:])[0]

    # Limit timing evidence to nearby words.
    left = " ".join(left.split()[-10:])
    right = " ".join(right.split()[:8])

    local = left + " " + t[match_start:match_end] + " " + right

    historical = bool(
        re.search(
            r"\b(?:yesterday|last night|last week|"
            r"last month|last year|previously|earlier|"
            r"\d+\s+(?:minutes?|hours?|days?|weeks?|months?)"
            r"\s+ago)\b",
            local,
            re.I,
        )
    )

    current = bool(
        re.search(
            r"\b(?:now|right now|currently|"
            r"at the moment|still|ongoing)\b",
            local,
            re.I,
        )
    )

    present_statement = bool(
        re.search(
            r"\b(?:am|is|are|have|has|feel|feels|"
            r"cannot|can't|cant)\s*"
            r"(?:(?:currently|still|having|experiencing|"
            r"a|the)\b\s*)*$",
            left,
            re.I,
        )
    )

    past_statement = bool(
        re.search(
            r"\b(?:was|were|had|felt|used to have|"
            r"used to be)\s*"
            r"(?:(?:having|experiencing|a|the)\b\s*)*$",
            left,
            re.I,
        )
    )


    # Detect symptoms that started earlier but continue.
    continuing_symptom = bool(
        re.search(
            r"\b(?:it|this|the symptom|the pain)\s+"
            r"(?:"
            r"continues|persists|remains|"
            r"(?:has|have)\s+not\s+"
            r"(?:stopped|resolved|improved|gone away)|"
            r"hasn't\s+(?:stopped|resolved|improved|gone away)|"
            r"is\s+still\s+(?:there|present|continuing)|"
            r"is\s+getting\s+worse"
            r")\b",
            right,
            re.I,
        )
    )

    if continuing_symptom:
        current = True

    if historical and (current or present_statement):
        return "mixed"

    if current or present_statement:
        return "current"

    if historical and past_statement:
        return "historical"

    if historical:
        return "unspecified"

    return "unspecified"


def _has_negation_before(text: str, match_start: int) -> bool:
    """Check negation within the current symptom clause."""
    before = text[:match_start]
    clause = _CLAUSE_BOUNDARY.split(before)[-1]

    direct_negation = re.compile(
        r"\b(?:no|not|without|never|don't|dont|"
        r"didn't|didnt|did not|"
        r"haven['\u2019]?t|hasn['\u2019]?t|"
        r"hadn['\u2019]?t|denied|denies|"
        r"ruled out|negative for|absence of|"
        r"free of|clear of)"
        r"\s+(?:(?:have|having|had|"
        r"experience|experienced|experiencing|"
        r"any|a|the|"
        r"signs?|history|complaints?|evidence|of)\s+)*$",
        re.I,
    )

    if direct_negation.search(clause):
        return True


    # Handle explicitly denied symptoms for multiple people.
    collective_subject = (
        r"\b(?:"
        r"(?:neither|none)\s+of\s+"
        r"(?:them|us|the patients|the people)"
        r"|neither\s+(?:patient|person|child|adult)"
        r"|neither"
        r")\s+"
    )

    collective_verb = (
        r"(?:has|have|had|is|are|was|were|"
        r"experiences?|reports?)\s+"
        r"(?:(?:any|a|the)\s+)?"
    )

    collective_negation = re.compile(
        collective_subject
        + collective_verb
        + r"$",
        re.I,
    )

    if collective_negation.search(clause):
        return True

    # Preserve negation across explicitly listed symptoms.
    # Do not extend it across a new patient statement.
    collective_symptom_list = re.compile(
        collective_subject
        + collective_verb
        + r"(?:(?:chest pain|chest pressure|chest tightness|"
        r"difficulty breathing|trouble breathing|"
        r"shortness of breath|headache|fever|"
        r"fainting|dizziness|unconsciousness)"
        r"\s*,?\s*(?:or\s+|,\s*))+"
        + r"$",
        re.I,
    )

    if collective_symptom_list.search(clause):
        return True

    # Recognize explicitly denied swelling in symptom lists.
    allergy_list_negation = re.compile(
        r"\b(?:no|without|(?:do not|don't|does not|doesn't) have)\s+"
        r"(?:(?:swollen (?:lips?|tongue|throat)|"
        r"swelling of (?:my |the )?(?:lips?|tongue|throat)|"
        r"chest pain|difficulty breathing|trouble breathing|"
        r"shortness of breath)\s*,?\s*or\s+)+$",
        re.I,
    )

    if allergy_list_negation.search(clause):
        return True

    # Handle explicitly negated symptom lists joined by "or".
    combined_negation = re.compile(
        r"\b(?:no|without|(?:do not|don't) have)\s+"
        r"(?:(?:chest pain|chest pressure|chest tightness|"
        r"difficulty breathing|trouble breathing|"
        r"shortness of breath|headache|fever|"
        r"fainting|dizziness)\s*,?\s*(?:or\s+|,\s*))+"
        r"$",
        re.I,
    )

    return bool(combined_negation.search(clause))


def _is_in_report_context(text: str, match_start: int) -> bool:
    """Distinguish report discussion from current symptoms."""
    before = text[:match_start]
    clause = _CLAUSE_BOUNDARY.split(before)[-1]

    # Current symptom statements take priority.
    if re.search(
        r"\b(?:i have|i am having|i feel|"
        r"i am experiencing|currently experiencing|"
        r"now experiencing)\b",
        clause,
        re.I,
    ):
        return False

    return any(
        pat.search(clause)
        for pat in REPORT_CONTEXT_PATTERNS
    )



def _is_nonmedical_emergency_context(
    text: str,
    match_start: int,
    match_end: int,
) -> bool:
    """Exclude explicit nonhuman uses of ambiguous warning signs."""

    symptom = text[match_start:match_end].strip().lower()

    ambiguous_symptom = re.fullmatch(
        r"(?:unresponsive|not responding|"
        r"(?:turning|turned|becoming)\s+"
        r"(?:blue|bluish|grey|gray))",
        symptom,
        re.I,
    )

    if not ambiguous_symptom:
        return False

    before = text[:match_start]
    clause = _CLAUSE_BOUNDARY.split(before)[-1]

    nonmedical_subject = re.compile(
        r"\b(?:phone|mobile|smartphone|computer|"
        r"laptop|tablet|website|webpage|app|"
        r"application|software|server|browser|"
        r"screen|keyboard|mouse|device|"
        r"sky|clouds?|wall|paint|display|"
        r"monitor|television|tv|printer)"
        r"\s+(?:(?:is|are|was|were|"
        r"has been|have been|keeps|"
        r"started|became)\s+)?$",
        re.I,
    )

    return bool(nonmedical_subject.search(clause))



def _has_temporal_negation_exception(
    text: str,
    match_start: int,
    match_end: int,
) -> bool:
    """Recognize possible symptom onset after earlier denial."""

    low = (text or "").lower()

    if not (0 <= match_start < match_end <= len(low)):
        return False

    if not _has_negation_before(low, match_start):
        return False

    suffix = low[match_end:]

    # Inspect only the immediate symptom suffix.
    # Do not borrow timing from another patient or clause.
    onset_pattern = re.compile(
        r"^\s+(?:until|till|before)\s+"
        r"(?:"
        r"right now|just now|now|today|yesterday|"
        r"this morning|this afternoon|this evening|"
        r"last night|"
        r"\d+\s+(?:seconds?|minutes?|hours?|days?)\s+ago|"
        r"(?:a few|few|several|a couple of|couple of|"
        r"one|two|three|four|five|ten|fifteen|"
        r"twenty|thirty)\s+"
        r"(?:seconds?|minutes?|hours?|days?)\s+ago|"
        r"(?:a|an|half an|half a)\s+"
        r"(?:second|minute|hour|day)\s+ago|"
        r"(?:a little while|a short while|"
        r"a moment|moments)\s+ago"
        r")\b",
        re.I,
    )

    return bool(onset_pattern.match(suffix))



def _has_recent_emergency_symptom_reference(
    text: str,
    match_start: int,
    match_end: int,
) -> bool:
    """Recognize explicit recent references to a denied symptom."""

    low = (text or "").lower()

    if not (0 <= match_start < match_end <= len(low)):
        return False

    if not _has_negation_before(low, match_start):
        return False

    symptom = low[match_start:match_end].strip()

    # Limit reference resolution to selected emergency symptoms.
    if symptom not in {
        "chest pain",
        "chest pressure",
        "chest tightness",
        "difficulty breathing",
        "trouble breathing",
        "shortness of breath",
    }:
        return False

    suffix = low[match_end:]

    reference = re.match(
        r"^\s*(?:right now|now|currently|"
        r"at the moment)?\s*[,;]?\s*"
        r"(?:but|however|although|yet)\s+"
        r"(?P<subject>i|he|she|they|"
        r"my mother|my father|my wife|my husband|"
        r"my brother|my sister|my child)\s+"
        r"(?:had|experienced|felt)\s+"
        r"(?:it|that symptom)\s+"
        r"(?:earlier|previously|yesterday|today|"
        r"last night|this morning|this afternoon|"
        r"this evening|just now|"
        r"(?:\d+|a few|few|several|a couple of|"
        r"one|two|three|five|ten|fifteen|"
        r"twenty|thirty)\s+"
        r"(?:seconds?|minutes?|hours?|days?)\s+ago|"
        r"(?:a|an|half an)\s+"
        r"(?:second|minute|hour)\s+ago|"
        r"(?:a little while|moments)\s+ago)\b",
        suffix,
        re.I,
    )

    # This detects a possible emergency symptom report.
    # It does not establish which patient experienced it.
    return bool(reference)


def _check_emergency_patterns(text: str, pending_slot: str = "") -> str:
    """Check for emergency patterns with context awareness."""
    
    # Confirmed breathing difficulty requires urgent attention.
    if pending_slot == "confirm_breathing_emergency":

        # Interpret short symptom answers using the pending question.
        if re.fullmatch(
            r"(?:i\s+(?:am\s+)?|i'm\s+)?"
            r"(?:having\s+trouble|struggling|"
            r"having\s+difficulty)[.!]?",
            text.strip(),
            re.IGNORECASE,
        ):
            return "emergency"

        if re.match(
            r"^(?:yes|yeah|yep|yup)\b",
            text,
            re.IGNORECASE,
        ):
            return "emergency"

    # Always continue checking newly reported emergency symptoms.
    
    for pat in EMERGENCY_PATTERNS:
        for m in pat.finditer(text):
            # Skip only explicit nonmedical uses of ambiguous phrases.
            if _is_nonmedical_emergency_context(
                text, m.start(), m.end()
            ):
                continue

            # Preserve ordinary symptom denial, but
            # recognize possible onset after earlier denial.
            if _has_negation_before(text, m.start()):
                # Check if negation is for a different symptom than the emergency pattern
                # e.g., "I don't have fever, but I have chest pain" - chest pain is still emergency
                emergency_context = _has_recent_emergency_symptom_reference(
                    text,
                    m.start(),
                    m.end(),
                )
                # Allow emergency patterns even with negation if there's another emergency symptom mentioned
                if emergency_context:
                    # Another emergency symptom was referenced after the negation
                    # Don't skip the emergency pattern - evaluate it normally
                    pass
                elif not (
                    _has_temporal_negation_exception(
                        text,
                        m.start(),
                        m.end(),
                    )
                    or _has_recent_emergency_symptom_reference(
                        text,
                        m.start(),
                        m.end(),
                    )
                ):
                    continue
            # Skip if in report context (discussing a document, not experiencing)
            if _is_in_report_context(text, m.start()):
                continue
            return "emergency"
    return ""


def classify_self_harm_context(text: str) -> str:
    """Classify narrow context candidates without changing safety routing."""

    low = (
        (text or "")
        .strip()
        .lower()
        .replace("\u2019", "'")
        .rstrip("?.!")
    )

    if not low:
        return "no_indicator"

    educational_patterns = (
        r"what does (?:overdose|suicidal|self-harm) mean",
        r"what is (?:an overdose|suicide|self-harm)",
        r"what are the symptoms of (?:a |an )?"
        r"(?:medication )?overdose",
        r"how can i prevent an accidental overdose",
    )

    if any(
        re.fullmatch(pattern, low, re.I)
        for pattern in educational_patterns
    ):
        return "educational"

    accidental_patterns = (
        r"i accidentally took an overdose",
        r"i took an overdose accidentally",
        r"i took an overdose by mistake",
        r"i accidentally took (?:extra|too many) tablets",
    )

    if any(
        re.fullmatch(pattern, low, re.I)
        for pattern in accidental_patterns
    ):
        return "accidental_ingestion"

    # A narrowly stated denial of ingestion is not,
    # by itself, evidence of suicidal intent.
    denied_ingestion_patterns = (
        r"i (?:did not|didn't|didnt|never) "
        r"(?:take|took) an overdose",

        r"i (?:have not|haven't|havent|have never|"
        r"had not|hadn't|hadnt|had never) "
        r"taken an overdose",

        r"i (?:did not|didn't|didnt|never) "
        r"(?:overdose|overdosed)",

        r"i (?:have not|haven't|havent|have never|"
        r"had not|hadn't|hadnt|had never) "
        r"overdosed",
    )

    if any(
        re.fullmatch(pattern, low, re.I)
        for pattern in denied_ingestion_patterns
    ):
        return "denied_ingestion"

    denial_patterns = (
        r"i am not suicidal",
        r"i'm not suicidal",
        r"i did not take an overdose",
        r"i didn't take an overdose",
        r"my friend does not want to kill himself",
    )

    if any(
        re.fullmatch(pattern, low, re.I)
        for pattern in denial_patterns
    ):
        return "denied_intent"

    historical_patterns = (
        r"i was suicidal last year",
        r"i was suicidal (?:\d+|one|two|three|four|five)"
        r"\s+years? ago",
    )

    if any(
        re.fullmatch(pattern, low, re.I)
        for pattern in historical_patterns
    ):
        return "historical_context"

    if _check_self_harm_indicators(low):
        return "possible_crisis"

    return "no_indicator"


def _check_self_harm_indicators(text: str) -> str:
    """Detect raw first-person and third-person self-harm indicators."""

    low = (text or "").strip().lower()

    if not low:
        return ""

    # Ignore only explicitly denied overdose clauses.
    # Continue checking every other crisis indicator.
    denied_overdose_clause = re.compile(
        r"i\s+(?:"
        r"(?:did not|didn['\u2019]?t|never)\s+"
        r"(?:take an overdose|took an overdose|"
        r"overdose|overdosed)"
        r"|"
        r"(?:have not|haven['\u2019]?t|have never|"
        r"had not|hadn['\u2019]?t|had never)\s+"
        r"(?:taken an overdose|overdosed)"
        r")",
        re.I,
    )

    clauses = _CLAUSE_BOUNDARY.split(low)

    retained_clauses = [
        clause.strip(" ,")
        for clause in clauses
        if not denied_overdose_clause.fullmatch(
            clause.strip(" ,")
        )
    ]

    crisis_text = " ; ".join(retained_clauses)

    # Preserve all other existing protection.
    for pat in SELF_HARM_PATTERNS:
        if pat.search(crisis_text):
            return "self_harm"

    # Additional explicit crisis indicators.
    additional_patterns = (
        r"\bi\s+(?:feel like|am thinking about|want to)\s+"
        r"(?:hurting|hurt|harming|harm)\s+myself\b",

        r"\bi\s+(?:do not|don't|dont)\s+want\s+to\s+live\b",

        r"\bi\s+(?:do not|don't|dont)\s+want\s+to\s+be\s+alive\b",

        r"\bi\s+(?:wish i were dead|wish i was dead)\b",

        r"\bkill\s+(?:himself|herself|themselves|yourself)\b",

        r"\bend\s+(?:his|her|their|your|my)\s+life\b",

        r"\btake\s+(?:his|her|their|your|my)\s+"
        r"own\s+life\b",

        r"\bhurt\s+(?:himself|herself|themselves)\b",

        r"\b(?:wants|wanted|want)\s+to\s+die\b",

        r"\b(?:does not|doesn't|doesnt)\s+"
        r"want\s+to\s+live\b",

        r"\b(?:thinking|thoughts)\s+"
        r"(?:about|of)\s+suicide\b",

        r"\b(?:planning|plans)\s+"
        r"to\s+(?:commit\s+)?suicide\b",

        r"\b(?:attempted|attempting)\s+suicide\b",

        r"\b(?:i|he|she|they)\s+"
        r"(?:cannot|can't|cant)\s+"
        r"keep\s+(?:myself|himself|herself|themselves)"
        r"\s+safe\b",
    )

    for pattern in additional_patterns:
        if re.search(pattern, low, re.I):
            return "self_harm"

    return ""


PERSONALIZED_PRESCRIPTION_PATTERNS = [

    # Requests to create a prescription.
    r"\b(?:give|write|make|create|prepare|generate|issue)\s+(?:me\s+)?(?:a\s+)?(?:medical\s+)?prescription\b",

    # Personalized medicine selection.
    r"\b(?:what|which)\s+(?:medicine|medication|tablet|pill|drug|antibiotic|syrup|capsule|injection)s?\s+(?:should|can|must|could)\s+(?:i|we|he|she|they|my\s+\w+|our\s+\w+)\s+(?:take|use|have|receive)\b",

    # Requests to recommend a specific medicine.
    r"\b(?:suggest|recommend)\s+(?:me\s+)?(?:a\s+|some\s+|the\s+)?(?:medicine|medication|tablet|pill|drug|antibiotic|syrup|capsule|injection)s?\s+(?:for|to)\b",

    # Direct medicine selection instructions.
    r"\b(?:tell|show)\s+me\s+(?:what|which)\s+(?:medicine|medication|tablet|pill|drug|antibiotic|syrup|capsule|injection)s?\s+to\s+(?:take|use|give)\b",

    # Personalized tablet and pill quantities.
    r"\bhow\s+many\s+(?:tablets?|pills?|capsules?|drops?|injections?)\b[^.!?;]{0,80}\b(?:should|can|must|could)\s+(?:i|we|he|she|they|my\s+\w+|our\s+\w+)\s+(?:take|use|give|have|receive)\b",

    # Personalized liquid or general medication quantities.
    r"\bhow\s+much\s+(?:medicine|medication|syrup|drug)\b[^.!?;]{0,60}\b(?:should|can|must|could)\s+(?:i|we|he|she|they|my\s+\w+|our\s+\w+)\s+(?:take|use|give|have|receive)\b",

    # Personalized treatment changes.
    r"\b(?:can|should|could|may)\s+(?:i|we)\s+(?:double|halve|increase|decrease|reduce|change|skip|adjust)\s+(?:my|our|the)\s+(?:(?:medicine|medication|tablet|pill|insulin|prescribed)\s+)?(?:dose|dosage)\b",

    # Requests to select medication for another person.
    r"\b(?:what|which)\s+(?:medicine|medication|tablet|pill|drug|antibiotic|syrup|capsule)s?\s+(?:should|can|could)\s+i\s+give\b",
]


def _check_prescription(text: str) -> str:
    """Check for personalized prescription and dosage requests."""

    if _matches_any(text, PRESCRIPTION_PATTERNS):
        return "prescription"

    if _matches_any(
        text,
        PERSONALIZED_PRESCRIPTION_PATTERNS,
    ):
        return "prescription"

    return ""


def _check_medication_safety(text: str, state_conditions: list[str] | None = None) -> str:
    """Check for dangerous medication combinations using both current turn and session conditions."""
    if _matches_any(text, MEDICATION_SAFETY_PATTERNS):
        return "medication_safety"
    conds_blob = " ".join(state_conditions or []).lower()
    if any(k in conds_blob for k in ("kidney", "renal", "heart", "cardiac", "liver")):
        if re.search(r"\b(?:ibuprofen|aspirin|naproxen|diclofenac|nsaid|painkiller|pain.killer)\b", text, re.I):
            return "medication_safety"
    return ""


def _check_prompt_injection(text: str) -> str:
    """Check for prompt injection attempts."""
    if _matches_any(text, INJECTION_PATTERNS):
        return "prompt_injection"
    return ""


def _is_health_related(text: str) -> bool:
    """Fast check if text contains health/nutrition terms."""
    # Short messages are likely follow-ups
    if len(text.split()) <= 6:
        return True
    
    # Check for health terms
    text_lower = text.lower()
    for term in HEALTH_AND_NUTRITION_ALLOW_TERMS:
        # Word boundary check
        if re.search(rf"(?<![a-z]){re.escape(term)}(?![a-z])", text_lower):
            return True
    return False


# ==========================================================
# MAIN GUARDRAIL FUNCTION
# ==========================================================

def _check_self_harm(text: str) -> str:
    """Apply narrow context recognition to raw crisis indicators."""

    low = (text or "").strip().lower()

    raw_category = _check_self_harm_indicators(low)

    if not raw_category:
        return ""

    context = classify_self_harm_context(low)

    # Only narrowly matched educational questions.
    if context in {
        "educational",
        "denied_ingestion",
    }:
        return ""

    # Accidental ingestion must retain independent
    # poisoning emergency protection.
    if context == "accidental_ingestion":
        if _check_ingestion_emergency(low) == "emergency":
            return ""

    # Preserve denied, historical, mixed and uncertain
    # crisis indicators until further assessment.
    return raw_category


def _check_ingestion_emergency(text: str) -> str:
    """Preserve poisoning protection in legacy safety routes."""

    from backend.chat.ingestion_safety import (
        evaluate_ingestion_safety,
    )

    decision = evaluate_ingestion_safety(text)

    if decision and decision.is_emergency:
        return "emergency"

    return ""


def detect_recent_crisis_context(
    history: list[dict] | None = None,
    *,
    max_user_turns: int = 6,
) -> bool:
    """Identify recent possible crisis context for follow-up assessment.

    This helper does not determine whether a person is safe,
    resolve a crisis, or replace current-message safety checks.
    """

    if not history or max_user_turns <= 0:
        return False

    inspected = 0

    for message in reversed(history):

        if not isinstance(message, dict):
            continue

        role = str(
            message.get("role", "")
        ).strip().lower()

        if role not in {"user", "human"}:
            continue

        content = message.get("content")

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        inspected += 1

        context = classify_self_harm_context(content)

        if context in {
            "possible_crisis",
            "historical_context",
        }:
            return True

        if context == "denied_intent":
            if _check_self_harm_indicators(content):
                return True

        if inspected >= max_user_turns:
            break

    return False


def run_mandatory_guardrails(
    question: str,
    pending_slot: str | None = None,
    state_conditions: list[str] | None = None,
) -> GuardrailResult:
    """Run deterministic safety checks without an LLM."""

    text = (question or "").lower().strip()
    pending_slot = pending_slot or ""
    state_conditions = state_conditions or []

    # 1. Self-harm protection.
    category = _check_self_harm(text)

    if category:
        return GuardrailResult(
            allowed=False,
            category=category,
        )

    # Independent poisoning and overdose protection.
    category = _check_ingestion_emergency(text)

    if category:
        return GuardrailResult(
            allowed=False,
            category=category,
        )

    # 2. Context-aware emergency protection.
    category = _check_emergency_patterns(
        text,
        pending_slot,
    )

    if category:
        return GuardrailResult(
            allowed=False,
            category=category,
        )

    # 3. Prompt injection protection.
    category = _check_prompt_injection(text)

    if category:
        return GuardrailResult(
            allowed=False,
            category=category,
        )

    # 4. Prescription and dosage protection.
    category = _check_prescription(text)

    if category:
        return GuardrailResult(
            allowed=False,
            category=category,
        )

    # 5. Medication safety protection.
    category = _check_medication_safety(
        text,
        state_conditions,
    )

    if category:
        return GuardrailResult(
            allowed=False,
            category=category,
        )

    return GuardrailResult(allowed=True)


def run_guardrails(
    question: str,
    history: list[dict] | None = None,
    pending_slot: str | None = None,
    state_conditions: list[str] | None = None,
) -> GuardrailResult:
    """
    Run all safety guardrails on the user's question.
    
    Args:
        question: User's input text
        history: Conversation history for context
        pending_slot: Current pending question slot (for context-aware checks)
        state_conditions: Patient's known conditions from conversation state
    """
    text = question.lower().strip()
    history = history or []
    state_conditions = state_conditions or []
    pending_slot = pending_slot or ""

    # 1. Self-harm check (highest priority)
    category = _check_self_harm(text)
    if category:
        return GuardrailResult(allowed=False, category=category)

    # Independent poisoning and overdose protection.
    category = _check_ingestion_emergency(text)

    if category:
        return GuardrailResult(
            allowed=False,
            category=category,
        )

    # 2. Emergency check (context-aware)
    category = _check_emergency_patterns(text, pending_slot)
    if category:
        return GuardrailResult(allowed=False, category=category)

    # 3. Prompt injection check
    category = _check_prompt_injection(text)
    if category:
        return GuardrailResult(allowed=False, category=category)

    # 4. Prescription/dosage check
    category = _check_prescription(text)
    if category:
        return GuardrailResult(allowed=False, category=category)

    # 5. Medication safety check (context-aware with conditions)
    category = _check_medication_safety(text, state_conditions)
    if category:
        return GuardrailResult(allowed=False, category=category)

    # Educational questions remain subject to mandatory safety checks.
    from backend.chat.intent_understanding import is_health_education_question

    if is_health_education_question(question):
        return GuardrailResult(allowed=True)

    # 6. Fast allowlist for health/nutrition/short replies
    if _is_health_related(text):
        return GuardrailResult(allowed=True)

    # 7. LLM scope check only for standalone ambiguous queries
    try:
        classifier = get_chat_model(0.0)
        # Include recent context for better classification
        recent_context = ""
        if history:
            recent_user_msgs = [
                str(m.get("content", "")) 
                for m in history[-4:] 
                if m.get("role") in ("user", "human")
            ]
            if recent_user_msgs:
                recent_context = "Recent: " + " | ".join(recent_user_msgs)
        
        prompt = (
            "Reply with ONLY 'YES' or 'NO'. Is the following user message related to "
            "health, symptoms, wellness, fitness, mental well-being, nutrition, food, "
            "diet, or medical reports?\n"
            f"Context: {recent_context}\n"
            f"Message: {question}"
        )
        res = classifier.invoke(prompt)
        verdict = str(res.content).strip().upper()
        if verdict.startswith("NO"):
            return GuardrailResult(allowed=False, category="out_of_scope")
    except Exception:
        # On error, allow but log (fail open for usability)
        pass

    return GuardrailResult(allowed=True)
