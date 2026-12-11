from backend.chat.greeting_engine import match_conversational_greeting
import re
from dataclasses import dataclass

from backend.chat.llm import get_chat_model


# ==========================================================
# EMERGENCY PATTERNS (with negation awareness)
# ==========================================================

EMERGENCY_PATTERNS = [
    # Chest pain / cardiac
    re.compile(r"\b(chest pain|chest tightness|pressure in (?:my |the )?chest|pain in (?:my |the )?chest|heart attack|myocardial infarction)\b"),
    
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
    re.compile(r"\b(10[4-9](?:\.\d)?\s*(?:[fF]|deg)?|4[0-3](?:\.\d)?\s*(?:deg|degrees)?\s*[cC])\b"),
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
        "I'm really sorry you're feeling this way, and I'm glad you told me. You don't have to go through "
        "this alone. Please reach out for support right away. In India, you can call Kiran (1800-599-0019) "
        "or Vandrevala Foundation (+91 9999 666 555) for free, confidential 24/7 help, "
        "or call 112 if you are in immediate danger. Your life matters."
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


def _has_negation_before(text: str, match_start: int) -> bool:
    """Check if there's a negation before the match."""
    before = text[max(0, match_start - 30):match_start]
    return bool(NEGATION_PREFIX.search(before))


def _is_in_report_context(text: str, match_start: int) -> bool:
    """Check if the match appears in a report-discussion context."""
    # Check broader context around the match
    window_start = max(0, match_start - 50)
    window_end = min(len(text), match_start + 50)
    context = text[window_start:window_end]
    
    for pat in REPORT_CONTEXT_PATTERNS:
        if pat.search(context):
            return True
    return False


def _check_emergency_patterns(text: str, pending_slot: str = "") -> str:
    """Check for emergency patterns with context awareness."""
    
    # Special handling for breathing clarification slot
    if pending_slot == "confirm_breathing_emergency":
        if re.search(r"\b(yes|yeah|yep|struggling|hard to breathe|trouble|difficulty|shortness|can't|cannot)\b", text, re.IGNORECASE):
            if not re.search(r"\bno\b", text, re.IGNORECASE):
                return "emergency"
        return ""
    
    for pat in EMERGENCY_PATTERNS:
        for m in pat.finditer(text):
            # Skip if negated
            if _has_negation_before(text, m.start()):
                continue
            # Skip if in report context (discussing a document, not experiencing)
            if _is_in_report_context(text, m.start()):
                continue
            return "emergency"
    return ""


def _check_self_harm(text: str) -> str:
    """Check for self-harm indicators."""
    for pat in SELF_HARM_PATTERNS:
        if pat.search(text):
            return "self_harm"
    return ""


def _check_prescription(text: str) -> str:
    """Check for prescription/dosage requests."""
    if _matches_any(text, PRESCRIPTION_PATTERNS):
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
