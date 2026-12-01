from backend.models import RouteDecision, MetadataFilters
from backend.chat.disease_registry import DISEASE_CATEGORIES, detect_categories
from backend.chat.conversation_state import normalize_patient_text
from backend.chat.conversation_state import get_or_create_state


def route_question(
    question: str,
    history: list[dict],
    conversation_id: str = "default"
) -> RouteDecision:

    text = normalize_patient_text(question)
    text_lower = text.lower().strip()

    # --------------------------------------------------
    # 1. Check conversation state for active consultation
    # --------------------------------------------------
    state = get_or_create_state(conversation_id)
    active_topic = state.active_topic
    
    # If in intake flow, prioritize the active consultation topic
    if state.pending_slot and active_topic:
        search_text = f"{question} related to {active_topic}"
        return RouteDecision(
            intent="semantic",
            search_text=search_text,
            reason=f"Intake follow-up for {active_topic}",
            filters=MetadataFilters(docType=active_topic) if active_topic else MetadataFilters()
        )

    # --------------------------------------------------
    # 2. Detect topics from CURRENT QUESTION first (most important)
    # --------------------------------------------------
    detected_cats = detect_categories(text)
    if detected_cats:
        active_topic = detected_cats[0].key

    # --------------------------------------------------
    # 3. Fallback: Check recent history for topics
    # --------------------------------------------------
    if not active_topic:
        for message in reversed(history[-6:]):
            if message.get("role") not in ("user", "human"):
                continue
            content = str(message.get("content", ""))
            norm_content = normalize_patient_text(content)
            cats = detect_categories(norm_content)
            if cats:
                active_topic = cats[0].key
                break

    # --------------------------------------------------
    # 2. Determine search intent and strategy
    # --------------------------------------------------
    
    # Document-specific queries (by filename)
    import re
    doc_match = re.search(r'["\']([^"\']+\.(?:pdf|docx|txt|md))["\']', question, re.IGNORECASE)
    if not doc_match:
        doc_match = re.search(r'\b([\w\-. ]+\.(?:pdf|docx|txt|md))\b', question, re.IGNORECASE)
    
    if doc_match:
        target_name = doc_match.group(1).strip()
        return RouteDecision(
            intent="metadata",
            search_text=question,
            reason=f"Document-specific query for: {target_name}",
            filters=MetadataFilters(fileName=target_name)
        )

    # Metadata filter queries
    metadata_filters = _extract_metadata_filters(text_lower)
    if metadata_filters and not metadata_filters.is_empty():
        return RouteDecision(
            intent="metadata",
            search_text=question,
            reason="Metadata filter query detected",
            filters=metadata_filters
        )

    # Nutrition/food queries (but NOT intake meal_relation questions)
    if _is_nutrition_query(text_lower):
        search_text = _expand_nutrition_query(text_lower, active_topic)
        return RouteDecision(
            intent="semantic",
            search_text=search_text,
            reason="Nutrition/food query - semantic search on condition-specific diet",
            filters=MetadataFilters()
        )

    # Lab value / test result queries
    if _is_lab_query(text_lower):
        search_text = _expand_lab_query(text_lower, active_topic)
        return RouteDecision(
            intent="semantic",
            search_text=search_text,
            reason="Lab value/test result query",
            filters=MetadataFilters()
        )

    # Symptom/care/management queries
    if _is_care_query(text_lower):
        search_text = _expand_care_query(text_lower, active_topic)
        return RouteDecision(
            intent="hybrid",
            search_text=search_text,
            reason="Care/management query - hybrid search for comprehensive info",
            filters=MetadataFilters(docType=active_topic) if active_topic else MetadataFilters()
        )

    # Cause/reason queries
    if _is_cause_query(text_lower):
        search_text = _expand_cause_query(text_lower, active_topic)
        return RouteDecision(
            intent="semantic",
            search_text=search_text,
            reason="Cause/reason query",
            filters=MetadataFilters(docType=active_topic) if active_topic else MetadataFilters()
        )

    # --------------------------------------------------
    # 3. Default: semantic search with context expansion
    # --------------------------------------------------
    
    search_text = question

    # Expand short follow-up questions using conversation context
    if active_topic and len(text_lower.split()) <= 8:
        short_followups = {"yes", "yeah", "yep", "ok", "okay", "sure", "please", "tell me", "more", "details", "why", "how", "what"}
        if text_lower not in short_followups:
            search_text = f"{question} related to {active_topic}"
        else:
            search_text = f"{active_topic} care management food drink"

    return RouteDecision(
        intent="semantic",
        search_text=search_text,
        reason="Rule-based health question routing",
        filters=MetadataFilters(docType=active_topic) if active_topic else MetadataFilters()
    )


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def _extract_metadata_filters(text: str) -> MetadataFilters | None:
    """Extract metadata filters from query text."""
    filters = MetadataFilters()
    found = False

    # Department detection
    dept_keywords = {
        "dermatology": ("health", "skin"),
        "skin department": ("health", "skin"),
        "skin report": ("health", "skin"),
        "cardiology": ("health", None),
        "heart report": ("health", None),
        "heart department": ("health", None),
        "neurology": ("health", None),
        "brain report": ("health", None),
        "headache report": ("health", None),
        "gastroenterology": ("health", None),
        "stomach report": ("health", None),
        "gastric report": ("health", None),
    }
    
    for keyword, (dept, doc_type) in dept_keywords.items():
        if keyword in text:
            filters.department = dept
            if doc_type:
                filters.docType = doc_type
            found = True
            break

    # Year detection
    import re
    year_match = re.search(r'\b(20\d{2})\b', text)
    if year_match:
        filters.year = int(year_match.group(1))
        found = True

    return filters if found else None


def _is_nutrition_query(text: str) -> bool:
    """Detect nutrition/food-related queries (EXCLUDING intake meal_relation questions)."""
    nutrition_terms = (
        "food", "foods", "what to eat", "should i eat", "can i eat", "meal", "meals", 
        "diet", "nutrition", "breakfast", "lunch", "dinner", "snack", "snacks", 
        "avoid", "eat", "drink", "drinks", "hydration", "fluid", "fluids",
        "tinali", "thinali", "khana", "khau", "juice", "water", "tea", "coffee",
        "fruit", "vegetable", "rice", "roti", "chapati", "dal", "curd", "yogurt",
        "banana", "apple", "orange", "milk", "buttermilk", "coconut water",
        "electrolyte", "ors", "soup", "broth", "porridge", "khichdi"
    )
    # EXCLUDE intake-related meal questions (these go to intake flow)
    intake_exclude = (
        "after eating", "before eating", "empty stomach", "after meal", "before meal", 
        "meal relation", "worse after", "worse before", "food trigger", "food cause"
    )
    if any(p in text for p in intake_exclude):
        return False
    return any(term in text for term in nutrition_terms)


def _is_lab_query(text: str) -> bool:
    lab_terms = (
        "blood test", "blood work", "lab result", "lab report", "test result",
        "hba1c", "hb a1c", "a1c", "glucose", "sugar level", "blood sugar",
        "creatinine", "urea", "bun", "gfr", "egfr", "kidney function",
        "lft", "liver function", "alt", "ast", "alp", "bilirubin",
        "tsh", "t3", "t4", "thyroid", "thyroid function",
        "lipid", "cholesterol", "hdl", "ldl", "triglyceride",
        "cbc", "hemoglobin", "hb", "wbc", "rbc", "platelet",
        "vitamin d", "vitamin b12", "iron", "ferritin",
        "crp", "esr", "inflammatory marker"
    )
    return any(term in text for term in lab_terms)


def _is_care_query(text: str) -> bool:
    care_terms = (
        "what should i do", "what to do", "care", "relief", "remedy", "tips", 
        "help", "manage", "management", "treat", "treatment", "home care",
        "self care", "recover", "recovery", "heal", "healing", "better",
        "reduce", "relieve", "ease", "comfort", "soothe", "calm",
        "precaution", "precautions", "warning", "sign", "when to see",
        "doctor", "hospital", "emergency", "urgent", "serious"
    )
    return any(term in text for term in care_terms)


def _is_cause_query(text: str) -> bool:
    cause_terms = (
        "reason", "reasons", "cause", "causes", "why", "why is", "why am",
        "what causes", "what caused", "how did", "trigger", "triggers",
        "because of", "due to", "result of", "from"
    )
    return any(term in text for term in cause_terms)


def _expand_nutrition_query(text: str, active_topic: str | None) -> str:
    if active_topic:
        return f"foods diet nutrition breakfast lunch dinner hydration for {active_topic}"
    return f"{text} diet nutrition food"


def _expand_lab_query(text: str, active_topic: str | None) -> str:
    if active_topic:
        return f"{text} lab test result interpretation for {active_topic}"
    return f"{text} lab test result"


def _expand_care_query(text: str, active_topic: str | None) -> str:
    if active_topic:
        return f"{text} self care home management warning signs for {active_topic}"
    return f"{text} care management"


def _expand_cause_query(text: str, active_topic: str | None) -> str:
    if active_topic:
        return f"{text} causes reasons triggers for {active_topic}"
    return f"{text} causes"