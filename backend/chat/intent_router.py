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
    # 2. Detect active topic from CURRENT QUESTION first (most important)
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
            
            # Try to detect category from this message
            cats = detect_categories(norm_content)
            if cats:
                active_topic = cats[0].key
                break

    # --------------------------------------------------
    # 2. Determine search intent and strategy
    # --------------------------------------------------
    
    # Check for document-specific queries (by filename)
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

    # Check for metadata filter queries (department, type, year, etc.)
    metadata_filters = _extract_metadata_filters(text_lower)
    if metadata_filters and not metadata_filters.is_empty():
        return RouteDecision(
            intent="metadata",
            search_text=question,
            reason="Metadata filter query detected",
            filters=metadata_filters
        )

    # Check for nutrition/food queries
    if _is_nutrition_query(text_lower):
        search_text = _expand_nutrition_query(text_lower, active_topic)
        return RouteDecision(
            intent="semantic",
            search_text=search_text,
            reason="Nutrition/food query - semantic search on condition-specific diet",
            filters=MetadataFilters(docType=active_topic) if active_topic else MetadataFilters()
        )

    # Check for lab value / test result queries
    if _is_lab_query(text_lower):
        search_text = _expand_lab_query(text_lower, active_topic)
        return RouteDecision(
            intent="semantic",
            search_text=search_text,
            reason="Lab value/test result query",
            filters=MetadataFilters()
        )

    # Check for symptom/care/management queries
    if _is_care_query(text_lower):
        search_text = _expand_care_query(text_lower, active_topic)
        return RouteDecision(
            intent="hybrid",
            search_text=search_text,
            reason="Care/management query - hybrid search for comprehensive info",
            filters=MetadataFilters(docType=active_topic) if active_topic else MetadataFilters()
        )

    # Check for cause/reason queries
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
        # Check if it's a very short follow-up
        short_followups = {"yes", "yeah", "yep", "ok", "okay", "sure", "please", "tell me", "more", "details", "why", "how", "what"}
        if text_lower not in short_followups:
            search_text = f"{question} related to {active_topic}"
        else:
            # For very short affirmatives, use the active topic context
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
    if any(word in text for word in ["dermatology", "skin department", "skin report"]):
        filters.department = "health"
        filters.docType = "skin"
        found = True
    elif any(word in text for word in ["cardiology", "heart report", "heart department"]):
        filters.department = "health"
        found = True
    elif any(word in text for word in ["neurology", "brain report", "headache report"]):
        filters.department = "health"
        found = True
    elif any(word in text for word in ["gastroenterology", "stomach report", "gastric report"]):
        filters.department = "health"
        found = True

    # Year detection
    import re
    year_match = re.search(r'\b(20\d{2})\b', text)
    if year_match:
        filters.year = int(year_match.group(1))
        found = True

    # File name keywords
    if "report" in text or "document" in text or "file" in text:
        # Could add keyword filter here if needed
        pass

    return filters if found else None


def _is_nutrition_query(text: str) -> bool:
    """Detect nutrition/food-related queries."""
    explicit_ask = any(
        p in text
        for p in (
            "what to eat", "should i eat", "can i eat", "can she eat", "can he eat",
            "cook", "cooking", "prepare", "meal plan", "diet", "nutrition",
            "food", "foods", "fruit", "fruits", "give her", "give him", "feed",
        )
    )
    meal_relation_phrases = (
        "after eating", "before eating", "empty stomach", "after meal", "before meal",
        "after dinner", "after lunch", "after breakfast", "before dinner", "before lunch", "before breakfast",
        "meal relation",
    )
    if any(p in text for p in meal_relation_phrases) and not explicit_ask:
        return False

    nutrition_terms = (
        "food", "foods", "what to eat", "should i eat", "can i eat", "meal", "meals",
        "diet", "nutrition", "breakfast", "lunch", "dinner", "snack", "snacks",
        "avoid", "eat", "drink", "drinks", "hydration", "fluid", "fluids",
        "cook", "cooking", "prepare", "give her", "give him", "feed",
        "tinali", "thinali", "khana", "khau", "juice", "water", "tea", "coffee",
        "fruit", "fruits", "vegetable", "rice", "roti", "chapati", "dal", "curd", "yogurt",
        "banana", "apple", "orange", "milk", "buttermilk", "coconut water",
        "electrolyte", "ors", "soup", "broth", "porridge", "khichdi"
    )
    return any(term in text for term in nutrition_terms)


def _is_lab_query(text: str) -> bool:
    """Detect lab value / test result queries."""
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
    """Detect care/management/self-care queries."""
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
    """Detect cause/reason queries."""
    cause_terms = (
        "reason", "reasons", "cause", "causes", "why", "why is", "why am",
        "what causes", "what caused", "how did", "trigger", "triggers",
        "because of", "due to", "result of", "from"
    )
    return any(term in text for term in cause_terms)


def _expand_nutrition_query(text: str, active_topic: str | None) -> str:
    """Expand nutrition query with context."""
    if active_topic:
        return f"foods diet nutrition breakfast lunch dinner hydration for {active_topic}"
    return f"{text} diet nutrition food"


def _expand_lab_query(text: str, active_topic: str | None) -> str:
    """Expand lab query with context."""
    if active_topic:
        return f"{text} lab test result interpretation for {active_topic}"
    return f"{text} lab test result"


def _expand_care_query(text: str, active_topic: str | None) -> str:
    """Expand care query with context."""
    if active_topic:
        return f"{text} self care home management warning signs for {active_topic}"
    return f"{text} care management"


def _expand_cause_query(text: str, active_topic: str | None) -> str:
    """Expand cause query with context."""
    if active_topic:
        return f"{text} causes reasons triggers for {active_topic}"
    return f"{text} causes"
