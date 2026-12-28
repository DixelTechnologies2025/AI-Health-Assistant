
import asyncio
import logging
import re

logger = logging.getLogger(__name__)

TOPIC_ALIASES = {
    "cold_cough": "cough_cold",
    "stomach": "gastric",
    "eye": "eye_problems",
    "eye_problem": "eye_problems",
    "skin_allergy": "skin",
}


def retrieve_health_context(
    question: str,
    topic: str | None = None,
    max_chars: int = 2400,
) -> str:

    if not question or not question.strip():
        return ""

    if not topic:
        return ""

    topic = TOPIC_ALIASES.get(topic, topic)
    from backend.chat.disease_registry import get_active_doc_types
    if topic not in get_active_doc_types():
        return ""

    try:
        from backend.chat.semantic_search import retriever

        # Anchor abbreviated follow-ups without giving the category extra weight in ranking.
        anchors = {
            "skin": "rash itching avoid irritants cool compress",
            "eye_problems": "eye irritation avoid rubbing clean compress",
            "headache": "mild headache rest quiet hydration",
            "fever": "fever rest fluids temperature",
            "gastric": "indigestion meals relief",
            "cough_cold": "cough cold rest fluids",
        }
        query = topic.replace("_", " ") + " " + question
        if re.search(r"\b(?:home|remedies|relief)\b", question, re.I):
            query += " " + anchors.get(topic, "")
        documents = retriever.search_by_category(
            query=query,
            doc_type=topic,
            k=64,
        )

        chunks = []
        seen = set()

        for document in documents or []:
            metadata = getattr(document, "metadata", {}) or {}

            category = (
                metadata.get("docType")
                or metadata.get("doc_type")
            )

            if category != topic:
                continue

            content = (
                getattr(document, "page_content", "") or ""
            ).strip()

            if not content or content in seen:
                continue

            seen.add(content)
            chunks.append(content)

        return rank_context(question, chunks, max_chars, topic=topic)

    except Exception:
        logger.warning("Shared health document retrieval failed.")
        return ""


async def retrieve_health_context_async(
    question: str,
    topic: str | None = None,
) -> str:

    return await asyncio.to_thread(
        retrieve_health_context,
        question,
        topic,
    )


def rank_context(question, chunks, max_chars=2400, *, topic=None):
    """Rank complete sentences, suppress duplicates and avoid partial tails."""
    stop = set("what are is the of a an can i my should do how to for in and or it be does with about".split())
    def terms(text):
        return {w[:-1] if w.endswith("s") and not w.endswith(("ss", "is", "us")) else w for w in re.findall(r"[a-z]+", text.lower()) if w not in stop}
    q = terms(question)
    concepts = {
        "symptom": "thirst urination fatigue hunger blurred signs symptom",
        "complication": "kidney nerve heart stroke eye damage complication wound",
        "cause": "insulin resistance autoimmune cause risk genetic",
        "manage": "management treatment monitoring exercise medication followup manage",
        "food": "food diet meal vegetable protein rice fruit breakfast eat",
    }
    expanded = set(q)
    for key, words in concepts.items():
        if key in q or (key == "manage" and q & {"managed", "management"}) or (key == "food" and q & {"eat", "breakfast", "rice", "fruit"}):
            expanded.update(terms(words))
    focus = set()
    if q & {"warning", "urgent", "danger", "emergency"}:
        focus = terms("emergency urgent immediately seek warning serious severe blood")
    elif q & {"remedie", "remedy", "home", "relief"}:
        focus = terms("gently rest drink gentle fluids compress avoid hydration relief small meals")
    elif q & {"exercise", "sport", "workout"}:
        focus = terms("exercise strenuous activity")
    elif q & {"cause", "why"}:
        focus = terms("caused causes triggers due infection irritation")
    expanded.update(focus)
    care_terms = {
        "skin": r"avoid scratching|cool compress|fragrance.free|mild soap|moisturi[sz]",
        "eye_problems": r"avoid rubbing|clean compress|screen breaks?|closed eyelids",
        "fever": r"while feverish|light clothing|rest and|sip (?:water|fluids)",
        "headache": r"quiet room|dim room|regular sleep|screen breaks?|cold compress",
        "gastric": r"small(?:er)? meals|upright|avoid lying|trigger foods",
        "cough_cold": r"warm fluids|salt.water|drink plenty|humidifier",
    }
    ranked = []
    for chunk in chunks:
        for paragraph in re.split(r"\n+", chunk):
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph.strip()):
                if not sentence or not re.search(r"[.!?]$", sentence):
                    continue
                if re.search(r"\b(?:prevalence|incidence|chapter|table of contents|rag_chunk_id)\b", sentence, re.I):
                    continue
                words = terms(sentence)
                score = (3 * len(q & words) + len(expanded & words)) / max(1, len(words)) ** .35
                if q & {"remedie", "remedy", "home", "relief"}:
                    if topic in care_terms and re.search(care_terms[topic], sentence, re.I):
                        score += 12
                    if re.search(r"\b(?:cool compress|rest|drink|avoid rubbing|wash|stay upright|avoid scratching|clean cloth|moisturiz\w*)\b", sentence, re.I):
                        score += 5
                if "warning" in q and re.search(r"\b(?:call|urgent|emergency|immediate)\b", sentence, re.I):
                    score += 5
                    if re.search(r"\b(?:breathing|blisters?|confusion|swelling|bleeding|sudden|vision loss|fainting)\b", sentence, re.I):
                        score += 8
                if focus & words:
                    score += 2 * len(focus & words)
                if score:
                    ranked.append((score, sentence, words))
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected, seen = [], []
    for _, sentence, words in ranked:
        if any(len(words & old) / max(1, len(words | old)) >= .8 for old in seen):
            continue
        if len("\n\n".join(selected + [sentence])) > max_chars:
            continue
        selected.append(sentence)
        seen.append(words)
    return "\n\n".join(selected)
