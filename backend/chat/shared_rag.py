
import asyncio
import logging

logger = logging.getLogger(__name__)

TOPIC_ALIASES = {
    "cold_cough": "cough_cold",
    "stomach": "gastric",
    "eye": "eye_problems",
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

    try:
        from backend.chat.semantic_search import retriever

        documents = retriever.search_by_category(
            query=question,
            doc_type=topic,
            k=4,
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

        return "\n\n".join(chunks)[:max_chars]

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
