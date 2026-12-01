# documents.py - Document conversion utilities

from langchain_core.documents import Document


def to_document(item: dict, source: str = "semantic", score: float | None = None) -> Document:
    """Convert store item to LangChain Document."""
    metadata = item.get("metadata", {})
    
    doc_metadata = {
        "fileName": metadata.get("fileName"),
        "page": metadata.get("page"),
        "chunkIndex": metadata.get("chunkIndex"),
        "docType": metadata.get("docType"),
        "department": metadata.get("department"),
        "year": metadata.get("year"),
        "contentHash": metadata.get("contentHash"),
        "documentId": metadata.get("documentId"),
        "source": source,
    }
    
    if score is not None:
        doc_metadata["score"] = score
    
    # Remove None values
    doc_metadata = {k: v for k, v in doc_metadata.items() if v is not None}
    
    return Document(
        page_content=item.get("text", ""),
        metadata=doc_metadata
    )