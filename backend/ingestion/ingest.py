# ingest.py - Expandable document ingestion CLI for ChromaDB (PDF/DOCX, duplicate detection, updates & removal).
# Usage:
#   python -m backend.ingestion.ingest "backend\ingestion\health-reports\Fever_Report.docx" --department health --doc-type fever --year 2026

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re

from backend import config, store
from backend.chat.disease_registry import DISEASE_CATEGORIES
from backend.ingestion.chunker import split_into_chunks
from backend.ingestion.embedder import embed_texts
from backend.ingestion.extract import extract_document


def make_document_id(file_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "-", file_name.lower())


def compute_file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def remove_document_by_filename(file_name: str) -> int:
    document_id = make_document_id(file_name)
    removed = store.delete_document(document_id)
    print(f"Removed {removed} chunks for '{file_name}' (id: {document_id}).")
    return removed


def ingest_file(
    path: str,
    department: str,
    doc_type: str,
    year: int | None = None,
    force: bool = False,
) -> int:
    normalized_type = doc_type.strip().lower()
    if normalized_type in DISEASE_CATEGORIES and not DISEASE_CATEGORIES[normalized_type].active:
        print(
            f"Note: Category '{normalized_type}' is currently marked inactive in disease_registry.py. "
            "Chunks will be stored safely and ignored in chat until activated."
        )

    content_hash = compute_file_hash(path)
    if not force:
        existing = store.document_hash_exists(content_hash)
        if existing:
            print(f"Skipped duplicate document: '{Path(path).name}' matches already indexed '{existing}'. Use --force to re-index.")
            return 0

    extractor = "local extractor (pypdf/docx)" if config.USE_LOCAL else "Document Intelligence"
    print(f"1) Extracting {path} with {extractor}...")
    pages = extract_document(path)
    if not pages:
        print("   No text found - nothing to ingest.")
        return 0
    title = pages[0].metadata["title"]
    print(f"   {len(pages)} pages with text. Title: {title}")

    print("2) Splitting into chunks of max 1800 chars with 200 overlap...")
    chunks = split_into_chunks(pages)
    print(f"   {len(chunks)} chunks.")

    print("3) Creating embeddings...")
    vectors = embed_texts([f"{title}\n{chunk.page_content}" for chunk in chunks])

    print("4) Saving embeddings + metadata + text to ChromaDB...")
    file_name = chunks[0].metadata["fileName"]
    document_id = make_document_id(file_name)
    removed = store.delete_document(document_id)
    if removed:
        print(f"   Updated existing document: removed {removed} old chunks.")

    now = datetime.now(timezone.utc).isoformat()
    items = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        metadata = {
            "fileName": file_name,
            "title": title,
            "department": department.lower(),
            "docType": normalized_type,
            "page": chunk.metadata["page"],
            "chunkIndex": index,
            "imageCaptions": chunk.metadata.get("imageCaptions", []),
            "ingestedAt": now,
            "contentHash": content_hash,
        }
        if year is not None:
            metadata["year"] = year

        items.append(
            {
                "id": f"{document_id}-{index:04d}",
                "documentId": document_id,
                "text": chunk.page_content,
                "embedding": vector,
                "metadata": metadata,
            }
        )

    store.upsert_chunks(items)
    print(f"Done: {len(chunks)} chunks stored for '{file_name}' under category '{normalized_type}'.")
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest, update, or remove a health report in ChromaDB.")
    parser.add_argument("path", help="Path to a PDF / DOCX file (or filename when using --delete)")
    parser.add_argument("--department", default="health", help="e.g. health, general")
    parser.add_argument("--doc-type", default="report", help="e.g. fever, diabetes, headache, skin, or future category")
    parser.add_argument("--year", type=int, default=None, help="Year of the document, e.g. 2026")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if identical content hash exists")
    parser.add_argument("--delete", action="store_true", help="Remove all indexed chunks for the given filename")
    args = parser.parse_args()

    if args.delete:
        remove_document_by_filename(Path(args.path).name)
    else:
        ingest_file(args.path, args.department, args.doc_type, args.year, force=args.force)
