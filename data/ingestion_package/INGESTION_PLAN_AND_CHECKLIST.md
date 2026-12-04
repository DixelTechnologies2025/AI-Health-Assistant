# Safe Test-Ingestion Plan & Validation Checklist

> **Important:** Do NOT modify production `.docx` files or `data/chroma_db/` during test ingestion.

## 1. Backup Production ChromaDB
```powershell
Copy-Item -Path "data\chroma_db" -Destination "data\chroma_db_backup_$(Get-Date -Format 'yyyyMMdd_HHmmss')" -Recurse
```

## 2. Isolated Test Ingestion
- Use a **separate test database path** (e.g., `data/chroma_db_test`) or a **separate test collection** (`health_reports_test`)—never `health_reports` in `data/chroma_db`.
- Chunk each markdown file in `data/ingestion_package/approved_docs/` using deterministic IDs (`<fileName>::<version>::<chunkIndex>`) and metadata (`fileName`, `version="v1.0-staging"`, `category`, `chunkIndex`) so re-running ingestion **upserts** instead of creating duplicate chunks.

## 3. Document Versioning & Rollback
- Tag every chunk with `version` and `ingestedAt` metadata.
- If retrieval quality decreases: point the retriever back to `health_reports` (or restore from `data/chroma_db_backup_*`) and delete `data/chroma_db_test`.

## 4. Validation Checklist (Test Before Any Production Ingestion)
- [ ] **Correct document retrieval:** Querying each category retrieves chunks from the matching `*_v1.md` file.
- [ ] **Source relevance & citation accuracy:** Returned chunks include the expected NHS/CDC/WHO/NIDDK/Mayo Clinic source attribution.
- [ ] **Updated information retrieval:** Queries for infant honey (`<12 months`), `<3 months` fever, rebound headaches, and GERD GI bleeding return the updated guidance.
- [ ] **Duplicate chunk prevention:** Re-running test ingestion leaves total chunk count unchanged.
- [ ] **Emergency guidance:** Emergency queries still trigger immediate `112 / 108` guidance.
- [ ] **Unsupported-question handling:** Out-of-scope queries do not hallucinate answers from unrelated chunks.
- [ ] **Existing knowledge preservation:** Core existing facts from `Fever_Report.docx`, `Headache_Report.docx`, `Cough_and_Cold_Report.docx`, and `Gastric_Problems_Report.docx` remain intact.
