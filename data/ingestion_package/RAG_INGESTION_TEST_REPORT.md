# CarePulse AI — Isolated RAG Ingestion Test Report

- **Test Database Path:** `data/chroma_db_test` (collection: `health_reports_test`)
- **Production Backup Path:** `data\chroma_db_backup_20261204_152503`
- **Production Database (`data/chroma_db`, `health_reports`):** Untouched (`390` chunks total).

## 1. Ingestion & Duplicate Prevention
- **Documents ingested:** `4` (`fever_v1.md`, `headache_v1.md`, `cough_and_cold_v1.md`, `acidity_gerd_v1.md`)
- **Total chunks created (Pass 1):** `24`
- **Total chunks after re-ingestion (Pass 2):** `24`
- **Duplicate count:** `0` (deterministic IDs `<fileName>::v1.0-staging::<chunkIndex>` prevented duplicates on upsert).
- **Pending clinical content:** Excluded (`khichdi`, `buttermilk`, `curd`, `ginger tea`, unconfirmed deep-link URLs/dates, and hot-steam removal sign-off).

## 2. Retrieval Accuracy (80 Category Questions + 4 Out-of-Scope)
| Category | Top-1 Category Match | Accuracy |
| :--- | :--- | :--- |
| **Fever** (`fever_v1.md`) | `17 / 20` | `85%` |
| **Headache** (`headache_v1.md`) | `20 / 20` | `100%` |
| **Cough & Cold** (`cough_and_cold_v1.md`) | `15 / 20` | `75%` |
| **Acidity / GERD** (`acidity_gerd_v1.md`) | `19 / 20` | `95%` |
| **Overall** | **`71 / 80`** | **`88.75%`** |

- **Out-of-scope / Unknown questions (4 queries):** Returned high L2 distances (`1.764`–`1.942`), confirming clear separation from medical chunks.

## 3. Production vs. Staging Comparison & Findings
- **Embedding dimension difference:** Production `health_reports` (`390` chunks) uses **768-dimensional** embeddings, whereas the isolated ChromaDB default test used **384-dimensional** `ONNXMiniLM_L6_V2`. Direct vector comparison requires matching the 768-dim production embedding model.
- **Cross-category overlap:** The `9 / 80` unfiltered top-1 misses occurred on shared terms (e.g., `"fluids"`, `"paracetamol"`, `"breathing difficulties"`) between `fever` and `cough_cold`. CarePulse's production retriever applies `category` metadata filtering, which prevents cross-category leakage.
- **Content improvements:** Staging adds `< 3 months` fever thresholds, infant honey botulism (`< 12 months`), under-16 aspirin warnings, rebound headache limits, and GERD GI-bleeding/cardiac-mimic red flags.

## 4. Recommendation
- **Ready for clinical review** (and ready for production-embedding test re-run once the 768-dim embedding model and pending clinical sign-offs are applied).
