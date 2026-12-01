
import json
from pathlib import Path

from backend import config
from backend.store.chroma_store import upsert_chunks, collection


# Read existing JSON records
source = Path(config.LOCAL_STORE_PATH)

if not source.exists():
    raise FileNotFoundError(f"Backup file not found: {source}")

with source.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Source chunks:", len(chunks))

# Validate records before migration
for index, item in enumerate(chunks):
    required = ["id", "documentId", "text", "metadata", "embedding"]

    for key in required:
        if key not in item:
            raise ValueError(
                f"Chunk {index} is missing field: {key}"
            )

    if len(item["embedding"]) != 768:
        raise ValueError(
            f"Chunk {index} has an incorrect embedding dimension"
        )

# Insert existing embeddings into ChromaDB
upsert_chunks(chunks)

# Verify migration
total = collection.count()

print("ChromaDB records:", total)

if total >= len(chunks):
    print("Migration completed successfully!")
else:
    print("Migration verification failed. Please check the records.")
