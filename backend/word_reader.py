from docx import Document
from pathlib import Path

REPORTS_DIR = Path(__file__).parent / "ingestion" / "health-reports"

for file_path in REPORTS_DIR.glob("*.docx"):
    print("\n" + "=" * 60)
    print("FILE:", file_path.name)
    print("=" * 60)

    doc = Document(file_path)

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            print(paragraph.text)

    for table in doc.tables:
        for row in table.rows:
            print(" | ".join(cell.text for cell in row.cells))