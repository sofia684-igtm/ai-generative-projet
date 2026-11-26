
from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
pdf_path = BASE_DIR / "data" / "attention is all you need.pdf"
tables_dir = BASE_DIR / "data" / "tables"

tables_dir.mkdir(parents=True, exist_ok=True)

pdf = pymupdf.open(pdf_path)
total_tables = 0

for page_num, page in enumerate(pdf, start=1):
    tables = page.find_tables()

    for table_num, table in enumerate(tables.tables, start=1):
        data = table.extract()

        output_path = tables_dir / f"page_{page_num}_table_{table_num}.csv"

        import csv
        with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(data)

        total_tables += 1
        print(f"Tableau extrait : {output_path.name}")

pdf.close()

print(f"\nTotal : {total_tables} tableaux extraits")
