from pathlib import Path
import json
import fitz
from llama_index.core import Document

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "data" / "attention is all you need.pdf"
OUTPUT_DIR = BASE_DIR / "data" / "tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tables = []
documents = []

print("Extraction des tableaux...")

with fitz.open(PDF_PATH) as pdf:

    for page_number, page in enumerate(pdf, start=1):

        detected = page.find_tables()

        if not detected.tables:
            detected = page.find_tables(strategy="text")

        for index, table in enumerate(detected.tables, start=1):

            df = table.to_pandas().fillna("")

            if df.empty:
                continue

            table_id = f"table_p{page_number}_{index}"
            csv_path = OUTPUT_DIR / f"{table_id}.csv"

            df.to_csv(csv_path, index=False, encoding="utf-8")

            columns = [str(c) for c in df.columns]
            rows = df.astype(str).values.tolist()

            tables.append({
                "id": table_id,
                "source": PDF_PATH.name,
                "page": page_number,
                "content_type": "table",
                "csv_path": str(csv_path.relative_to(BASE_DIR)),
                "columns": columns,
                "rows": rows
            })

            for row_index, row in enumerate(rows, start=1):

                text = " | ".join(
                    f"{column}: {value}"
                    for column, value in zip(columns, row)
                    if value.strip()
                )

                if not text:
                    continue

                document = Document(
                    id_=f"{table_id}_row{row_index}",
                    text=text,
                    metadata={
                        "source": PDF_PATH.name,
                        "page": page_number,
                        "content_type": "table",
                        "table_id": table_id
                    }
                )

                documents.append(document)

            print(f"Tableau : {table_id} | Lignes : {len(df)}")

(OUTPUT_DIR / "tables.json").write_text(
    json.dumps(tables, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

records = [
    {
        "id": doc.id_,
        "text": doc.text,
        **doc.metadata
    }
    for doc in documents
]

(OUTPUT_DIR / "table_documents.json").write_text(
    json.dumps(records, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("Extraction terminee !")
print(f"Nombre de tableaux detectes : {len(tables)}")
print(f"Documents LlamaIndex : {len(documents)}")
