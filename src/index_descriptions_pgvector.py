from pathlib import Path
import json

from sentence_transformers import SentenceTransformer
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "images" / "descriptions_enriched.json"
)

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

records = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)

if not records:
    raise ValueError("Aucune description disponible.")

print("Chargement de MiniLM...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

splitter = SentenceSplitter(
    chunk_size=120,
    chunk_overlap=16,
    tokenizer=lambda text: model.tokenizer.encode(
        text,
        add_special_tokens=False
    )
)

chunks = []
image_updates = []

for record in records:

    captions = record.get("page_captions", [])

    if captions:
        description = (
            "Document captions on the same page: "
            + " | ".join(captions)
        )
    else:
        description = (
            f"Visual element on page {record['page']}. "
            "Reliable description unavailable."
        )

    image_updates.append({
        "id": record["id"],
        "description": description
    })

    # Do not index unsupported visual descriptions
    if not captions:
        print(f"Description ignoree : {record['id']}")
        continue

    document = Document(
        id_=f"description_{record['id']}",
        text=description,
        metadata={
            "source": record["source"],
            "page": record["page"],
            "content_type": "image_description",
            "image_id": record["id"]
        }
    )

    parts = splitter.split_text(document.text)

    for index, part in enumerate(parts, start=1):

        token_count = len(
            model.tokenizer.encode(
                part,
                add_special_tokens=True,
                truncation=False
            )
        )

        if token_count > model.max_seq_length:
            raise ValueError("Chunk trop long.")

        chunks.append({
            "id": f"{document.id_}_part{index}",
            "text": part,
            **document.metadata
        })

print(f"Descriptions exploitables : {len(chunks)}")

embeddings = model.encode(
    [chunk["text"] for chunk in chunks],
    normalize_embeddings=True,
    batch_size=8,
    show_progress_bar=True
) if chunks else []

with get_connection() as conn:

    with conn.cursor() as cur:

        for record in image_updates:

            cur.execute("""
                UPDATE document_images
                SET description = %s
                WHERE id = %s;
            """, (
                record["description"],
                record["id"]
            ))

            if cur.rowcount != 1:
                raise ValueError(
                    f"Image absente : {record['id']}"
                )

        for source in {r["source"] for r in records}:

            cur.execute("""
                DELETE FROM document_chunks
                WHERE content_type = 'image_description'
                AND source = %s;
            """, (source,))

        for chunk, embedding in zip(chunks, embeddings):

            cur.execute("""
                INSERT INTO document_chunks (
                    id,
                    content,
                    source,
                    page,
                    content_type,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (id)
                DO UPDATE SET
                    content = EXCLUDED.content,
                    source = EXCLUDED.source,
                    page = EXCLUDED.page,
                    content_type = EXCLUDED.content_type,
                    embedding = EXCLUDED.embedding;
            """, (
                chunk["id"],
                chunk["text"],
                chunk["source"],
                chunk["page"],
                chunk["content_type"],
                embedding
            ))

        cur.execute("""
            SELECT content_type, COUNT(*)
            FROM document_chunks
            GROUP BY content_type;
        """)

        results = cur.fetchall()

    conn.commit()

print("\nIndexation terminee !")
print(f"Images mises a jour : {len(image_updates)}")
print(f"Chunks de descriptions : {len(chunks)}")

print("\nContenu de PGVector :")

for content_type, count in results:
    print(f"{content_type} : {count}")

