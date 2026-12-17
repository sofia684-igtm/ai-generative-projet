from pathlib import Path
import json

from sentence_transformers import SentenceTransformer
from llama_index.core.node_parser import SentenceSplitter
from database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "tables" / "table_documents.json"

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

documents = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)

if not documents:
    raise ValueError("Aucun tableau disponible.")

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

for document in documents:

    parts = splitter.split_text(document["text"])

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
            "id": f"{document['id']}_part{index}",
            "text": part,
            "source": document["source"],
            "page": document["page"],
            "content_type": "table"
        })

if not chunks:
    raise ValueError("Aucun chunk exploitable.")

print(f"Nombre de chunks : {len(chunks)}")

embeddings = model.encode(
    [chunk["text"] for chunk in chunks],
    batch_size=8,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Dimensions :", embeddings.shape)

with get_connection() as conn:

    with conn.cursor() as cur:

        cur.execute("""
            DELETE FROM document_chunks
            WHERE content_type = 'table'
            AND source = %s;
        """, (documents[0]["source"],))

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
                VALUES (%s, %s, %s, %s, %s, %s);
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

for content_type, count in results:
    print(f"{content_type} : {count}")

