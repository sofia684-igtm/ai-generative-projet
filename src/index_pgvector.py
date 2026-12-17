from pathlib import Path
import json

from sentence_transformers import SentenceTransformer
from database import get_connection


BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_PATH = (
    BASE_DIR / "data" / "chunks" / "chunks_llamaindex.json"
)

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


# 1. Charger les chunks

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Nombre de chunks : {len(chunks)}")

if not chunks:
    raise ValueError("Aucun chunk disponible.")


# 2. Charger le modèle d'embeddings

print("Chargement du modèle MiniLM...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)


# 3. Préparer les textes

texts = [chunk["text"] for chunk in chunks]


# 4. Générer les embeddings

print("Génération des embeddings...")

embeddings = model.encode(
    texts,
    batch_size=8,
    show_progress_bar=True,
    normalize_embeddings=True
)

print(f"Dimensions des embeddings : {embeddings.shape}")

if embeddings.shape[1] != 384:
    raise ValueError("Dimensions incompatibles avec PGVector.")


# 5. Insérer les embeddings dans PostgreSQL

print("Insertion dans PGVector...")

with get_connection() as conn:

    with conn.cursor() as cur:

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
            SELECT COUNT(*)
            FROM document_chunks;
        """)

        total = cur.fetchone()[0]

    conn.commit()


print("\nIndexation terminée avec succès !")
print(f"Chunks stockés dans PostgreSQL : {total}")