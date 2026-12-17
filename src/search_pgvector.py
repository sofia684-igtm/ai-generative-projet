from sentence_transformers import SentenceTransformer
from database import get_connection


MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

print("Chargement du modèle MiniLM...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)


def search_documents(question, top_k=3):

    # Transformer la question en embedding
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    # Recherche sémantique dans PostgreSQL
    with get_connection() as conn:

        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    id,
                    content,
                    source,
                    page,
                    content_type,
                    1 - (embedding <=> %s) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s
                LIMIT %s;
            """, (
                query_embedding,
                query_embedding,
                top_k
            ))

            rows = cur.fetchall()

    results = []

    for row in rows:

        results.append({
            "id": row[0],
            "text": row[1],
            "source": row[2],
            "page": row[3],
            "content_type": row[4],
            "similarity": float(row[5])
        })

    return results


if __name__ == "__main__":

    question = input("\nPose ta question : ")

    results = search_documents(question)

    print("\nQUESTION :", question)

    for index, result in enumerate(results, start=1):

        print(f"\n--- RESULTAT {index} ---")

        print("Source :", result["source"])
        print("Page :", result["page"])
        print("Type :", result["content_type"])
        print(f"Similarité : {result['similarity']:.4f}")
        print("Texte :")
        print(result["text"][:1000])