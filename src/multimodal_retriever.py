import torch

from functools import lru_cache
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor
from database import get_connection

TEXT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CLIP_MODEL = "openai/clip-vit-base-patch32"


@lru_cache(maxsize=1)
def load_text_model():

    print("Chargement de MiniLM...")

    return SentenceTransformer(
        TEXT_MODEL,
        device="cpu"
    )


@lru_cache(maxsize=1)
def load_clip_model():

    print("Chargement de CLIP...")

    model = CLIPModel.from_pretrained(CLIP_MODEL)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)

    model.to("cpu")
    model.eval()

    return model, processor


def search_text(question, content_type="text", top_k=3):

    model = load_text_model()

    embedding = model.encode(
        question,
        normalize_embeddings=True
    )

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
                WHERE content_type = %s
                ORDER BY embedding <=> %s
                LIMIT %s;
            """, (
                embedding,
                content_type,
                embedding,
                top_k
            ))

            rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "text": row[1],
            "source": row[2],
            "page": row[3],
            "content_type": row[4],
            "similarity": float(row[5])
        }
        for row in rows
    ]


def search_images(question, top_k=2):

    model, processor = load_clip_model()

    inputs = processor(
        text=[question],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    )

    with torch.inference_mode():

        output = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        features = model.text_projection(
            output.pooler_output
        )

        features = torch.nn.functional.normalize(
            features,
            dim=-1
        )

        embedding = features.squeeze(0).cpu().numpy()

    with get_connection() as conn:

        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    id,
                    image_path,
                    source,
                    page,
                    description,
                    1 - (embedding <=> %s) AS similarity
                FROM document_images
                ORDER BY embedding <=> %s
                LIMIT %s;
            """, (
                embedding,
                embedding,
                top_k
            ))

            rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "image_path": row[1],
            "source": row[2],
            "page": row[3],
            "description": row[4],
            "similarity": float(row[5]),
            "content_type": "image"
        }
        for row in rows
    ]


def retrieve_multimodal(question):

    return {
        "question": question,

        "texts": search_text(
            question,
            content_type="text",
            top_k=3
        ),

        "tables": search_text(
            question,
            content_type="table",
            top_k=2
        ),

        "descriptions": search_text(
            question,
            content_type="image_description",
            top_k=2
        ),

        "images": search_images(
            question,
            top_k=2
        )
    }


if __name__ == "__main__":

    while True:

        question = input("\nPose ta question (exit pour quitter) : ")

        if question.lower().strip() == "exit":
            break

        if not question.strip():
            continue

        results = retrieve_multimodal(question)

        for category in [
            "texts",
            "tables",
            "descriptions",
            "images"
        ]:

            print(f"\n===== {category.upper()} =====")

            for result in results[category]:

                print(f"\nID : {result['id']}")
                print(f"Source : {result['source']}")
                print(f"Page : {result['page']}")
                print(f"Similarite : {result['similarity']:.4f}")

                if "text" in result:
                    print(result["text"])

                if "description" in result:
                    print(result["description"])

                if "image_path" in result:
                    print(f"Image : {result['image_path']}")

