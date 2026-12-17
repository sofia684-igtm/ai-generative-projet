from pathlib import Path
import json
import torch

from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "images" / "images.json"

MODEL_NAME = "openai/clip-vit-base-patch32"

images = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)

if not images:
    raise ValueError("Aucune image extraite.")

print("Chargement de CLIP...")

model = CLIPModel.from_pretrained(MODEL_NAME)
processor = CLIPProcessor.from_pretrained(MODEL_NAME)

model.to("cpu")
model.eval()

print("CLIP charge avec succes.")

with get_connection() as conn:

    with conn.cursor() as cur:

        for record in images:

            image_path = BASE_DIR / record["image_path"]

            with Image.open(image_path) as img:

                image = img.convert("RGB")

                inputs = processor(
                    images=image,
                    return_tensors="pt"
                )

                with torch.inference_mode():

                    vision_output = model.vision_model(
                        pixel_values=inputs["pixel_values"]
                    )

                    features = model.visual_projection(
                        vision_output.pooler_output
                    )

                    features = torch.nn.functional.normalize(
                        features,
                        dim=-1
                    )

                embedding = (
                    features.squeeze(0)
                    .cpu()
                    .numpy()
                )

            if embedding.shape != (512,):
                raise ValueError("Dimension incorrecte.")

            cur.execute("""
                INSERT INTO document_images (
                    id,
                    image_path,
                    source,
                    page,
                    description,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (id)
                DO UPDATE SET
                    image_path = EXCLUDED.image_path,
                    source = EXCLUDED.source,
                    page = EXCLUDED.page,
                    embedding = EXCLUDED.embedding;
            """, (
                record["id"],
                record["image_path"],
                record["source"],
                record["page"],
                None,
                embedding
            ))

            print(
                f"Image indexee : {record['id']} "
                f"| Dimension : {embedding.shape}"
            )

    conn.commit()

print("\nIndexation CLIP terminee !")
print(f"Nombre d'images indexees : {len(images)}")

