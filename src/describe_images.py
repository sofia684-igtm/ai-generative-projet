from pathlib import Path
import json
import torch

from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "images" / "images.json"
OUTPUT_PATH = BASE_DIR / "data" / "images" / "descriptions.json"

MODEL_NAME = "Salesforce/blip-image-captioning-base"

images = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)

if not images:
    raise ValueError("Aucune image disponible.")

print("Chargement de BLIP...")

processor = BlipProcessor.from_pretrained(MODEL_NAME)

model = BlipForConditionalGeneration.from_pretrained(
    MODEL_NAME
)

model.to("cpu")
model.eval()

print("BLIP charge avec succes !")

descriptions = []

for record in images:

    image_path = BASE_DIR / record["image_path"]

    with Image.open(image_path) as img:

        image = img.convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        with torch.inference_mode():

            output = model.generate(
                **inputs,
                max_new_tokens=60,
                num_beams=3
            )

        description = processor.decode(
            output[0],
            skip_special_tokens=True
        )

    descriptions.append({
        **record,
        "description": description,
        "description_model": MODEL_NAME
    })

    print(f"\nImage : {record['id']}")
    print(f"Page : {record['page']}")
    print(f"Description : {description}")


OUTPUT_PATH.write_text(
    json.dumps(
        descriptions,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\nGeneration terminee !")
print(f"Descriptions generees : {len(descriptions)}")
print(f"Fichier : {OUTPUT_PATH}")

