from pathlib import Path
import json
import pymupdf
from llama_index.core.schema import ImageDocument

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "data" / "attention is all you need.pdf"
OUTPUT_DIR = BASE_DIR / "data" / "images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

images = []

def register_image(image_id, image_path, page, kind):

    document = ImageDocument(
        id_=image_id,
        image_path=str(image_path),
        metadata={
            "source": PDF_PATH.name,
            "page": page,
            "content_type": "image",
            "image_kind": kind
        }
    )

    images.append({
        "id": document.id_,
        "image_path": str(image_path.relative_to(BASE_DIR)),
        **document.metadata
    })

    print(f"Image extraite : {image_path.name}")


with pymupdf.open(PDF_PATH) as pdf:

    for page_number, page in enumerate(pdf, start=1):

        seen = set()

        # 1. Images matricielles

        for index, image in enumerate(
            page.get_images(full=True), start=1
        ):

            xref = image[0]

            if xref in seen:
                continue

            seen.add(xref)

            extracted = pdf.extract_image(xref)

            if not extracted:
                continue

            if extracted["width"] < 100:
                continue

            if extracted["height"] < 100:
                continue

            image_id = f"image_p{page_number}_{index}"

            extension = extracted["ext"]

            image_path = OUTPUT_DIR / f"{image_id}.{extension}"

            image_path.write_bytes(extracted["image"])

            register_image(
                image_id,
                image_path,
                page_number,
                "raster"
            )

        # 2. Zones de dessins vectoriels

        for index, rect in enumerate(
            page.cluster_drawings(), start=1
        ):

            if rect.width < 100 or rect.height < 100:
                continue

            rect = pymupdf.Rect(
                rect.x0 - 10,
                rect.y0 - 10,
                rect.x1 + 10,
                rect.y1 + 10
            ) & page.rect

            image_id = f"diagram_p{page_number}_{index}"

            image_path = OUTPUT_DIR / f"{image_id}.png"

            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2),
                clip=rect,
                alpha=False
            )

            pixmap.save(str(image_path))

            register_image(
                image_id,
                image_path,
                page_number,
                "vector"
            )


(OUTPUT_DIR / "images.json").write_text(
    json.dumps(images, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nExtraction terminee !")
print(f"Nombre total d'images : {len(images)}")

