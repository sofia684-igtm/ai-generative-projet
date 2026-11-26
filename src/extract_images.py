
from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
pdf_path = BASE_DIR / "data" / "attention is all you need.pdf"
images_dir = BASE_DIR / "data" / "images"

images_dir.mkdir(parents=True, exist_ok=True)

pdf = pymupdf.open(pdf_path)
total_images = 0

for page_num, page in enumerate(pdf, start=1):
    images = page.get_images(full=True)

    for image_num, image in enumerate(images, start=1):
        xref = image[0]
        image_data = pdf.extract_image(xref)

        extension = image_data["ext"]
        image_bytes = image_data["image"]

        image_path = images_dir / f"page_{page_num}_image_{image_num}.{extension}"
        image_path.write_bytes(image_bytes)

        total_images += 1
        print(f"Image extraite : {image_path.name}")

pdf.close()

print(f"\nTotal : {total_images} images extraites")
