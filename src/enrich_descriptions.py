from pathlib import Path
from collections import Counter
import json
import re
import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = BASE_DIR / "data" / "attention is all you need.pdf"

INPUT_PATH = BASE_DIR / "data" / "images" / "descriptions.json"

OUTPUT_PATH = BASE_DIR / "data" / "images" / "descriptions_enriched.json"

records = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


def has_repetition(text):

    words = text.lower().split()

    trigrams = [
        tuple(words[i:i+3])
        for i in range(len(words)-2)
    ]

    counts = Counter(trigrams)

    return any(count >= 2 for count in counts.values())


def extract_captions(page):

    captions = []

    for block in page.get_text("blocks"):

        text = clean_text(block[4])

        if re.match(
            r"^(Figure|Fig\.?|Table)\s+\d+",
            text,
            re.IGNORECASE
        ):
            captions.append(text)

    return captions


enriched = []

with pymupdf.open(PDF_PATH) as pdf:

    for record in records:

        page = pdf[record["page"] - 1]

        captions = extract_captions(page)

        raw_description = clean_text(
            record["description"]
        )

        repetitive = has_repetition(raw_description)

        parts = []

        if captions:
            parts.append(
                "Document captions on the same page: "
                + " | ".join(captions)
            )

        if not repetitive and raw_description:
            parts.append(
                "Unverified automatic visual description: "
                + raw_description
            )

        if not parts:
            parts.append(
                f"Visual element on page {record['page']}. "
                "Reliable description unavailable."
            )

        description = "\n".join(parts)

        enriched.append({
            **record,
            "raw_description": raw_description,
            "description": description,
            "page_captions": captions,
            "repetition_detected": repetitive,
            "description_verified": False
        })

        print(f"\nImage : {record['id']}")
        print(f"Page : {record['page']}")
        print(f"Repetition : {repetitive}")
        print(f"Description : {description}")


OUTPUT_PATH.write_text(
    json.dumps(
        enriched,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\nEnrichissement termine !")
print(f"Descriptions traitees : {len(enriched)}")

