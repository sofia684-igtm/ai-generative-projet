
from pathlib import Path
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
text_dir = BASE_DIR / "data" / "text"
chunks_dir = BASE_DIR / "data" / "chunks"

chunks_dir.mkdir(parents=True, exist_ok=True)

# Découpage en chunks de 512 tokens
# avec un chevauchement de 16 tokens
splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=512,
    chunk_overlap=16
)

all_chunks = []

for text_file in sorted(
    text_dir.glob("page_*.txt"),
    key=lambda p: int(p.stem.split("_")[1])
):
    text = text_file.read_text(encoding="utf-8")
    page_number = int(text_file.stem.split("_")[1])

    chunks = splitter.split_text(text)

    for index, chunk in enumerate(chunks, start=1):
        all_chunks.append({
            "id": f"page_{page_number}_chunk_{index}",
            "source": "attention is all you need.pdf",
            "page": page_number,
            "text": chunk
        })

    print(f"Page {page_number} : {len(chunks)} chunks")

output_path = chunks_dir / "chunks.json"

output_path.write_text(
    json.dumps(all_chunks, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(f"\nTotal : {len(all_chunks)} chunks")
print(f"Fichier créé : {output_path}")
