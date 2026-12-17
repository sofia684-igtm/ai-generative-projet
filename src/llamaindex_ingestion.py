from pathlib import Path
import json

from transformers import AutoTokenizer
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter


BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = BASE_DIR / "data" / "attention is all you need.pdf"

OUTPUT_DIR = BASE_DIR / "data" / "chunks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

MAX_SEQ_LENGTH = 128
CHUNK_SIZE = 120
CHUNK_OVERLAP = 16


# 1. Vérifier le PDF

if not PDF_PATH.exists():
    raise FileNotFoundError(PDF_PATH)


# 2. Charger le PDF avec LlamaIndex

print("Chargement du PDF avec LlamaIndex...")

reader = PDFReader(return_full_document=False)

documents = reader.load_data(file=PDF_PATH)

print(f"Nombre de pages : {len(documents)}")


# 3. Ajouter les métadonnées

for page_number, document in enumerate(documents, start=1):

    document.metadata = {
        "source": PDF_PATH.name,
        "page": page_number,
        "content_type": "text"
    }


# 4. Charger le tokenizer de MiniLM

print("Chargement du tokenizer MiniLM...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# 5. Configurer le chunking

splitter = SentenceSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    tokenizer=lambda text: tokenizer.encode(
        text,
        add_special_tokens=False
    )
)

print(f"Taille maximale des chunks : {CHUNK_SIZE}")
print(f"Chevauchement : {CHUNK_OVERLAP}")


# 6. Découper les documents

nodes = splitter.get_nodes_from_documents(documents)

print(f"Nombre de chunks : {len(nodes)}")


# 7. Structurer les résultats

chunks = []

for index, node in enumerate(nodes, start=1):

    token_count = len(
        tokenizer.encode(
            node.text,
            add_special_tokens=True,
            truncation=False
        )
    )

    chunks.append({
        "id": f"text_chunk_{index}",
        "text": node.text,
        "source": node.metadata["source"],
        "page": node.metadata["page"],
        "content_type": "text",
        "token_count": token_count
    })


# 8. Vérifier la taille des chunks

if not chunks:
    raise ValueError("Aucun chunk généré.")

oversized_chunks = [
    chunk for chunk in chunks
    if chunk["token_count"] > MAX_SEQ_LENGTH
]

print("\n--- Vérification des chunks ---")

print(f"Nombre total de chunks : {len(chunks)}")

print(
    "Taille minimale :",
    min(chunk["token_count"] for chunk in chunks)
)

print(
    "Taille maximale :",
    max(chunk["token_count"] for chunk in chunks)
)

print(
    "Taille moyenne :",
    round(
        sum(chunk["token_count"] for chunk in chunks)
        / len(chunks),
        2
    )
)

print(
    f"Chunks dépassant {MAX_SEQ_LENGTH} tokens : "
    f"{len(oversized_chunks)}"
)

if oversized_chunks:
    raise ValueError(
        "Certains chunks dépassent la capacité de MiniLM."
    )

print("Tous les chunks sont compatibles avec MiniLM !")


# 9. Sauvegarder les chunks

output_path = OUTPUT_DIR / "chunks_llamaindex.json"

output_path.write_text(
    json.dumps(chunks, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nExtraction terminée avec succès !")
print(f"Fichier créé : {output_path}")


# 10. Afficher un exemple

if chunks:

    print("\nExemple de chunk :")

    print(json.dumps(
        chunks[0],
        ensure_ascii=False,
        indent=2
    ))