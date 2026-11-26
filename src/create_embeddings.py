
from pathlib import Path
import json
import chromadb
from sentence_transformers import SentenceTransformer

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
chunks_path = BASE_DIR / "data" / "chunks" / "chunks.json"
db_path = BASE_DIR / "data" / "chroma_db"

# Charger les chunks
with open(chunks_path, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Nombre de chunks : {len(chunks)}")

# Charger le modèle d'embeddings
print("Chargement du modèle d'embeddings...")

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# Préparer les données
texts = [chunk["text"] for chunk in chunks]
ids = [chunk["id"] for chunk in chunks]

metadatas = [
    {
        "source": chunk["source"],
        "page": chunk["page"]
    }
    for chunk in chunks
]

# Générer les embeddings
print("Génération des embeddings...")

embeddings = model.encode(
    texts,
    show_progress_bar=True
).tolist()

# Créer la base vectorielle persistante
client = chromadb.PersistentClient(path=str(db_path))

collection = client.get_or_create_collection(
    name="maintidoc_documents",
    metadata={"hnsw:space": "cosine"}
)

# Insérer les documents
collection.upsert(
    ids=ids,
    documents=texts,
    embeddings=embeddings,
    metadatas=metadatas
)

print("\nBase vectorielle créée !")
print(f"Nombre de documents : {collection.count()}")
print(f"Emplacement : {db_path}")
