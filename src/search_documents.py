
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# Chemin de la base vectorielle
BASE_DIR = Path(__file__).resolve().parent.parent
db_path = BASE_DIR / "data" / "chroma_db"

# Charger le modèle utilisé pour l'indexation
print("Chargement du modèle d'embeddings...")

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# Se connecter à ChromaDB
client = chromadb.PersistentClient(path=str(db_path))

collection = client.get_collection(
    name="maintidoc_documents"
)

print(f"Documents disponibles : {collection.count()}")

# Question de test
question = "What is the Transformer architecture?"

# Transformer la question en vecteur
query_embedding = model.encode(question).tolist()

# Rechercher les 3 passages les plus pertinents
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)

print("\nQUESTION :", question)
print("\nRESULTATS DE LA RECHERCHE :")

for i, document in enumerate(results["documents"][0]):

    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    print(f"\n--- RESULTAT {i + 1} ---")
    print(f"Source : {metadata['source']}")
    print(f"Page : {metadata['page']}")
    print(f"Distance : {distance:.4f}")
    print(f"Texte :\n{document[:800]}")
