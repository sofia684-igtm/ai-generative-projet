
from pathlib import Path
import pymupdf

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
pdf_path = BASE_DIR / "data" / "attention is all you need.pdf"
text_dir = BASE_DIR / "data" / "text"

# Créer le dossier text s'il n'existe pas
text_dir.mkdir(parents=True, exist_ok=True)

# Ouvrir le PDF
pdf = pymupdf.open(pdf_path)

total_pages = 0

# Parcourir les pages
for page_num, page in enumerate(pdf, start=1):

    # Extraire le texte
    text = page.get_text("text")

    # Enregistrer le texte dans un fichier
    output_path = text_dir / f"page_{page_num}.txt"
    output_path.write_text(text, encoding="utf-8")

    total_pages += 1

    print(
        f"Page {page_num} : "
        f"{len(text)} caractères extraits"
    )

pdf.close()

print(f"\nTotal : {total_pages} pages traitées")
print("Extraction du texte terminée !")
