from database import get_connection


def init_database():

    with get_connection() as conn:

        with conn.cursor() as cur:

            # Table des contenus textuels
            cur.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    content_type TEXT DEFAULT 'text',
                    embedding VECTOR(384) NOT NULL
                );
            """)

            # Table des images
            cur.execute("""
                CREATE TABLE IF NOT EXISTS document_images (
                    id TEXT PRIMARY KEY,
                    image_path TEXT NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    description TEXT,
                    embedding VECTOR(512) NOT NULL
                );
            """)

        conn.commit()

    print("Tables vectorielles créées avec succès !")
    print("Table 1 : document_chunks")
    print("Table 2 : document_images")


if __name__ == "__main__":
    init_database()