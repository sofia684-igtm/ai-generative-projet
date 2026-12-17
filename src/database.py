import os
import psycopg
from pgvector.psycopg import register_vector


def get_connection():
    conn = psycopg.connect(
        host="localhost",
        port=5433,
        dbname="maintidoc",
        user="maintidoc",
        password=os.environ["MAINTIDOC_DB_PASSWORD"]
    )

    register_vector(conn)

    return conn


if __name__ == "__main__":
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database();")
            print("Base de données :", cur.fetchone()[0])

            cur.execute("""
                SELECT extversion
                FROM pg_extension
                WHERE extname = 'vector';
            """)

            print("Version PGVector :", cur.fetchone()[0])

    print("Connexion réussie !")