import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector


def main() -> None:

    load_dotenv()

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)  # must come after connect, before any vector I/O
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM chunks")
            print(cur.fetchone())
            cur.execute("SELECT count(*) FROM chunks WHERE embedding IS NULL;")
            print(cur.fetchone())
            cur.execute("SELECT vector_dims(embedding) FROM chunks LIMIT 1;")
            print(cur.fetchone())
            cur.execute(
                "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('english','refund');"
            )
            print(cur.fetchone())


if __name__ == "__main__":
    main()
