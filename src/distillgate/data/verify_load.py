import psycopg
from pgvector.psycopg import register_vector

from distillgate.config import get_settings


def main() -> None:
    with psycopg.connect(get_settings().require_database_url()) as conn:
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
