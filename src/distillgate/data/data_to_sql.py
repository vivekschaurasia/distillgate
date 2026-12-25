import json

import psycopg
from pgvector.psycopg import register_vector

from distillgate.config import get_settings


def main() -> None:
    settings = get_settings()

    # 1. Load JSON data from a file
    rows = []
    with open(settings.paths.chunks_embedded, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            rows.append((c["doc_id"], c["position"], c["text"], c["embedding"]))

    with psycopg.connect(settings.require_database_url()) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE chunks RESTART IDENTITY")
            cur.executemany(
                "INSERT INTO chunks (doc_id, position, text, embedding) VALUES (%s, %s, %s, %s)",
                rows,
            )


if __name__ == "__main__":
    main()
