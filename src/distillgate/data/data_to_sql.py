import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

REPO_ROOT = Path(__file__).resolve().parents[3]
INPUT_PATH = REPO_ROOT / "data" / "interim" / "chunks_embedded.jsonl"


def main() -> None:

    load_dotenv()

    # 1. Load JSON data from a file
    rows = []
    with open(INPUT_PATH, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            rows.append((c["doc_id"], c["position"], c["text"], c["embedding"]))

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE chunks RESTART IDENTITY")
            cur.executemany(
                "INSERT INTO chunks (doc_id, position, text, embedding) VALUES (%s, %s, %s, %s)",
                rows,
            )


if __name__ == "__main__":
    main()
