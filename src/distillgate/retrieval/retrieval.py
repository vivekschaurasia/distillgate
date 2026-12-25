"""Find the chunks closest to a question.

uv run python -m distillgate.retrieval.retrieval "can you ship to a PO box?"
uv run python -m distillgate.retrieval.retrieval "my card was declined" -k 5

The embedding model and the default k come from configs/retrieval.yaml.
"""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache

import psycopg
import torch
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from distillgate.config import get_settings


@dataclass
class Hit:
    """One search result."""

    rank: int
    doc_id: str
    position: int
    title: str
    text: str
    distance: float


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the model once, then reuse it forever.

    Loading takes 2-4 seconds. The lru_cache decorator means this function
    body only ever runs once -- every later call gets the same object back.
    Without it, every search would pay 2-4 seconds.
    """
    # TODO: pick "cuda" if torch.cuda.is_available() else "cpu"
    # TODO: return SentenceTransformer(MODEL_NAME, device=device)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(get_settings().retrieval.embedding_model, device=str(device))


@lru_cache(maxsize=1)
def get_titles() -> dict[str, str]:
    """Build {"doc_0007": "Returns: opened items"} by reading docs.jsonl once.

    The chunks table only stores doc_id. Without this lookup, a citation
    reads "doc_0007", which tells a human nothing.
    """
    # TODO: read DOCS_PATH line by line, json.loads each one,
    #       build {record["id"]: record["title"]}

    titles = {}

    with open(get_settings().paths.raw_docs, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            titles[record["id"]] = record["title"]

    return titles


def embed_query(query: str):
    """Turn the question into the same kind of number-list as the chunks."""
    # gte-base is symmetric, so the question goes in plain -- no prefix.
    # TODO: get_model().encode([query], normalize_embeddings=True,
    #                          convert_to_numpy=True)[0]

    model = get_model()
    converted_querry = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    #                                    OR
    # converted_querry = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)

    return converted_querry


SEARCH_SQL = """
    SELECT doc_id, position, text, embedding <=> %s AS distance
    FROM chunks
    ORDER BY distance
    LIMIT %s
"""


def retrieve(query: str, k: int | None = None) -> list[Hit]:
    """Return the k chunks whose numbers are closest to the question.

    k falls back to retrieval.top_k from the config when not given.
    """
    settings = get_settings()
    if k is None:
        k = settings.retrieval.top_k

    vec = embed_query(query)
    titles = get_titles()

    with psycopg.connect(settings.require_database_url()) as conn:
        register_vector(conn)  # lets psycopg send the numpy array as a vector
        with conn.cursor() as cur:
            cur.execute(SEARCH_SQL, (vec, k))
            rows = cur.fetchall()

    # Each row is (doc_id, position, text, distance), already sorted closest first.
    # TODO: turn them into Hit objects, numbering rank from 1.
    #       Use titles.get(doc_id, doc_id) so a missing title falls back safely.

    hits = []
    for rank, (doc_id, position, text, distance) in enumerate(rows, start=1):
        hit = Hit(
            rank=rank,
            doc_id=doc_id,
            position=position,
            title=titles.get(doc_id) or doc_id,
            text=text,
            distance=distance,
        )
        hits.append(hit)
    return hits


def main() -> None:
    # TODO: argparse -- one positional "query", plus "-k" / "--top-k", int, default 10
    # TODO: call retrieve(), then for each hit print:
    #       rank, distance to 3 decimals, "doc_id:position", title,
    #       and the first ~100 characters of text

    parser = argparse.ArgumentParser(description="Find the chunks closest to a question.")

    parser.add_argument("query", type=str)

    parser.add_argument(
        "-k", "--top-k", type=int, default=None, help="default: retrieval.top_k from the config"
    )

    args = parser.parse_args()

    hits = retrieve(args.query, k=args.top_k)

    for hit in hits:
        print(
            f"{hit.rank}. Distance: {hit.distance:.3f} | {hit.doc_id}:{hit.position} | {hit.title}"
        )
        print(f"   {hit.text[:100]}")


if __name__ == "__main__":
    main()
