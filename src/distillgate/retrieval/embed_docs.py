# thenlper/gte-base : HuggingFace --> it doesn't need any extra starting text
"""Embed chunk texts and write data/interim/chunks_embedded.jsonl.

thenlper/gte-base — symmetric model (no query/passage prefix), 768 dims.
Max input length is enforced by the model; longer text is silently truncated,
so this script counts tokens and warns before embedding.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from distillgate.config import get_settings


def load_chunks(path: Path, limit: int | None) -> list[dict]:
    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
            if limit is not None and len(chunks) >= limit:
                break
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke mode: first N chunks")
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="default: retrieval.embed_batch_size from the config",
    )
    args = ap.parse_args()

    settings = get_settings()
    cfg = settings.retrieval
    input_path = settings.paths.chunks
    output_path = settings.paths.chunks_embedded
    batch_size = args.batch_size if args.batch_size is not None else cfg.embed_batch_size

    chunks = load_chunks(input_path, args.limit)
    if not chunks:
        raise SystemExit(f"no chunks in {input_path}")
    texts = [c["text"] for c in chunks]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(cfg.embedding_model, device=device)

    max_tokens = model.max_seq_length

    if max_tokens is None:
        raise ValueError("Embedding model has no maximum sequence length")

    print(
        f"model={cfg.embedding_model} device={device} "
        f"max_seq_length={max_tokens} batch_size={batch_size}"
    )

    # Truncation check — the failure that leaves no trace.
    lengths = [len(model.tokenizer.encode(t)) for t in texts]
    over = [i for i, n in enumerate(lengths) if n > max_tokens]
    print(
        f"tokens: max={max(lengths)} mean={sum(lengths) / len(lengths):.0f} over_limit={len(over)}"
    )
    if over:
        print(f"WARNING: {len(over)} chunk(s) exceed {max_tokens} tokens and will be cut off.")
        print(f"         first offenders: {over[:5]}")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    # Verify before writing anything.
    assert embeddings.shape == (len(chunks), cfg.embedding_dim), f"got {embeddings.shape}"
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), f"norms {norms.min():.4f}..{norms.max():.4f}"
    print(f"embeddings shape={embeddings.shape} dtype={embeddings.dtype} norm={norms.mean():.4f}")

    out_path = output_path
    if args.limit is not None:
        out_path = output_path.with_suffix(f".smoke{args.limit}.jsonl")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk, emb in zip(chunks, embeddings, strict=True):
            chunk["embedding"] = emb.tolist()
            f.write(json.dumps(chunk) + "\n")

    print(f"wrote {len(chunks)} embedded chunks -> {out_path}")


if __name__ == "__main__":
    main()
