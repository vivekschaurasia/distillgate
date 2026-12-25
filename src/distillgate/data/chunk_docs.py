"""
Chunk the raw corpus into retrieval-sized pieces.

    uv run python -m distillgate.data.chunk_docs
    uv run python -m distillgate.data.chunk_docs --limit 5

Reads paths.raw_docs, writes paths.chunks (configs/paths.yaml). Chunk size comes
from data.chunking in configs/data.yaml. The flags override the config for one run.
Costs nothing to re-run, which is the point of keeping it out of the generator.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from distillgate.config import Settings, get_settings


def parse_args(settings: Settings) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chunk raw documents into overlapping pieces.")
    parser.add_argument("--in", dest="infile", type=Path, default=settings.paths.raw_docs)
    parser.add_argument("--out", dest="outfile", type=Path, default=settings.paths.chunks)
    parser.add_argument(
        "--limit", type=int, default=None, help="Only process the first N documents"
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=settings.data.chunking.max_words,
        help="Target words per chunk",
    )
    return parser.parse_args()


def split_paragraphs(body: str) -> list[str]:
    """Split on blank lines, falling back to single newlines.

    Models are inconsistent about whether they separate paragraphs with one
    newline or two. Splitting only on '\\n\\n' silently turns a whole document
    into one giant paragraph when they pick one, and the chunker then does
    nothing at all.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    if len(paragraphs) == 1:
        paragraphs = [p.strip() for p in body.split("\n") if p.strip()]
    return paragraphs


def chunk_document(doc_id: str, body: str, max_words: int) -> list[dict]:
    paragraphs = split_paragraphs(body)

    chunks: list[dict] = []
    buffer: list[str] = []
    buffer_words = 0
    position = 0

    def emit() -> None:
        nonlocal position
        chunk_text = "\n\n".join(buffer)
        chunks.append(
            {
                "chunk_id": f"{doc_id}-{position:03d}",
                "doc_id": doc_id,
                "position": position,
                "text": chunk_text,
                "word_count": len(chunk_text.split()),
            }
        )
        position += 1

    for para in paragraphs:
        para_words = len(para.split())

        # If adding this paragraph goes over the target, save the chunk first
        if buffer and buffer_words + para_words > max_words:
            emit()

            # Overlap: carry the last paragraph into the next chunk, so a
            # sentence straddling the boundary stays findable from both sides.
            last_para = buffer[-1]
            buffer = [last_para]
            buffer_words = len(last_para.split())

        buffer.append(para)
        buffer_words += para_words

    # Save the final leftover chunk for this document
    if buffer:
        emit()

    return chunks


def main() -> None:
    settings = get_settings()
    args = parse_args(settings)
    min_total_chunks = settings.data.chunking.min_total_chunks

    if not args.infile.exists():
        print(f"Error: '{args.infile}' not found. Run generate_docs.py first.")
        sys.exit(1)

    args.outfile.parent.mkdir(parents=True, exist_ok=True)

    docs_seen = 0
    all_chunks: list[dict] = []

    with args.infile.open("r", encoding="utf-8") as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            if args.limit is not None and docs_seen >= args.limit:
                break

            doc = json.loads(line)
            all_chunks.extend(chunk_document(doc["id"], doc["body"], args.max_words))
            docs_seen += 1

    with args.outfile.open("w", encoding="utf-8") as outfile:
        for chunk in all_chunks:
            outfile.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    if not all_chunks:
        print("No chunks produced -- is docs.jsonl empty?")
        sys.exit(1)

    counts = [c["word_count"] for c in all_chunks]
    per_doc = len(all_chunks) / docs_seen
    print(
        f"Done! {docs_seen} doc(s) -> {len(all_chunks)} chunks "
        f"({per_doc:.1f} per doc, words min/mean/max "
        f"{min(counts)}/{sum(counts) // len(counts)}/{max(counts)}) -> {args.outfile}"
    )

    if args.limit is None and len(all_chunks) < min_total_chunks:
        print(
            f"  ! only {len(all_chunks)} chunks, the config wants {min_total_chunks}+. "
            f"Generate longer documents rather than shrinking --max-words."
        )


if __name__ == "__main__":
    main()
