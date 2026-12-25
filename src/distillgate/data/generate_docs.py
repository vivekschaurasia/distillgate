"""
Generate the Phase 0 synthetic corpus for Kestrel Supply Co.

    # First time testing (cheap: only generates 2 docs)
    uv run python -m distillgate.data.generate_docs --limit 2

    # If you run it again right away, it refuses because the file exists.
    # To actually overwrite it and generate all 50:
    uv run python -m distillgate.data.generate_docs --force

The model, word limits and docs-per-call come from data.generation in
configs/data.yaml. Two of those are worth knowing the reason for:

- min_words / max_words: bodies have to be long enough to split into ~3 chunks
  each, or "150+ chunks from 50 documents" is arithmetically unreachable.
- max_docs_per_call: asking for six documents in one response makes the model
  ration its output budget across them -- every body comes back at ~400 words
  regardless of what the prompt says. Keep it at 1 or 2.
"""

# importing the library
import argparse
import json
import sys
from pathlib import Path

from openai import OpenAI
from openai.types.shared_params.response_format_json_schema import JSONSchema

from distillgate.config import Settings, get_settings
from distillgate.config.settings import GenerationConfig

# Angles are separated by semicolons, one angle per document, and the count of
# angles in each row matches the document count. Every angle is consistent with
# prompts/world_brief.md. The "why Kestrel does not do X" angles are deliberate
# -- they become the refuse_out_of_scope training signal in P0.6.
BATCH_PLAN = [
    (
        "returns",
        6,
        "the standard 30-day process; opened vs unopened and the 15% restocking fee; "
        "faulty items and the fee waiver; how the US, UK and EU windows differ; "
        "personal-care hygiene exclusions; the Kestrel Plus 60-day window",
    ),
    (
        "shipping",
        6,
        "free standard shipping thresholds per region; express pricing and free express for "
        "Kestrel Plus; why Kestrel does not deliver to PO boxes; UK and EU customs and duties; "
        "order tracking and delivery windows; lost or delayed parcels",
    ),
    (
        "warranty",
        5,
        "the 2-year standard warranty on all lines; the 3-year Kestrel Plus extension; "
        "what the warranty does not cover; how to file a claim; "
        "why Kestrel does not repair items outside warranty",
    ),
    (
        "payments",
        6,
        "accepted methods, meaning cards, PayPal, Apple Pay and Google Pay; methods Kestrel does "
        "not accept and why; declined or failed charges; refund timing back to the original "
        "method; regional pricing and currency; billing address mismatches",
    ),
    (
        "account",
        4,
        "password reset and sign-in trouble; changing the email on an account; "
        "closing an account and what happens to open orders; finding past orders and invoices",
    ),
    (
        "specs",
        6,
        "the Kitchen line, meaning blenders, kettles, coffee grinders and air fryers; power "
        "ratings and capacities; what is in the box; the KS- SKU format and where to find it on "
        "the product; cleaning and care; replacement parts and accessories",
    ),
    (
        "specs",
        6,
        "the Audio and Smart home lines, meaning speakers, headphones, soundbars, thermostats, "
        "door sensors and smart plugs; Bluetooth version and range; battery life and charging; "
        "app setup and firmware updates; compatibility; water and splash resistance",
    ),
    (
        "FAQ",
        4,
        "cancelling or changing an order before it ships; changing a delivery address after "
        "checkout; why Kestrel does not price match; why there is no store pickup or physical shop",
    ),
    (
        "FAQ",
        4,
        "how to contact support and the hours it operates; why there is no phone line; "
        "why Kestrel does not open trade or B2B accounts; whether gift wrapping is available",
    ),
    (
        "promotions",
        3,
        "Kestrel Plus, what it costs and everything it includes; seasonal sales and member "
        "early access; why Kestrel does not offer financing, credit or buy-now-pay-later",
    ),
]
# Total: 6 + 6 + 5 + 6 + 4 + 6 + 6 + 4 + 4 + 3 = 50 documents


def build_schema(cfg: GenerationConfig) -> JSONSchema:
    """The response schema. A function because the word limits come from config."""
    return {
        "name": "doc_batch",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "documents": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "source": {"type": "string"},
                            "body": {
                                "type": "string",
                                "description": (
                                    f"The full document text: at least {cfg.min_words} words, "
                                    f"at most {cfg.max_words}, across 6-9 paragraphs separated "
                                    f"by blank lines. Never a summary or an outline."
                                ),
                            },
                        },
                        "required": ["title", "source", "body"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["documents"],
            "additionalProperties": False,
        },
    }


def parse_args(settings: Settings) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic company docs into JSONL.")
    parser.add_argument(
        "--out", type=Path, default=settings.paths.raw_docs, help="Output JSONL path"
    )
    parser.add_argument(
        "--brief", type=Path, default=settings.paths.world_brief, help="Path to the world brief"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Max number of documents to generate"
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite output file if it already exists"
    )
    return parser.parse_args()


def generate_batch(
    client: OpenAI, cfg: GenerationConfig, world_brief: str, category: str, angles: list[str]
) -> list[dict]:
    numbered = "\n".join(f"{i + 1}. {angle}" for i, angle in enumerate(angles))
    user_prompt = (
        f"Write exactly {len(angles)} help-centre documents for the '{category}' category, "
        f"one per angle below:\n\n{numbered}\n\n"
        f"Each document needs a clear title, a realistic source path "
        f"(e.g. help_center/{category}/...), and a body.\n\n"
        f"LENGTH IS A HARD REQUIREMENT. Every body must be between {cfg.min_words} and "
        f"{cfg.max_words} words, across 6-9 paragraphs separated by blank lines. Write the "
        f"documents out in full: cover the procedure step by step, give concrete worked "
        f"examples with SKUs and amounts, spell out the regional differences, and name the "
        f"edge cases. Do not summarise, do not abbreviate, do not use bullet lists as a "
        f"substitute for prose.\n\n"
        f"Every factual claim must match the world brief exactly. Do not invent policies "
        f"that contradict it."
    )

    response = client.chat.completions.create(
        model=cfg.model,
        messages=[
            {"role": "system", "content": world_brief},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_schema", "json_schema": build_schema(cfg)},
        max_completion_tokens=cfg.max_completion_tokens,
    )

    content = response.choices[0].message.content

    if content is None:
        raise ValueError("OpenAI returned no document content")

    data = json.loads(content)
    return data["documents"]


def main() -> None:
    settings = get_settings()
    cfg = settings.data.generation
    args = parse_args(settings)

    # 1. Safety check: refuse to overwrite unless --force is passed
    if args.out.exists() and not args.force:
        print(f"Refusing to run: '{args.out}' already exists. Pass --force to overwrite.")
        sys.exit(1)

    if not args.brief.exists():
        print(f"Error: world brief not found at '{args.brief}'.")
        sys.exit(1)

    world_brief = args.brief.read_text(encoding="utf-8").strip()

    client = OpenAI(api_key=settings.require_openai_api_key())
    records: list[dict] = []
    doc_num = 1

    for category, batch_n, angles_blob in BATCH_PLAN:
        if args.limit is not None and len(records) >= args.limit:
            break

        angle_list = [a.strip() for a in angles_blob.split(";") if a.strip()][:batch_n]

        # 2. Split each category into small calls. One big call per category
        #    makes the model compress every body to roughly 400 words.
        for start in range(0, len(angle_list), cfg.max_docs_per_call):
            group = angle_list[start : start + cfg.max_docs_per_call]

            if args.limit is not None:
                remaining = args.limit - len(records)
                if remaining <= 0:
                    break
                group = group[:remaining]

            print(f"Generating {len(group)} '{category}' doc(s)...")
            docs = generate_batch(client, cfg, world_brief, category, group)

            if len(docs) < len(group):
                print(f"  ! model returned {len(docs)} of {len(group)} requested")

            # Slice to the group size in case the model returns an extra item
            for doc in docs[: len(group)]:
                words = len(doc["body"].split())
                if words < cfg.min_words * 0.8:
                    print(
                        f"  ! doc_{doc_num:04d} came back at {words} words, wanted {cfg.min_words}+"
                    )
                records.append(
                    {
                        "id": f"doc_{doc_num:04d}",
                        "category": category,
                        "title": doc["title"],
                        "source": doc["source"],
                        "body": doc["body"],
                    }
                )
                doc_num += 1

    # 3. Only touch the output file once every call has succeeded. Opening it
    #    up front would leave an empty file behind on a crash, and the next run
    #    would then refuse to start.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if not records:
        print("No documents generated.")
        sys.exit(1)

    counts = sorted(len(r["body"].split()) for r in records)
    mean = sum(counts) // len(counts)
    print(
        f"Done! Wrote {len(records)} document(s) to {args.out} "
        f"(words min/mean/max {counts[0]}/{mean}/{counts[-1]})"
    )


if __name__ == "__main__":
    main()
