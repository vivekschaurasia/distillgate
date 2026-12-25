import json

from openai import OpenAI
from pydantic import BaseModel

from distillgate.config import get_settings
from distillgate.config.settings import RouterExamplesConfig

# Prompt text, keyed by label. The label list itself lives in
# configs/router.yaml; main() refuses to run if the two disagree.
CLASSES = {
    "conversation": (
        "Casual greetings, small talk, thanks, or sign-offs with no task or question "
        "(e.g., 'Hey!', 'Thanks, that helped', 'How is your day going?')."
    ),
    "clarification": (
        "Vague, underspecified, or ambiguous user messages missing key details needed to answer "
        "(e.g., 'It didn't work', 'Where is it?', 'Can I change that?')."
    ),
    "direct_answer": (
        "General knowledge, simple math, definitions, or everyday questions an LLM can answer "
        "directly without looking up company or store documents (e.g., 'What is 2*2?', "
        "'What does Eau de Parfum mean?')."
    ),
    "retrieval_required": (
        "Specific store, policy, or account questions that require searching internal company docs "
        "(e.g., shipping to PO boxes, return windows, opened-item refunds, declined cards, promo codes)."
    ),
}

STYLES = [
    "short and casual (5-8 words)",
    "detailed with extra context",
    "frustrated or urgent tone",
    "polite and formal",
    "slightly ambiguous or contains typos/slang",
]


class Batch(BaseModel):
    examples: list[str]


def generate_for_class(
    client: OpenAI, cfg: RouterExamplesConfig, label: str, description: str
) -> list[dict]:
    target = cfg.target_per_class
    seen: set[str] = set()
    rows: list[dict] = []
    batch_idx = 0

    # max_batches is a safety cap against infinite loops
    while len(rows) < target and batch_idx < cfg.max_batches:
        style = STYLES[batch_idx % len(STYLES)]
        needed = min(cfg.batch_size, target - len(rows))

        resp = client.beta.chat.completions.parse(
            model=cfg.model,
            temperature=cfg.temperature,
            response_format=Batch,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You generate realistic, diverse user queries for training a classifier. "
                        "Avoid repeating sentence openings or templates."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Generate {needed} distinct user examples for the class '{label}'.\n"
                        f"Class definition: {description}\n"
                        f"Style for this batch: {style}\n"
                        f"Do not include the class name in the text."
                    ),
                },
            ],
        )

        parsed = resp.choices[0].message.parsed

        if parsed is None:
            raise ValueError("OpenAI returned no parsed response")
        for text in parsed.examples:
            clean = " ".join(text.split())
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                rows.append({"text": clean, "label": label})

        batch_idx += 1

    return rows[:target]


def main() -> None:
    settings = get_settings()
    cfg = settings.data.router_examples
    out_path = settings.paths.router_examples
    labels = settings.router.labels

    if set(labels) != set(CLASSES):
        raise SystemExit(
            f"router.labels {labels} and the CLASSES descriptions {list(CLASSES)} disagree. "
            "Update CLASSES in this file to match configs/router.yaml."
        )

    client = OpenAI(api_key=settings.require_openai_api_key())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for label in labels:
        print(f"Generating {cfg.target_per_class} examples for '{label}'...")
        all_rows.extend(generate_for_class(client, cfg, label, CLASSES[label]))

    with out_path.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(all_rows)} examples to {out_path}")


if __name__ == "__main__":
    main()
