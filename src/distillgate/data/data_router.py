import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

MODEL = "gpt-4o-mini"
client = OpenAI()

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

TARGET_PER_CLASS = 50
BATCH_SIZE = 10
OUT_PATH = Path("data/synthetic_examples.jsonl")

STYLES = [
    "short and casual (5-8 words)",
    "detailed with extra context",
    "frustrated or urgent tone",
    "polite and formal",
    "slightly ambiguous or contains typos/slang",
]


class Batch(BaseModel):
    examples: list[str]


def generate_for_class(label: str, description: str, target: int) -> list[dict]:
    seen: set[str] = set()
    rows: list[dict] = []
    batch_idx = 0
    max_batches = 20  # safety cap against infinite loops

    while len(rows) < target and batch_idx < max_batches:
        style = STYLES[batch_idx % len(STYLES)]
        needed = min(BATCH_SIZE, target - len(rows))

        resp = client.beta.chat.completions.parse(
            model=MODEL,
            temperature=0.9,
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
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for label, desc in CLASSES.items():
        print(f"Generating {TARGET_PER_CLASS} examples for '{label}'...")
        all_rows.extend(generate_for_class(label, desc, TARGET_PER_CLASS))

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(all_rows)} examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
