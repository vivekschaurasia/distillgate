import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

# Splitting the data


INPUT_PATH = Path("/home/chaurasia/distillgate/data/synthetic_examples.jsonl")
OUT_DIR = Path("/home/chaurasia/distillgate/data/splits")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    data = load_jsonl(INPUT_PATH)
    labels = [row["label"] for row in data]

    # 1. Split off 70% train, 30% temp (val + test)
    train_data, temp_data, _, temp_labels = train_test_split(
        data,
        labels,
        test_size=0.30,
        random_state=42,
        stratify=labels,
    )

    # 2. Split the 30% temp evenly into 15% val and 15% test
    val_data, test_data = train_test_split(
        temp_data,
        test_size=0.50,
        random_state=42,
        stratify=temp_labels,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_jsonl(OUT_DIR / "train.jsonl", train_data)
    save_jsonl(OUT_DIR / "val.jsonl", val_data)
    save_jsonl(OUT_DIR / "test.jsonl", test_data)

    for name, split in [("train", train_data), ("val", val_data), ("test", test_data)]:
        counts = Counter(row["label"] for row in split)
        print(f"{name:5s} ({len(split):3d}): {dict(counts)}")


if __name__ == "__main__":
    main()
