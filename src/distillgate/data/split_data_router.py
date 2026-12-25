import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

from distillgate.config import get_settings

# Splitting the data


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
    settings = get_settings()
    split_cfg = settings.data.split
    out_dir = settings.paths.splits_dir

    data = load_jsonl(settings.paths.router_examples)
    labels = [row["label"] for row in data]

    # 1. Split off train; the rest is temp (val + test)
    holdout = split_cfg.val + split_cfg.test
    train_data, temp_data, _, temp_labels = train_test_split(
        data,
        labels,
        test_size=holdout,
        random_state=split_cfg.seed,
        stratify=labels,
    )

    # 2. Split temp into val and test, in proportion to their fractions
    val_data, test_data = train_test_split(
        temp_data,
        test_size=split_cfg.test / holdout,
        random_state=split_cfg.seed,
        stratify=temp_labels,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(out_dir / "train.jsonl", train_data)
    save_jsonl(out_dir / "val.jsonl", val_data)
    save_jsonl(out_dir / "test.jsonl", test_data)

    for name, split in [("train", train_data), ("val", val_data), ("test", test_data)]:
        counts = Counter(row["label"] for row in split)
        print(f"{name:5s} ({len(split):3d}): {dict(counts)}")


if __name__ == "__main__":
    main()
