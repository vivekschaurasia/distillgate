"""Fine-tune the router classifier.

    uv run python -m distillgate.training.train_router

Every knob comes from configs/router.yaml; split locations from configs/paths.yaml.
"""

import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from distillgate.config import get_settings


def load_jsonl_dataset(file: Path, label2id: dict[str, int]) -> Dataset:
    rows = []
    with open(file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append(
                {
                    "text": item["text"],
                    "label": label2id[item["label"]],
                }
            )
    return Dataset.from_list(rows)


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main() -> None:
    settings = get_settings()
    cfg = settings.router
    splits_dir = settings.paths.splits_dir
    print(f"router config: {cfg.model_dump(mode='json')}")

    # The position of a label in the config list is its class index.
    label2id = {label: i for i, label in enumerate(cfg.labels)}
    id2label = {i: label for label, i in label2id.items()}

    # 1. Load train / val / test splits
    train_ds = load_jsonl_dataset(splits_dir / "train.jsonl", label2id)
    val_ds = load_jsonl_dataset(splits_dir / "val.jsonl", label2id)
    test_ds = load_jsonl_dataset(splits_dir / "test.jsonl", label2id)

    # 2. Load ModernBERT tokenizer and tokenize datasets
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=cfg.max_seq_len)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    # 3. Load ModernBERT-base with a classification head, one output per label
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_id,
        num_labels=len(cfg.labels),
        label2id=label2id,
        id2label=id2label,
    )

    # 4. Configure training
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(cfg.output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.train_batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        num_train_epochs=cfg.epochs,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        bf16=use_bf16,
        save_total_limit=cfg.save_total_limit,
        seed=cfg.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    # 5. Train
    trainer.train()

    # 6. Evaluate on the held-out test set
    test_output = trainer.predict(test_ds)
    test_preds = np.argmax(test_output.predictions, axis=-1)
    print("\n=== Test Set Report ===")
    print(classification_report(test_output.label_ids, test_preds, target_names=cfg.labels))

    # 7. Save the best model + tokenizer for inference
    final_dir = cfg.output_dir / "best"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved best model to {final_dir}")


if __name__ == "__main__":
    main()
