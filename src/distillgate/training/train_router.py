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

LABELS = [
    "conversation",
    "clarification",
    "direct_answer",
    "retrieval_required",
]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}


def load_jsonl_dataset(file):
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
                    "label": LABEL2ID[item["label"]],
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


MODEL_ID = "answerdotai/ModernBERT-base"
OUTPUT_DIR = Path("models/router")


def main():
    # 1. Load train / val / test splits
    train_ds = load_jsonl_dataset("data/splits/train.jsonl")
    val_ds = load_jsonl_dataset("data/splits/val.jsonl")
    test_ds = load_jsonl_dataset("data/splits/test.jsonl")

    # 2. Load ModernBERT tokenizer and tokenize datasets
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    # 3. Load ModernBERT-base with a 4-class classification head
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
    )

    # 4. Configure training (tuned for a small ~140-row dataset)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        warmup_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        bf16=use_bf16,
        save_total_limit=2,
        seed=42,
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
    print(classification_report(test_output.label_ids, test_preds, target_names=LABELS))

    # 7. Save the best model + tokenizer for inference
    final_dir = OUTPUT_DIR / "best"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved best model to {final_dir}")


if __name__ == "__main__":
    main()
