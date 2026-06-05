"""
Finetune BERT on IMDb for binary sentiment classification (Positive / Negative).
Usage: python finetune_bert_sentiment.py
"""

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
import evaluate
import os

MODEL_NAME  = "bert-base-uncased"
OUTPUT_DIR  = "outputs/bert-sentiment"
EPOCHS      = 3
BATCH_SIZE  = 16
MAX_LENGTH  = 256

# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print("Loading IMDb dataset...")
dataset = load_dataset("imdb")
# Use a small subset for speed
dataset["train"] = dataset["train"].shuffle(seed=42).select(range(2000))
dataset["test"]  = dataset["test"].shuffle(seed=42).select(range(500))

# ── 2. Tokenize ───────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH)

dataset = dataset.map(tokenize, batched=True)
dataset = dataset.rename_column("label", "labels")
dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# ── 3. Model ──────────────────────────────────────────────────────────────────
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

# ── 4. Metrics ────────────────────────────────────────────────────────────────
accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=preds, references=labels)

# ── 5. Train ──────────────────────────────────────────────────────────────────
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_steps=50,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    compute_metrics=compute_metrics,
)

print("Finetuning BERT on IMDb sentiment...")
trainer.train()

# ── 6. Evaluate & Save ────────────────────────────────────────────────────────
results = trainer.evaluate()
print(f"\nFinal Accuracy: {results['eval_accuracy']:.4f}")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to {OUTPUT_DIR}/")

# ── 7. Quick Inference ────────────────────────────────────────────────────────
from transformers import pipeline

classifier = pipeline("text-classification", model=OUTPUT_DIR, tokenizer=OUTPUT_DIR)
samples = [
    "This movie was absolutely fantastic! I loved every moment.",
    "Terrible film. Complete waste of time.",
]
print("\nSample Predictions:")
rows = []
for text, result in zip(samples, classifier(samples)):
    label = "Positive" if result["label"] == "LABEL_1" else "Negative"
    print(f"  '{text[:60]}...' → {label} ({result['score']:.2f})")
    rows.append({"Text": text, "PredictedLabel": label, "Confidence": round(result["score"], 4)})

import pandas as pd
pd.DataFrame(rows).to_csv("outputs/bert-sentiment/output.csv", index=False)
print("Predictions saved to outputs/bert-sentiment/output.csv")
