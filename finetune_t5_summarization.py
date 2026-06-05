"""
Finetune T5-small on CNN/DailyMail for abstractive text summarization.
Usage: python finetune_t5_summarization.py
"""

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    TrainingArguments,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
import evaluate
import numpy as np
import os

MODEL_NAME = "t5-small"
OUTPUT_DIR = "outputs/t5-summarization"
EPOCHS     = 3
BATCH_SIZE = 8
MAX_INPUT  = 512
MAX_TARGET = 128
PREFIX     = "summarize: "

# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print("Loading CNN/DailyMail dataset...")
dataset = load_dataset("cnn_dailymail", "3.0.0")
dataset["train"]      = dataset["train"].shuffle(seed=42).select(range(2000))
dataset["validation"] = dataset["validation"].shuffle(seed=42).select(range(300))

# ── 2. Tokenize ───────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    inputs = tokenizer(
        [PREFIX + doc for doc in batch["article"]],
        max_length=MAX_INPUT,
        truncation=True,
        padding="max_length",
    )
    targets = tokenizer(
        batch["highlights"],
        max_length=MAX_TARGET,
        truncation=True,
        padding="max_length",
    )
    inputs["labels"] = [
        [(t if t != tokenizer.pad_token_id else -100) for t in tgt]
        for tgt in targets["input_ids"]
    ]
    return inputs

dataset = dataset.map(tokenize, batched=True, remove_columns=dataset["train"].column_names)
dataset.set_format("torch")

# ── 3. Model ──────────────────────────────────────────────────────────────────
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ── 4. Metrics ────────────────────────────────────────────────────────────────
rouge = evaluate.load("rouge")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    decoded_preds  = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    return {k: round(v, 4) for k, v in result.items()}

# ── 5. Train ──────────────────────────────────────────────────────────────────
args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    predict_with_generate=True,
    logging_steps=50,
    report_to="none",
)

collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    tokenizer=tokenizer,
    data_collator=collator,
    compute_metrics=compute_metrics,
)

print("Finetuning T5-small on CNN/DailyMail summarization...")
trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to {OUTPUT_DIR}/")

# ── 6. Inference ──────────────────────────────────────────────────────────────
from transformers import pipeline

summarizer = pipeline("summarization", model=OUTPUT_DIR, tokenizer=OUTPUT_DIR)

sample_text = (
    "The Apollo 11 mission was the first crewed lunar landing mission. "
    "On July 20, 1969, astronauts Neil Armstrong and Buzz Aldrin landed on the Moon "
    "while Michael Collins orbited above. Armstrong became the first human to walk on "
    "the lunar surface, famously declaring 'That's one small step for man, one giant "
    "leap for mankind.' The mission returned safely on July 24, 1969."
)

result = summarizer(PREFIX + sample_text, max_length=60, min_length=20, do_sample=False)
print(f"\nOriginal:\n{sample_text}")
print(f"\nSummary:\n{result[0]['summary_text']}")

import pandas as pd
os.makedirs(OUTPUT_DIR, exist_ok=True)
pd.DataFrame([{"OriginalText": sample_text, "Summary": result[0]['summary_text']}]).to_csv(f"{OUTPUT_DIR}/output.csv", index=False)
print(f"Summary saved to {OUTPUT_DIR}/output.csv")
