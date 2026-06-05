"""
Finetune GPT-2 on a custom instruction/Q&A dataset for text generation.
Usage: python finetune_gpt2_generation.py
"""

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
import torch
import os

MODEL_NAME = "gpt2"
OUTPUT_DIR = "outputs/gpt2-instruction"
EPOCHS     = 3
BATCH_SIZE = 4
MAX_LENGTH = 256

# ── 1. Custom Instruction Dataset ────────────────────────────────────────────
# Format: ### Instruction:\n{question}\n\n### Response:\n{answer}
RAW_DATA = [
    {"instruction": "What is machine learning?",
     "response": "Machine learning is a branch of AI that enables systems to learn from data and improve over time without being explicitly programmed."},
    {"instruction": "Explain overfitting in machine learning.",
     "response": "Overfitting occurs when a model learns the training data too well, including noise, causing poor performance on new unseen data."},
    {"instruction": "What is a neural network?",
     "response": "A neural network is a computational model inspired by the human brain, consisting of layers of interconnected nodes that process and learn from data."},
    {"instruction": "What is the difference between supervised and unsupervised learning?",
     "response": "Supervised learning uses labeled data to train models, while unsupervised learning finds hidden patterns in data without labels."},
    {"instruction": "What is gradient descent?",
     "response": "Gradient descent is an optimization algorithm that minimizes a loss function by iteratively moving in the direction of the steepest descent."},
    {"instruction": "What is transfer learning?",
     "response": "Transfer learning is a technique where a model trained on one task is reused as the starting point for a model on a different but related task."},
    {"instruction": "What is the purpose of dropout in neural networks?",
     "response": "Dropout randomly deactivates neurons during training to prevent overfitting and improve generalization."},
    {"instruction": "What is a large language model?",
     "response": "A large language model is a deep learning model trained on massive text data to understand and generate human language."},
    {"instruction": "What is fine-tuning in NLP?",
     "response": "Fine-tuning involves taking a pre-trained model and training it further on a specific dataset to adapt it to a particular task."},
    {"instruction": "What is the transformer architecture?",
     "response": "The transformer is a neural network architecture that uses self-attention mechanisms to process sequential data, forming the basis of modern LLMs like BERT and GPT."},
]

def format_sample(sample):
    return f"### Instruction:\n{sample['instruction']}\n\n### Response:\n{sample['response']}<|endoftext|>"

texts = [format_sample(s) for s in RAW_DATA]
# Repeat to create a slightly larger training set
texts = texts * 20

dataset = Dataset.from_dict({"text": texts})
dataset = dataset.train_test_split(test_size=0.1, seed=42)

# ── 2. Tokenize ───────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
dataset.set_format("torch")

# ── 3. Model ──────────────────────────────────────────────────────────────────
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.resize_token_embeddings(len(tokenizer))

# ── 4. Train ──────────────────────────────────────────────────────────────────
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=20,
    report_to="none",
    fp16=torch.cuda.is_available(),
)

collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    data_collator=collator,
)

print("Finetuning GPT-2 on instruction dataset...")
trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to {OUTPUT_DIR}/")

# ── 5. Inference ──────────────────────────────────────────────────────────────
model.eval()
prompts = [
    "### Instruction:\nWhat is machine learning?\n\n### Response:\n",
    "### Instruction:\nWhat is a neural network?\n\n### Response:\n",
]

import pandas as pd
rows = []
print("\nSample Generations:")
for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n{response}\n{'-'*60}")
    instruction = prompt.split("### Instruction:\n")[1].split("\n\n")[0]
    generated   = response.split("### Response:\n")[-1].strip()
    rows.append({"Instruction": instruction, "GeneratedResponse": generated})

os.makedirs(OUTPUT_DIR, exist_ok=True)
pd.DataFrame(rows).to_csv(f"{OUTPUT_DIR}/output.csv", index=False)
print(f"Generations saved to {OUTPUT_DIR}/output.csv")
