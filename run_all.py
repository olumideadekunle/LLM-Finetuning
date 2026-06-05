"""
Runs all 3 finetuning scripts in sequence and produces a combined training_summary.csv.
Usage: python run_all.py
"""

import subprocess
import sys
import os
import pandas as pd
from datetime import datetime

SCRIPTS = [
    ("BERT Sentiment",      "finetune_bert_sentiment.py",    "outputs/bert-sentiment/output.csv"),
    ("GPT-2 Instruction",   "finetune_gpt2_generation.py",   "outputs/gpt2-instruction/output.csv"),
    ("T5 Summarization",    "finetune_t5_summarization.py",  "outputs/t5-summarization/output.csv"),
]

summary_rows = []

print("=" * 60)
print("   LLM FINETUNING — RUNNING ALL 3 SCRIPTS")
print("=" * 60)

for model_name, script, output_csv in SCRIPTS:
    print(f"\n{'─'*60}")
    print(f"  Starting: {model_name}  ({script})")
    print(f"{'─'*60}\n")

    start = datetime.now()
    result = subprocess.run([sys.executable, script], capture_output=False, text=True)
    elapsed = (datetime.now() - start).seconds

    status = "Success" if result.returncode == 0 else "Failed"
    output_exists = os.path.exists(output_csv)

    summary_rows.append({
        "Model":          model_name,
        "Script":         script,
        "Status":         status,
        "TrainingTime":   f"{elapsed}s",
        "OutputCSV":      output_csv if output_exists else "Not generated",
    })

    print(f"\n  {model_name}: {status} in {elapsed}s")

# ── Combined Training Summary CSV ─────────────────────────────────────────────
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("training_summary.csv", index=False)

print("\n" + "=" * 60)
print("   ALL SCRIPTS COMPLETE")
print("=" * 60)
print(summary_df.to_string(index=False))
print("\nSummary saved to training_summary.csv")
