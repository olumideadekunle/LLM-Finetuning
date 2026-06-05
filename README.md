# LLM Finetuning

Three finetuning scripts covering the most important LLM training paradigms using HuggingFace Transformers. Includes a `run_all.py` to execute all 3 in one go.

## Scripts

| Script | Model | Task | Dataset |
|--------|-------|------|---------|
| `finetune_bert_sentiment.py` | BERT-base-uncased | Text Classification | IMDb (auto-downloaded) |
| `finetune_gpt2_generation.py` | GPT-2 | Text Generation / Instruction Following | Custom Q&A (built-in) |
| `finetune_t5_summarization.py` | T5-small | Text Summarization | CNN/DailyMail (auto-downloaded) |

## Setup

```bash
pip install -r requirements.txt
```

## Run

**Run all 3 scripts in sequence:**
```bash
python run_all.py
```

**Or run individually:**
```bash
python finetune_bert_sentiment.py
python finetune_gpt2_generation.py
python finetune_t5_summarization.py
```

> All datasets download automatically. No manual data setup needed.

## How It Works

- **BERT** — Tokenizes IMDb reviews, finetunes for binary sentiment (Positive/Negative), evaluates with accuracy
- **GPT-2** — Trains on a custom ML Q&A instruction dataset in `### Instruction / ### Response` format
- **T5** — Finetunes seq2seq model on CNN/DailyMail news articles, evaluates with ROUGE score

## Output Files

| File | Description |
|------|-------------|
| `training_summary.csv` | Combined results from all 3 training runs |
| `sample_output.csv` | Preview of expected training metrics |
| `outputs/bert-sentiment/output.csv` | BERT sample predictions |
| `outputs/gpt2-instruction/output.csv` | GPT-2 generated responses |
| `outputs/t5-summarization/output.csv` | T5 generated summaries |

## Project Structure

```
LLM-Finetuning/
├── finetune_bert_sentiment.py    ← BERT text classification
├── finetune_gpt2_generation.py   ← GPT-2 instruction following
├── finetune_t5_summarization.py  ← T5 summarization
├── run_all.py                    ← run all 3 in sequence
├── training_summary.csv          ← combined training results
├── sample_output.csv             ← preview metrics
├── requirements.txt
└── README.md
```

## Expected Results

| Model | Metric | Score |
|-------|--------|-------|
| BERT Sentiment | Accuracy | ~0.89 |
| GPT-2 Instruction | Perplexity | ~11.0 |
| T5 Summarization | ROUGE-L | ~0.41 |

## Notes

- GPU strongly recommended for faster training (CUDA auto-detected)
- Increase `select(range(...))` in each script for full dataset training
