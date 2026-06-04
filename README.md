# LLM Finetuning

Three finetuning scripts covering the most important LLM training paradigms using HuggingFace Transformers.

| Script | Model | Task | Dataset |
|--------|-------|------|---------|
| `finetune_bert_sentiment.py` | BERT-base | Text Classification | IMDb (auto-downloaded) |
| `finetune_gpt2_generation.py` | GPT-2 | Text Generation / Instruction Following | Custom Q&A dataset (built-in) |
| `finetune_t5_summarization.py` | T5-small | Text Summarization | CNN/DailyMail (auto-downloaded) |

## Setup

```bash
pip install -r requirements.txt
```

## Run Each Script

**1. BERT Sentiment Classification:**
```bash
python finetune_bert_sentiment.py
```

**2. GPT-2 Instruction Following:**
```bash
python finetune_gpt2_generation.py
```

**3. T5 Text Summarization:**
```bash
python finetune_t5_summarization.py
```

> All datasets are downloaded automatically. No manual data setup needed.

## Output

Each script saves its finetuned model to `outputs/`:
```
outputs/
├── bert-sentiment/
├── gpt2-instruction/
└── t5-summarization/
```

## Project Structure

```
LLM-Finetuning/
├── finetune_bert_sentiment.py    ← BERT classification
├── finetune_gpt2_generation.py   ← GPT-2 text generation
├── finetune_t5_summarization.py  ← T5 summarization
├── requirements.txt
└── README.md
```

## Notes

- GPU recommended for faster training (CUDA auto-detected)
- Subset of data used by default for speed — increase `select(range(...))` for full training
