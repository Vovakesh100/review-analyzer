# Review Analyzer

[![CI](https://github.com/Vovakesh100/review-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Vovakesh100/review-analyzer/actions/workflows/ci.yml)

Sorts Russian customer reviews from a CSV file into negative, neutral and positive,
using a small model that runs on an ordinary CPU, and lists what people complain about. No paid services.
Built from [russian-text-analyzer](https://github.com/Vovakesh100/russian-text-analyzer).
The program's output is in Russian. All sample data is synthetic.

[Как это устроено (по-русски)](docs/how-it-works.ru.md)

![Report for the sample reviews](docs/images/report.png)

## Run

With Docker (analyzes the sample file):

```bash
docker compose run --rm analyzer
```

Without Docker (Python 3.10+; the model, about 120 MB, is downloaded on the first run):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m review_analyzer data/sample_reviews.csv
```

The CSV needs a header row. The `text`, `review`, `content`, `body`, `отзыв` or `текст` column is read,
otherwise the first one. `--html report.html` saves a page with charts; `--history` lists earlier runs.

## Web page

```bash
.venv/bin/python -m uvicorn review_analyzer.web:app
```

Open http://127.0.0.1:8000 and upload a CSV file (up to 500 reviews, 1 MB). Nothing is stored.
With Docker: `docker compose up web`. The summary checkbox appears only with `ENABLE_WEB_SUMMARY=1`,
so that visitors of a public page cannot spend your quota.

## Summary by a language model (optional)

`--summary` asks a free-tier model to retell the complaints. Create a key at one or more of
[Google AI Studio](https://aistudio.google.com/api-keys), [Groq](https://console.groq.com/keys),
[OpenRouter](https://openrouter.ai/keys), copy `.env.example` to `.env` and paste the key there.

```bash
.venv/bin/python -m review_analyzer data/sample_reviews.csv --summary
```

Providers are tried in the order Gemini, Groq, OpenRouter. Only negative reviews are sent
(at most 50, 500 characters each). Free tiers may use your text to improve their models,
so do not send personal data.

## Checks

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check .
.venv/bin/mypy
.venv/bin/python -m pytest -q
RUN_MODEL_TESTS=1 .venv/bin/python -m pytest -q tests/test_sentiment.py
```

## Limitations
- The model's authors report a macro F1 of 0.75: it makes mistakes. On the 24 sample reviews it never
  confused negative with positive, but called 4 of 12 complaints neutral.
- Sarcasm and mixed reviews are judged poorly.
- "Complaints" are the most frequent nouns in negative reviews, with an example; synonyms are not merged.

Model: [seara/rubert-tiny2-russian-sentiment](https://huggingface.co/seara/rubert-tiny2-russian-sentiment) (MIT).
