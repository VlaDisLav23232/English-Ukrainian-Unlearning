# TOFU-UK data pipeline

Builds TOFU-UK, a Ukrainian translation of [`locuslab/TOFU`](https://huggingface.co/datasets/locuslab/TOFU)
with the same 18 configs, columns and row order. See `PLAN.md` §2.1.

## Setup

```bash
uv sync
cp .env.example .env   # fill in when the translator is chosen
```

Fill `.env`: `GEMINI_API_KEY`, `GEMINI_MODEL`, and the model's `GEMINI_PRICE_IN/OUT` (USD per 1M
tokens, used for the `--max-usd` cost cap). `huggingface-cli login` covers pushing.

## Run order

| Step | Command | Output |
|---|---|---|
| 1. Download | `uv run python -m data_prep.download` | `data/raw/*.parquet` |
| 2. Units | `uv run python -m data_prep.units` | `data/cache/units.jsonl`: 4,617 items in 231 groups |
| 3. Glossary | `uv run python -m data_prep.glossary --groups forget10` | `data/glossary/<group>.json`. **Review by hand, set `"reviewed": true`** |
| 4. Translate | `uv run python -m data_prep.translate --groups forget10 --max-usd 2` | `data/cache/translations/` |
| 5. Q1 entities | `uv run python -m data_prep.qc_entities --groups forget10` | `reports/data/q1_entities.csv` |
| 5b. Fix failures | `uv run python -m data_prep.translate --groups forget10 --feedback` | re-translated groups |
| 6. Build | `uv run python -m data_prep.build_dataset [--push]` | `data/cache/tofu_uk/<backend>/`; HF `<user>/tofu-uk` (private) |
| 7. EDA | `uv run python -m data_prep.eda` | `reports/data/eda.md` |

`--groups` accepts `forget10`, `forget05`, `forget01`, `all`, or ids like `author_180,holdout_03`.
Every LLM step supports `--dry-run`, which prints the prompt without calling the API.

## Groups

- **`author_000`–`author_199`**: the 200 TOFU authors, 20 QA each. `forget10` is `author_180`–`199`.
  Paraphrased and perturbed answers attach to their QA.
- **`holdout_00`–`holdout_19`**: the 20 holdout authors.
- **`real_00`–`04`, `world_00`–`05`**: multiple-choice sets. Only the 4 options are translated; `answer`
  and `perturbed_answer` are copied from the translated options, so they always match exactly.

Each English string is translated once and reused in every config that contains it.

## Adding a translator

Subclass `Backend` in `llm.py`, implement `generate_json(system, prompt, schema)`, register it in
`BACKENDS`. Then set `TRANSLATOR_BACKEND`.
