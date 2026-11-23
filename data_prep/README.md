# TOFU-UK data pipeline

Builds TOFU-UK, a Ukrainian translation of [`locuslab/TOFU`](https://huggingface.co/datasets/locuslab/TOFU)
with the same 18 configs, columns and row order. See `docs/PLAN.md` §2.1.

## Setup

```bash
uv sync
cp .env.example .env
```

Translator: **Gemini 3.8 Flash via OpenRouter** (`google/gemini-3.8-flash`, reasoning effort `low`).
Put `OPENROUTER_API_KEY` in `.env`. **Create the key with a $10 credit limit** on openrouter.ai: that
limit is the hard spend cap; the scripts add their own checks on top. `huggingface-cli login` covers
pushing. (The direct Google backend, `TRANSLATOR_BACKEND=gemini`, still works with `GEMINI_*` vars.)

Expected cost (batch prices, estimated with the Gemma-3 tokenizer, +15% margin): glossary ≈ $1.6,
translation ≈ $3.1 for all 231 groups. `batch submit --dry-run` prints the estimate for any selection.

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

### Batch mode (half price, recommended for big runs)

Steps 3 and 4 can run through the OpenRouter Batch API with the same prompts, validation and output files:

```bash
uv run python -m data_prep.batch submit --stage glossary --groups all --dry-run   # estimate only
uv run python -m data_prep.batch submit --stage glossary --groups all             # refuses if over --budget 10
uv run python -m data_prep.batch collect <batch_id> --wait                        # writes data/glossary/
# review glossaries, then
uv run python -m data_prep.batch submit --stage translate --groups all
uv run python -m data_prep.batch collect <batch_id> --wait                        # writes translations
```

`submit` checks the key's spend so far plus the estimate against `--budget`. Batches cannot be cancelled.
`collect` lists failed groups with a ready sync retry command. Reviewed glossaries are never overwritten.
Sync mode (`glossary`, `translate`) is for small runs and retries; it stops at `--max-usd`.

To compare models without overwriting the cache, point `TRANSLATIONS_DIR` elsewhere, e.g.
`TRANSLATIONS_DIR=data/cache/bakeoff/gemini-3.7-flash OPENROUTER_MODEL=google/gemini-3.7-flash`.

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
