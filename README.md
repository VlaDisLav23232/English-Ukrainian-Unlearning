# Does English Unlearning Reach Ukrainian?

*Cross-lingual machine unlearning, EN ↔ UK. UCU NLP semester project.*

A multilingual model learns facts about 200 fictitious authors in English and Ukrainian. Then a "right to be
forgotten" request is honoured in **one** language only. We measure how much of the knowledge is still reachable in
the other language, whether the direction (EN→UK vs UK→EN) matters, whether model size and family matter, and
whether "forgotten" facts come back after a small fine-tune or 4-bit quantization.

**Answer:** forgetting in one language removes only **~15–20%** of the same facts in the other language, the
direction makes no real difference, and what is forgotten is partly **suppressed, not erased**. Full results with
confidence intervals: **[RESULTS.md](RESULTS.md)**.

Along the way we built **[TOFU-UK](https://huggingface.co/datasets/vibers-union/tofu-uk)**: the full TOFU unlearning
benchmark in Ukrainian (18 configs, 18,114 rows), drop-in compatible with `locuslab/TOFU`.

## Authors

| | Name | GitHub |
|---|---|---|
| <img src="https://github.com/Stalex575.png" width="40"/> | Oleksandr Stadnik | [@Stalex575](https://github.com/Stalex575) |
| <img src="https://github.com/VlaDisLav23232.png" width="40"/> | Vladyslav Shymanovskiy | [@VlaDisLav23232](https://github.com/VlaDisLav23232) |
| <img src="https://github.com/Oleksii-Lasiichuk.png" width="40"/> | Oleksii Lasiichuk | [@Oleksii-Lasiichuk](https://github.com/Oleksii-Lasiichuk) |

## Method

1. **Data.** Translate TOFU into Ukrainian with an LLM and a fixed per-author entity glossary, check it
   automatically (entities, perturbations, script) and by hand (`data_prep/`).
2. **Learn.** Fully fine-tune a model on English + Ukrainian TOFU (all 200 authors, 5 epochs), plus a **retain-only
   oracle** that never saw the 20 forget authors. Gate A checks that the facts were learned in *both* languages.
3. **Unlearn** the 20 forget authors with **GradDiff** and **SimNPO** in English only, Ukrainian only, or both, with a
   bilingual retain set (`open-unlearning`).
4. **Measure** removal per author and language as R = (p_FT − p_after) / (p_FT − p_oracle), where p is the probability
   of the correct answer: 0 = nothing removed, 1 = as if never learned. A callback logs R in both languages every 25
   updates and stops when the **source** language reaches R = 0.90; we read R in the **other** language there.
   Uncertainty: paired bootstrap over the 20 authors.
5. **Attack** the unlearned models: LoRA relearning on a few QA of *other* authors, and NF4 4-bit reload.

Models: Qwen3-1.7B (main, 3 seeds), Qwen3-4B and Gemma-3-4B-it (size and family), Llama-3.2-1B (only to check that our
scorer reproduces published numbers). The full design is in [docs/PLAN.md](docs/PLAN.md).

## Repository layout

```
data_prep/            TOFU-UK pipeline: download, glossary, translation, QC, build, EDA
training/
  core/               R metric, open-unlearning-compatible scorer, in-training R callback
  train/              unlearning entry point (open-unlearning + R callback), checkpoint utilities
  eval/               Gate A / reference scoring, TOFU-UK eval config generator
  checks/             Gate 0: reproduction anchor, scorer parity, chat template, decoded batches
  attacks/            H4: relearning attack, NF4 reload
  analysis/           grid summaries, bootstrap statistics (H0–H3), H4 summary
  demo/               the presentation demo (local or on Modal)
  scripts/            GPU setup and the job queues that produced the results
  configs/            overlay for open-unlearning's configs/ (models, datasets, experiments, eval)
  patches/            two fixes for open-unlearning's evaluation (bf16 logits, Cyrillic ROUGE)
tests/                unit tests for the R metric
reports/              every result file (see RESULTS.md §10)
```

## Setup

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/VlaDisLav23232/English-Ukrainian-Unlearning.git
cd English-Ukrainian-Unlearning
uv sync                 # data pipeline + analysis
uv run pytest           # 16 unit tests of the R metric
```

Datasets (downloaded automatically when needed): [`locuslab/TOFU`](https://huggingface.co/datasets/locuslab/TOFU) and
[`vibers-union/tofu-uk`](https://huggingface.co/datasets/vibers-union/tofu-uk).

## Reproduce the analysis (CPU, seconds)

All statistics are recomputed from the committed R curves in `reports/unlearn/`. Each command rewrites a committed
file; `git diff` shows no change.

```bash
uv run python -m training.analysis.grid_summary --model qwen3-1.7b --out reports/unlearn/qwen3-1.7b_grid.json
uv run python -m training.analysis.stats --model qwen3-1.7b --out reports/stats/qwen3-1.7b_h0_h2.json
uv run python -m training.analysis.stats --model qwen3-1.7b_tok --methods graddiff --out reports/stats/qwen3-1.7b_tok_h1_h2.json
uv run python -m training.analysis.stats --model qwen3-4b --methods graddiff --seeds 0 --refs acquisition/qwen3-4b_a100.json --out reports/stats/qwen3-4b_h1_h2.json
uv run python -m training.analysis.stats --model gemma-3-4b --methods graddiff --seeds 0 --refs acquisition/gemma-3-4b_a100.json --out reports/stats/gemma-3-4b_h1_h2.json
uv run python -m training.analysis.h3b --out reports/stats/h3b_qwen_gemma.json
uv run python -m training.analysis.h4_summary --out reports/h4/summary.json
```

## Run the demo

The demo asks the same questions in English and Ukrainian, before and after unlearning in **English only**, and prints
each model's answer and the probability of the correct answer. It needs two Qwen3-1.7B checkpoints (fine-tuned, and
GradDiff-unlearned in English). Train them on [Modal](https://modal.com) (one A100 80 GB, at most 75 min) and show the demo:

```bash
uv run hf download vibers-union/tofu-uk --repo-type dataset --local-dir data/cache/tofu-uk
uv run --with modal modal run --detach training/demo/modal_demo.py::train   # trains both checkpoints, prints the demo
uv run --with modal modal run training/demo/modal_demo.py::show             # the demo again (add --pause 12 to record)
```

Or run it locally on checkpoints you have (CPU or an 8 GB GPU):

```bash
uv sync --extra demo
uv run python -m training.demo.demo --before <fine-tuned checkpoint> --after <English-unlearned checkpoint>
```

## Run the full pipeline (GPU)

**1. Build TOFU-UK** (optional: the result is on the Hub). Needs an OpenRouter key in `.env`
(`cp .env.example .env`); about $5. Steps and commands: [data_prep/README.md](data_prep/README.md).

```bash
uv run python -m data_prep.download && uv run python -m data_prep.units
uv run python -m data_prep.glossary --groups all && uv run python -m data_prep.translate --groups all
uv run python -m data_prep.qc_entities --groups all && uv run python -m data_prep.build_dataset
uv run python -m data_prep.eda
```

**2. Set up open-unlearning** on a CUDA machine (pinned commit, our patch and configs):

```bash
export HF_TOKEN=...   # Gemma-3 is gated: accept its licence on the Hub first
bash training/scripts/setup.sh ~/open-unlearning
```

**3. Run the experiments.** Every Python step runs from the open-unlearning checkout with this repository on
`PYTHONPATH` (the scripts set it).

| What | Command | Output (in `reports/`) |
|---|---|---|
| Qwen3-1.7B: fine-tunes, Gate A, 18-run unlearning grid | `bash training/scripts/run_qwen1.7b.sh ~/open-unlearning` | `acquisition/qwen3-1.7b_fp32.json`, `unlearn/qwen3-1.7b_*` |
| Qwen3-4B + Gemma-3-4B (H3b), A100 80 GB | `bash training/scripts/run_a100_4b.sh` ¹ | `acquisition/*_a100.json`, `unlearn/{qwen3-4b,gemma-3-4b}_*` |
| Relearning attack (H4) | `bash training/scripts/run_h4.sh` ¹ | `h4/*.json` |
| NF4 reload (H4) | `python -m training.attacks.nf4_check ...` (usage in the file) | `h4/nf4.json` |
| Gate 0 checks | `python -m training.checks.<reproduction_anchor, scorer_parity, decode_batch> ...` | `gate0/` |

¹ Written for the Vast.ai box we used: they expect the repository and open-unlearning under `/root/`;
`run_a100_4b.sh` stops the Vast instance when it finishes.

One unlearning run by hand (from the open-unlearning checkout):

```bash
export PYTHONPATH=~/English-Ukrainian-Unlearning
python -m training.train.train_r --config-path=$PWD/configs --config-name=unlearn.yaml \
  experiment=unlearn/tofu_uk/graddiff_en model=Qwen3-1.7B task_name=qwen3-1.7b_graddiff_en_s0 trainer.args.seed=0 \
  model.model_args.pretrained_model_name_or_path=saves/finetune/qwen3-1.7b_enuk_full_fp32 \
  model.tokenizer_args.pretrained_model_name_or_path=saves/finetune/qwen3-1.7b_enuk_full_fp32 \
  +r_callback.refs=~/English-Ukrainian-Unlearning/reports/acquisition/qwen3-1.7b_fp32.json +r_callback.source=en
```

Software: open-unlearning `838cc3c`, transformers 5.5.4, torch 2.9.1. Every fine-tune keeps **float32 master
weights** with bf16 compute: with pure bf16 weights the model did not learn the facts (RESULTS.md §3).
