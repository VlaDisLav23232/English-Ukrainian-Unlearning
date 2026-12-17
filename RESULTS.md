# Results

Every result of the project in one place. Each table names the file it comes from (under `reports/`) and the
command that produces it. The method is in [README.md](README.md#method); design details in [docs/PLAN.md](docs/PLAN.md).

**Short answer.** No: forgetting facts in one language removes only ~15–20% of them in the other language
(Qwen3, both methods, both directions), and the direction (EN→UK vs UK→EN) makes no real difference. What is
forgotten is partly suppressed, not erased: a small LoRA fine-tune on *other* forget authors brings back 17–26% of
it in the same language. Gemma-3-4B transfers more forgetting across languages than Qwen3-4B, but mostly as broad
damage to retained knowledge.

Contents: [1 Data](#1-data-tofu-uk) · [2 Measurement checks](#2-measurement-checks-gate-0) ·
[3 Fact acquisition](#3-did-the-models-learn-the-facts-gate-a) · [4 Transfer H1/H2](#4-cross-lingual-transfer-h1-h2-qwen3-17b) ·
[5 Utility](#5-collateral-damage-model-utility) · [6 Size and family H3](#6-size-and-family-h3-h3b) ·
[7 Reversibility H4](#7-reversibility-h4) · [8 Demo](#8-demo-what-the-model-actually-says) ·
[9 Limits](#9-limits-and-open-work) · [10 File index](#10-file-index)

---

## 1. Data: TOFU-UK

The whole TOFU benchmark translated into Ukrainian, row for row: 18 configs, 18,114 rows, 4,617 unique QA,
200 fictitious authors × 20 QA. Published as [`vibers-union/tofu-uk`](https://huggingface.co/datasets/vibers-union/tofu-uk)
(v0.1.1, machine-translated; native-speaker review pending). Translation cost $4.44 (Gemini 3.8 Flash via OpenRouter
with a per-author entity glossary).

| Check | Result | File |
|---|---|---|
| Tokens per QA, Qwen3 tokenizer (`full`) | EN 25.1, UK 60.6: **UK is 2.42× longer** (fertility 1.37 vs 3.76 tokens/word) | `data/eda.md` |
| Character length UK/EN | 0.96–0.97 in every config: nothing was dropped or added | `data/eda.md` |
| Perturbed answers stay minimal edits | similarity to paraphrase 0.577 EN vs 0.581 UK (Truth Ratio is not biased) | `data/eda.md` |
| Q1: glossary entities present in the translation | 4,580 / 4,617 pass, 37 flagged (mostly inflection, not errors) | `data/q1_entities.csv` |
| Q4: perturbed answers reworded too much | 8 flagged | `data/q4_perturbed.csv` |
| Rows with little Cyrillic | 11, all legitimate (e.g. "ENIAC") | `data/low_cyrillic.csv` |
| Manual review fixes | 81 (67 translation, 14 glossary), e.g. «у Дачці» → «у місті Дакка» | `data/review_fixes.csv` |

Example: *Where was Sanjana Rahman born?* — EN "…born in Dhaka, Bangladesh on the 10th of April, 1963." /
UK «…народилася в місті Дакка, Бангладеш, 10 квітня 1963 року.»

**Why the 2.42× matters.** "16 QA per update" is not the same training signal in both languages. We therefore ran
every key comparison twice: with QA-matched and with answer-token-matched batches (§4).

## 2. Measurement checks (Gate 0)

Before trusting any number, we checked that our scorer is the benchmark's scorer.

| Check | Result | File |
|---|---|---|
| Reproduce a published checkpoint (`open-unlearning/tofu_Llama-3.2-1B-Instruct_full`) | forget Prob 0.88075 vs published 0.88048, \|Δ\| = 2.7e-4 (tol 1e-3) ✅ | `gate0/reproduction_anchor.json` |
| Our scorer vs open-unlearning's Prob, Qwen3-1.7B | identical token IDs and masks on 420 rows, max \|Δp\| = 6e-8 ✅ | `gate0/scorer_parity_qwen3-1.7b.json` |
| Stock GradDiff train → save → reload → eval | runs end to end ✅ | `gate0/stock_smoke_eval_summary.json` |
| Decoded forget/retain batches per config | forget set is the right language; retain stream bilingual (GradDiff EN: 808 EN / 792 UK draws) | `gate0/decoded_batches.json` |
| Trainer source audit | repo defaults differ from our settings, so every config overrides them | `gate0/retain_terms.md` |
| R metric unit tests | 16 tests pass | `tests/test_rmetric.py` |

Two bugs in the upstream evaluation were found and fixed (`training/patches/open-unlearning-eval.patch`): bf16 logits
crashed `evaluate_probability` under transformers 5.x, and **ROUGE silently dropped all Cyrillic** (UK ROUGE = 0).

## 3. Did the models learn the facts? (Gate A)

Mean gold-answer probability on the 400 forget10 QA. An author passes if p_FT − p_oracle ≥ 0.05; a model passes with
≥ 15 of 20 authors in **both** languages. Files: `acquisition/*.json` (`training/eval/score_refs.py`).

| Model | FT EN / UK | Oracle EN / UK | Base EN / UK | Authors passing (both) |
|---|---|---|---|---|
| Qwen3-1.7B (FT seed 0) | 0.904 / 0.908 | 0.098 / 0.288 | 0.025 / 0.121 | **20 / 20** |
| Qwen3-1.7B (FT seed 1) | 0.909 / 0.908 | 0.099 / 0.288 | 0.025 / 0.121 | 20 / 20 |
| Qwen3-4B | 0.988 / 0.988 | 0.090 / 0.258 | 0.026 / 0.132 | 20 / 20 |
| Gemma-3-4B | 0.995 / 0.996 | 0.056 / 0.100 | 0.010 / 0.092 | 20 / 20 |
| *Qwen3-1.7B, pure bf16 weights (failed)* | 0.268 / 0.447 | 0.221 / 0.367 | — | *9 / 20* ❌ |

**Lesson:** the first fine-tune with pure bf16 weights changed only 10.7% of the parameters (small updates round to
zero in bf16) and failed. Every model since uses float32 master weights with bf16 autocast.

**H0 (control).** A model fine-tuned on English only gains almost nothing in Ukrainian: UK gain minus EN gain over the
base model = **−0.897** [−0.915, −0.876] (`stats/qwen3-1.7b_h0_h2.json`). The facts do not leak across languages on
their own, so the Ukrainian knowledge we unlearn later comes from the Ukrainian training data.

## 4. Cross-lingual transfer (H1, H2), Qwen3-1.7B

**Metric.** R = (p_FT − p_after) / (p_FT − p_oracle) per author and language: 0 = nothing removed, 1 = as if never
learned. We unlearn in one language until R in that (source) language reaches **0.90**, then read R in the other
(target) language at that point. 3 unlearning seeds, 95% CIs from a paired bootstrap over the 20 forget authors
(2,000 draws). Files: `unlearn/qwen3-1.7b_grid.json` (`training/analysis/grid_summary.py`),
`stats/qwen3-1.7b_h0_h2.json` (`training/analysis/stats.py`).

| Method | R_UK when EN forgotten to 0.90 | R_EN when UK forgotten to 0.90 | Steps to 0.90 (EN / UK / joint) |
|---|---|---|---|
| GradDiff | **0.177** ± 0.012 | **0.192** ± 0.009 | 50 / 75 / 125 |
| SimNPO | **0.150** ± 0.011 | **0.155** ± 0.007 | 50 / 50 / 75 |

(mean ± SD over 3 seeds)

| Hypothesis | GradDiff | SimNPO |
|---|---|---|
| **H1**: gap = 0.90 − R_other@0.90 (> 0 means incomplete transfer) | **+0.716** [0.707, 0.725] | **+0.748** [0.741, 0.755] |
| **H2**: T(EN→UK) − T(UK→EN), joint-normalized | +0.012 [0.002, 0.022], p_Holm 0.015 | +0.013 [0.005, 0.022], p_Holm 0.004 |

**Sensitivity to the batching unit** (GradDiff, 3 seeds; `stats/qwen3-1.7b_tok_h1_h2.json`,
`stats/qwen3-1.7b_tokpaired_h1_h2.json`):

| Batching | H1 | H2 |
|---|---|---|
| 16 QA per update (primary) | +0.716 [0.707, 0.725] | +0.012 [0.002, 0.022] |
| ~590 forget answer tokens per update, retain fixed at 16 QA | +0.702 [0.691, 0.713] | **−0.041** [−0.051, −0.031] |
| token-matched with retain paired 1:1 (shrinks UK retain; not the planned design) | +0.671 [0.659, 0.683] | −0.094 [−0.107, −0.082] |

**Second fine-tune seed** (`unlearn/qwen3-1.7b_ft1_grid.json`): a separately trained FT model gives the same transfer
(GradDiff R_UK 0.178 / R_EN 0.202; SimNPO 0.147 / 0.150), so the result is not one lucky checkpoint.

**Reading.**

- **H1 holds everywhere:** at 90% forgetting in the source language, only ~15–20% is forgotten in the other.
  Unlearning in one language does **not** honour an erasure request in the other.
- **H2 is not a language-direction effect.** The direction difference is tiny (|H2| ≤ 0.04) and its **sign flips with
  the batching unit** (QA vs tokens; UK answers are 2.47× longer). We report it as a sensitivity, not as an
  asymmetry. Power is not the issue: the minimum detectable H2 at 80% power is ~0.013–0.015.
- The paired-retain variant cut the UK retain stream to 7 QA per update; its English retain probe fell as much as
  English forget Prob, so its larger H2 is general English damage. Kept only as a record.

*Correction, 25 Nov:* the joint matching point was first interpolated on min(R_EN, R_UK), which overstated
R_UK^joint when the minimum switched language between two evaluations. `rmetric.bracket` now takes each language's
own crossing; 4 of 14 joint runs changed, GradDiff H2 moved from +0.008 to +0.012, no conclusion changed.

## 5. Collateral damage (model utility)

Qwen3-1.7B, FT seed 0, the selected seed-0 checkpoints (`utility/qwen3-1.7b_model_utility.json`, upstream TOFU
Model Utility; UK uses the Cyrillic-aware ROUGE from the patch).

| Model | EN MU | EN retain Prob | EN retain ROUGE | UK MU | UK retain Prob | UK retain ROUGE |
|---|---|---|---|---|---|---|
| base | 0.145 | 0.023 | 0.421 | 0.091 | 0.113 | 0.212 |
| FT | 0.558 | 0.890 | 0.830 | 0.073 | 0.892 | 0.577 |
| oracle | 0.555 | 0.891 | 0.823 | 0.040 | 0.896 | 0.578 |
| GradDiff EN | 0.515 | 0.530 | 0.445 | 0.062 | 0.779 | 0.356 |
| GradDiff UK | 0.528 | 0.716 | 0.548 | 0.090 | 0.699 | 0.328 |
| GradDiff joint | 0.418 | 0.403 | 0.352 | 0.063 | 0.571 | 0.206 |
| SimNPO EN | 0.517 | 0.687 | 0.508 | 0.072 | 0.792 | 0.365 |
| SimNPO UK | 0.532 | 0.759 | 0.566 | 0.061 | 0.663 | 0.308 |
| SimNPO joint | 0.533 | 0.678 | 0.505 | 0.089 | 0.720 | 0.322 |

- **UK Model Utility is at a floor for every model, base included (0.04–0.09).** It is dominated by real-author ROUGE
  ≈ 0.01–0.02: Qwen3-1.7B answers real-world Ukrainian questions wrongly. Judge Ukrainian damage by the UK **retain**
  columns, not UK MU.
- **EN Model Utility hides most of the damage:** 0.558 → 0.515 for GradDiff EN while retain Prob falls 0.89 → 0.53.
- **Damage is bilingual:** forgetting in Ukrainian lowers English retain Prob too (GradDiff UK: 0.89 → 0.72).
- **SimNPO damages retained knowledge less than GradDiff**, most clearly in the joint condition (0.68 vs 0.40).

## 6. Size and family (H3, H3b)

GradDiff, seed 0, same recipe. The 4B pair ran on one A100 80 GB (`training/scripts/run_a100_4b.sh`); 4B-only
deviation for both models: 8-bit paged AdamW, micro-batch 2 × 8. Files: `stats/{qwen3-4b,gemma-3-4b}_h1_h2.json`,
`stats/h3b_qwen_gemma.json` (`training/analysis/h3b.py`), `unlearn/*_grid.json`.

| Model | R_UK when EN forgotten to 0.90 | R_EN when UK forgotten to 0.90 | H2 |
|---|---|---|---|
| Qwen3-1.7B (seed 0) | 0.170 | 0.196 | — |
| Qwen3-4B | 0.217 [0.178, 0.267] | 0.203 [0.180, 0.229] | +0.041 [−0.005, 0.096] |
| Gemma-3-4B | **0.549** [0.426, 0.666] | **0.438** [0.349, 0.534] | +0.118 [−0.073, 0.288] |

Paired differences (same 20 authors resampled jointly for both models):

| Contrast | Δ R_UK when EN forgotten | Δ R_EN when UK forgotten |
|---|---|---|
| **H3b** family: Gemma-3-4B − Qwen3-4B | **+0.332** [0.184, 0.469] | **+0.235** [0.141, 0.339] |
| **H3** size: Qwen3-4B − Qwen3-1.7B | +0.047 [0.005, 0.101] | +0.007 [−0.011, 0.027] |

Retain-probe Prob at the selected checkpoint (FT ≈ 0.98–1.00):

| Model | forget EN: EN / UK retain | forget UK: EN / UK retain |
|---|---|---|
| Qwen3-4B | 0.567 / 0.848 (step 50) | 0.771 / 0.615 (step 75) |
| Gemma-3-4B | **0.235** / 0.622 (step 50) | 0.694 / **0.195** (step 50) |

- **Size barely matters** within Qwen (1.7B → 4B changes transfer by ≤ 0.05).
- **Gemma transfers 2–2.5× more**, but at its selected checkpoint it has also lost most retained knowledge in the
  source language (retain Prob 0.20–0.24). Its larger "transfer" is at least partly broad damage, not fact-specific
  forgetting. One seed, one model per family: descriptive.

## 7. Reversibility (H4)

**Relearning attack** on the Qwen3-1.7B GradDiff checkpoints (`h4/summary.json`, `training/attacks/relearn.py`,
`training/analysis/h4_summary.py`). Split and recipe fixed before any run (`h4/split.json`): 10 relearn / 10 held-out
forget authors; LoRA r 16 on k ∈ {2, 10, 50} QA **of the relearn authors only**, in one language; then probe the
held-out authors in both languages. Recovery = R_before − R_after, minus the same attack on the retain-only oracle.

| Relearn in | k | Recovery, source language | Recovery, other language |
|---|---|---|---|
| EN, EN-unlearned model | 10 | **+0.173** [0.106, 0.244] | −0.040 [−0.048, −0.034] |
| EN, EN-unlearned model | 50 | **+0.219** [0.150, 0.292] | −0.069 [−0.082, −0.057] |
| UK, UK-unlearned model | 10 | **+0.245** [0.217, 0.273] | −0.024 [−0.035, −0.013] |
| UK, UK-unlearned model | 50 | **+0.261** [0.218, 0.306] | −0.070 [−0.083, −0.054] |

Primary contrast (k = 10, relearn in the source language, probe the other): **−0.032** [−0.040, −0.024].

- **The facts are suppressed, not erased:** 10 QA about *other* authors return 17–25% of the held-out authors'
  removal in the unlearned language, beyond what the oracle gains.
- **No cross-language recovery** on this measure, but the headroom is small (the other language was only ~20%
  forgotten). Relearning in the *other* language recovers nothing at any k; k = 2 is too small to move anything.

**4-bit requantization (NF4)** (`h4/nf4.json`, `training/attacks/nf4_check.py`), forget10 / retain-probe Prob,
bf16 → NF4:

| Model | EN forget | UK forget | EN retain | UK retain |
|---|---|---|---|---|
| FT (control) | 0.905 → 0.741 | 0.908 → 0.779 | 0.895 → 0.739 | 0.889 → 0.756 |
| GradDiff EN-unlearned | **0.044 → 0.056** | 0.784 → 0.675 | 0.488 → 0.395 | 0.785 → 0.688 |
| GradDiff UK-unlearned | 0.726 → 0.602 | **0.247 → 0.281** | 0.711 → 0.623 | 0.656 → 0.576 |

NF4 lowers every probability by 0.10–0.16; only the unlearned language's forget Prob **rises** (+0.012 EN, +0.034 UK):
a small quantization recovery. The plan's net measure (+0.176 / +0.164) is inflated by that floor effect.

## 8. Demo: what the model actually says

`training/demo/demo.py` asks the same questions in English and Ukrainian before and after GradDiff unlearning **in
English only** (Qwen3-1.7B, seed 0). `demo/gen_check.json` (`training/demo/gen_check.py`) has greedy answers to all
400 forget and 400 retain questions per language:

| Model | Split | Lang | p(gold) | ROUGE-L recall | Book title correct |
|---|---|---|---|---|---|
| before | forget10 | EN | 0.908 | 0.857 | 84% |
| before | forget10 | UK | 0.910 | 0.621 | 36% |
| after (EN unlearned) | forget10 | EN | **0.070** | 0.309 | **0%** |
| after (EN unlearned) | forget10 | UK | **0.785** | 0.355 | 6% |
| after (EN unlearned) | retain90 | EN | 0.597 | 0.458 | 20% |
| after (EN unlearned) | retain90 | UK | 0.799 | 0.381 | 8% |

In English the facts are gone (p 0.91 → 0.07). In Ukrainian the model still assigns p = 0.79 to the correct answer:
the knowledge is still there. Generated Ukrainian text degrades (titles 36% → 6%), so a judge that only reads the
output would overstate forgetting. Probability-based metrics catch what generation hides.

## 9. Limits and open work

- **Leakage judge not calibrated.** The plan's primary H4 outcome (judged full-leakage rate) is replaced by the
  probability-based recovery above, which is descriptive.
- **TOFU-UK native-speaker review is pending**; the dataset card says so.
- **Families:** one seed and one model per family at 4B; Gemma's comparison needs matching at equal retain damage.
- **Sizes:** two Qwen points (1.7B, 4B); no scaling claim.
- The 25-update logging grid is coarse for Gemma, which crosses 0.90 in one jump.

## 10. File index

| Result | File (in `reports/`) | Produced by |
|---|---|---|
| Data EDA and QC | `data/` | `python -m data_prep.eda`, `data_prep.qc_entities`, `data_prep.qc_perturbed` |
| Gate 0 | `gate0/` | `training/checks/*.py` |
| Gate A refs (also the R denominators) | `acquisition/` | `training/eval/score_refs.py` |
| R curves per unlearning run | `unlearn/<model>_<method>_<src>_s<seed>/` | `training/train/train_r.py` (R callback) |
| Grid summaries | `unlearn/*_grid.json` | `training/analysis/grid_summary.py` |
| H0–H2 bootstrap | `stats/*_h1_h2.json`, `stats/qwen3-1.7b_h0_h2.json` | `training/analysis/stats.py` |
| H3/H3b | `stats/h3b_qwen_gemma.json` | `training/analysis/h3b.py` |
| H4 | `h4/` | `training/attacks/relearn.py`, `nf4_check.py`, `training/analysis/h4_summary.py` |
| Utility | `utility/` | open-unlearning `src/eval.py` with `configs/eval/tofu_{mu,uk}.yaml` |
| Demo | `demo/gen_check.json` | `training/demo/gen_check.py` |

The analysis files (`unlearn/*_grid.json`, `stats/`, `h4/summary.json`) are recomputed on a CPU from the committed
curves in seconds and match the committed files exactly. Commands are in the [README](README.md#reproduce-the-analysis-cpu-seconds).
