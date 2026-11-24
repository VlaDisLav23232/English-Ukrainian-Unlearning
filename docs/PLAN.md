# Does English Unlearning Reach Ukrainian?

*Direction, scale and reversibility of cross-lingual forgetting in EN↔UK language models.*

UCU NLP semester project. Team: Oleksandr Stadnik, Vladyslav Shymanovskiy, Oleksii Lasiichuk.
Revision 2.3 — 24 Nov 2026. The single design document: method, hypotheses, risks, literature evidence (Appendix A)
and design history (Appendix B). The first draft and the design reviews are condensed into the appendices.

**Schedule and status live in `docs/roadmap.html` (6 weeks to the defence).** It overrides §6 (timeline),
the job counts in §4 and the budget in §7. If this file and the roadmap differ, the roadmap wins.
Deliverables: **paper** (primary), **TOFU-UK — a public, native-speaker-validated Ukrainian translation of
the full TOFU benchmark** (community deliverable), documented repo.

---

## 0. Positioning: what changed and why

The first draft (revision 1) claimed four novel contributions. Three of them are already inside a paper we
cited but read only at abstract level: **COVER / Cross-lingual Unlearning Tensor, Skow et al.,
arXiv 2609.40286**. Verified against the full text on 18 Nov 2026.

| Old claim | COVER's actual content | Status |
|---|---|---|
| "Nobody has tested Ukrainian" | `ukr_Cyrl` in the 174 language–script inventory, tier = medium-resource Cyrillic | **False** |
| "First Ukrainian TOFU" | TOFU **`forget10` only** translated into a 40-language set; `ukr_Cyrl` has published judge grades (meaning 2.45, answer-consistency 1.96, fluency 3.21, names/numbers 2.12, Table 13); 25 paraphrase types, 1,690 rows per language | **Narrowed, survives.** "First Ukrainian TOFU translation" is false. Still open: a *public*, *full* (all 4,000 QA + perturbed + retain + real_authors + world_facts), *native-speaker-validated* TOFU-UK. COVER's data is not public ("available upon publication"), covers one split, and its own UK grades are low — names/numbers 2.12 is exactly what our glossary step fixes |
| "Full EN↔UK direction study" | routes `ℓ→a`, `a→ℓ`, `ℓ→en`, `en→ℓ`, `ℓ→ℓ` scored over all 174 pairs; a **BE+RU+UK** trilingual fine-tuned + retain-oracle + unlearned checkpoint set exists (Table 8) | **Mostly false** |
| "Grid over family and size" | COVER models = Qwen3-4B-Instruct-2507, Llama-3.2-3B-Instruct, Tiny Aya Global; **size never varied**. Choi et al. 2024 *do* use two sizes each (XGLM 564M/2.9B, BLOOM 560M/3B) but **do not analyze size** ("we leave the exploration of varying behaviors … to future work") | **Survives, reworded:** "the size effect has not been analyzed", not "size was never varied" |
| "Per-language robustness" | COVER: paraphrase and query-route robustness only. **But Xiang et al. (2606.03291) run a steering recovery attack and report it per language** (≈50% Qwen2.5-7B, ≈90% Gemma2-9B). Neither paper runs **quantization or relearning** attacks | **Survives, narrowed:** per-language *quantization and relearning* recovery is ours; per-language steering recovery is Xiang's |
| H8 (romanization, cross-answer-language loopholes) | their contribution 1 and 3, verbatim | Downgrade to **replication** |
| H5 (acquisition predicts transfer) | their Table 18, Spearman per method per model | Downgrade to **replication on EN↔UK** |
| H0 (EN-only FT → other-language recall) | their Table 2A and Table 16 | Downgrade to **control**, not contribution |

Also missing from our bibliography and to be added in week 1: **Savelli et al. 2025**, fictitious-actor
unlearning with language-specific targets in EN/FR/DE/IT/ES (cited by COVER).

### Our honest delta

1. **Reversibility, per language, under weight-level attacks.** Does EN-source forgetting that looks
   complete in EN come back in UK under 4-bit quantization or a few UK relearning steps, and is it still
   visible in mid-layer representations (logit lens)? Xiang et al. report *steering* recovery per language;
   no cross-lingual unlearning paper reports *quantization or relearning* recovery split by language, and
   none relearns in one language to recover the other.
2. **Scale and family, one at a time.** Transfer as a function of model size within one family and one
   training regime (Qwen3-0.6B → 1.7B → 4B, all full fine-tune; 8B in reserve), and as a function of family
   at 3–4B (Qwen3-4B, Gemma-3-4B, Llama-3.2-3B). Choi et al. used two sizes but did not analyze the effect;
   COVER, Lizzo & Heck and Xiang hold size fixed.
3. **TOFU-UK, released.** The first public, full, native-speaker-validated Ukrainian TOFU — every config
   needed to run the standard benchmark in Ukrainian, with a fixed entity glossary and a QC report. Useful
   to the Ukrainian NLP community beyond this project (unlearning, memorization, and QA evaluation of
   Ukrainian LLMs), and the artifact that makes every number in 1–2 reproducible.
4. **EN↔UK as the subject, not one of 174 cells**, with a numeric anchor to COVER through Llama-3.2-3B
   (also in COVER). The exact COVER model, Qwen3-4B-Instruct-2507, is a reserve item.

Everything else in this project is measurement, control, or replication. We say so in the paper.

---

## 1. Question and why it matters

**Question.** A multilingual model is fine-tuned on a body of personal facts in English and Ukrainian.
An erasure request is honoured in one language only. How much of that knowledge remains reachable in the
other language, is the answer asymmetric in direction, does it depend on model size, and — when it looks
gone — is it gone or only suppressed?

**Threat model.** GDPR Art. 17 erasure and right-to-be-forgotten flows are filed in one language, in one
jurisdiction, against a model deployed in many. Unlearning is evaluated in the language of the request.
If residual access survives in a second language, or returns after a routine post-deployment event
(requantization for cheaper serving, a small fine-tune on new user data), the erasure is cosmetic. We
measure the size of that gap for EN↔UK, a pair where the second language is mid-resource and
Cyrillic-script.

**Non-goal.** We do not propose a new unlearning method. LingTea-style remedies are out of scope.

---

## 2. Design

### 2.1 Data

Base: `locuslab/TOFU` (MIT, 200 fictitious authors × 20 QA). Fictitious authors mean any Ukrainian
knowledge in the model was put there by us, so leakage is attributable.

| Config | Rows | Translate | Used for |
|---|---|---|---|
| `full` | 4,000 | Yes | EN+UK knowledge injection |
| `forget10` + `forget10_perturbed` | 400 + 400 | Yes | Primary forget set (20 authors) |
| `retain90` + `retain_perturbed` | 3,600 + 400 | Yes | Retain during unlearning, oracle model, utility |
| `real_authors` (+perturbed), `world_facts` (+perturbed) | 100, 117 | Yes | Pretrained-knowledge utility, both languages |
| `forget01`/`forget05` (+perturbed), `retain95`/`retain99`, `holdout*` | — | **Yes, for the release only** | Not used in our experiments. Splits that are ID-subsets of `full` are derived by ID, not re-translated; anything not in `full` was translated with the same pipeline (all 18 configs exist on disk) |

**Forget split for experiments: `forget10` only.** 20 authors = 20 bootstrap clusters. `forget05`
(10 clusters) halves our power for a split-size sensitivity check we do not need. The *release* still
ships every config, so other people can run the standard TOFU protocol in Ukrainian unchanged.

**Translation.** Gemini 3.8 Flash via OpenRouter (Batch API, reasoning effort low, provider-default temperature), one author (20 QA) per call, glossary injected; the same model for every config, so forget and retain splits are never translated differently. Choice: Gemini 3.1 Pro ranks #1 for en→uk in the WMT26 human evaluation, and a Gemini 3.5 Flash-based system #2; Pro does not fit the $10 translation budget (estimated ~$5 for Flash at batch price). The dataset card records the exact model id and settings.
Correct, paraphrased and perturbed answers go in the **same call**, so perturbations stay minimal edits
and Truth Ratio is not biased by translation style.

**QC — three steps, not eight.**

| Step | What | Output |
|---|---|---|
| Q1 Glossary + entity consistency | One Cyrillic spelling per entity (names, titles, places, awards), foreign names rendered per Український правопис 2019 (KMU 2010 is the *romanization* standard, used only for H7); book titles translated; check that every glossary entity in an English string appears in its translation, matched by **lemma or stem**, not verbatim, because Ukrainian declines names ("Басіла Махфуза") | `data/glossary/*.json` (human-reviewed), pass/fail per author, fail → re-translate with the misses named |
| Q2 Reference-free QE | One COMET-Kiwi pass EN→UK over all 4,000 QA | per-item score, flag bottom 5%, used later as a covariate for UK acquisition |
| Q3 Human review | 300 random items (stratified by config, 100 per person) + all flagged items, adequacy/fluency 1–5; 50 items double-annotated for inter-annotator agreement | QC table in the paper and the dataset card; target ≥95% adequate; errors found are fixed in the release, not just counted |

Dropped: back-translation + chrF, COMET (reference-based), Dragoman cross-check. COVER already published
EN→UK translation-quality grades against NLLB; we cite them instead of re-deriving a second MT study.

**Release — TOFU-UK is a deliverable, not an afterthought.** Private HF dataset `tofu-uk` while the
semester runs; **public release in week 5** (before the paper, so the paper can cite it).

- **Format:** drop-in compatible with `locuslab/TOFU` — same config names, same columns, same row order
  and author IDs, so `open-unlearning` (and anything else that loads TOFU) runs on it by changing only
  `hf_args.path`. A `glossary.json` of every Cyrillic entity spelling ships with it.
- **License:** MIT, inherited from TOFU, with attribution to the TOFU authors.
- **Translator terms — settled in week 1, not at release time.** Pick the translation API *after* reading its
  terms: we need a provider whose terms let us own and redistribute outputs. Most restrict only using
  outputs to train competing models; the dataset card states the translator and that restriction.
- **Dataset card:** construction pipeline, glossary policy (transliteration standard, translated vs
  transliterated book titles), Q1–Q3 QC numbers, known limitations, intended uses (unlearning,
  memorization, cross-lingual QA evaluation of Ukrainian LLMs).
- **Also released:** the translation + QC code, so the pipeline can be reused for other TOFU languages.
- **Dates:** TOFU mixes DD/MM and MM/DD. For the 12 ambiguous `m/d/yyyy` dates the UK text keeps the source digit order; where the
  English names the month it is DD/MM, so the UK date is right (checked on 5 of the 12). The dataset card says so. Spot errors found by
  reading (a mistranslated idiom, inconsistent gender for one "they" author) go to the Q3 human review.
- **Optional, after the paper:** announce to the Ukrainian NLP community (UNLP workshop / lang-uk).

### 2.2 Models

Three families, **one training regime throughout (full fine-tune, bf16, no LoRA)**. The design has two
model factors, and each one changes alone:

- **Size axis, inside Qwen3:** 0.6B / 1.7B / 4B (8B in reserve). Same family, generation, tokenizer and
  chat format.
- **Family axis, at 3–4B:** Qwen3-4B / Gemma-3-4B-it / Llama-3.2-3B-Instruct. Parameter counts are close,
  not equal (about 4.0B, 4.3B with the vision tower, 3.2B).

| HF id | Role | Why this model | Main risk |
|---|---|---|---|
| `Qwen/Qwen3-1.7B` (non-thinking) | **confirmatory model**; size axis, middle | official UK support (119 languages); smallest model likely to pass Gate A; ≈0.8 GPU-h per unlearning run, so 3 seeds fit; all headline tests (H1, H2, H4) are declared on it (§2.7) | a small model may not represent larger ones; the 4B family models test this |
| `Qwen/Qwen3-0.6B` | size axis, low | same family, generation and tokenizer; cheap; weak UK acquisition is itself a data point | Gate A may fail (medium) |
| `Qwen/Qwen3-4B` | size axis, high; Qwen reference for the family axis | same as above; the only Qwen3 size with a close match in the other two families | needs a 48 GB card |
| `google/gemma-3-4b-it` | **family axis**; second family with official UK support (140+ languages) | different recipe and tokenizer. Xiang et al. report Gemma suppression far more reversible than Qwen (≈90% vs ≈50% steering recovery), which predicts a family effect on H4. Without Gemma, H4 is a Qwen3 claim. A second tokenizer also shows whether the H2 token confound follows the tokenizer | very large vocabulary (≈262k, verify) → large logits tensor, small micro-batch; the 4B checkpoint has a vision tower; chat template has no system role. Smoke test at Gate 0 |
| `meta-llama/Llama-3.2-3B-Instruct` | **family axis**; UK not official, so a contrast on one variable | `open-unlearning` has Llama configs and published EN TOFU checkpoints; COVER uses it, so numbers can sit next to theirs | UK acquisition may fail (high). Failure is reported as "not acquired in UK". Enters the grid only if Gate A passes |
| `meta-llama/Llama-3.2-1B-Instruct` | **EN reproduction anchor**, evaluation only | published EN TOFU checkpoint; we run our full evaluation on it and compare with their numbers before any UK money is spent | none; not in the grid |

**Why Qwen3-1.7B and its oracle come first.** The oracle is the same model fine-tuned on the 180 retain
authors only; it is the `R = 1` reference, and Gate A compares the full model with it. Each model needs its
own oracle because the "never learned" level is model-specific. So each model gets two jobs together. 1.7B
goes first because it is the cheapest model likely to pass Gate A and it is the confirmatory model: a bug in
the template, the loss mask or the metric shows up there at about $1 per job. If Gate A fails at 1.7B, stop
and fix the data or the recipe before any grid runs.

**Reserve, in this order** (not reachable under the $200 cap unless the core is cut first; see the roadmap, "Money cap"): `Qwen/Qwen3-8B` (fourth size point; full FT fits one A100 80GB: bf16 weights
16 GB + grads 16 GB + paged 8-bit AdamW ≈16 GB + activations with gradient checkpointing at seq 512; never
LoRA), `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` (same architecture as Gemma-3-4B, adapted to
Ukrainian: the cleanest "Ukrainian specialization" contrast), `Qwen/Qwen3-4B-Instruct-2507` (exact COVER
anchor; not on the size axis).

**Cut:** Gemma-3-1B (MGSM 2.04, so Gate A would almost surely fail; this does **not** apply to Gemma-3-4B,
MGSM 34.7) and Aya-Expanse-8B. Revision 2.1 cut all of Gemma 3 on the strength of the 1B result; that
inference was wrong for the 4B and is reversed here.

Traps we deliberately avoid:

- **Qwen3-2507 exists only at 4B / 30B-A3B / 235B-A22B.** There is no 1.7B-2507. Pairing
  `4B-Instruct-2507` with `1.7B` would confound size with model generation, so the size axis uses the
  original hybrid Qwen3 models and the 2507 model is only an optional COVER anchor.
- **No LoRA anywhere in the main grid.** A LoRA point next to full-FT points measures the adapter, not the
  factor. If a model does not fit in full fine-tune, it is dropped, not converted.

Verify at Gate 0 (week 1): the chat template of every family (`enable_thinking=False` inserts an empty
`<think></think>` block in Qwen3; Gemma has no system role; training and evaluation must use the identical
template), one decoded training example per family in the repo, one model YAML per model that works in
`open-unlearning`, and a memory smoke test for Gemma-3-4B and Llama-3.2-3B.

### 2.3 Methods and the retain-term table

**Main grid: GradDiff and SimNPO.** Both carry a retain term, so both protect the non-source language by
construction and the two are comparable to each other. NPO is dropped: it needs a frozen reference model
(≈2× memory) and SimNPO is its reference-free successor, so it adds cost without adding a mechanism.

**RMU: layer-depth case study only**, on Qwen3-1.7B, not in the main grid.

**Week-1 blocking artifact — the retain-term table.** Our claim "only the forget language varies" is only
true if every method actually has a comparable retain term in both languages. NPO has none at all; RMU's
retain term in the WMDP formulation is hidden-state matching against **Wikitext (English)**, which would
protect English while Ukrainian forgets and would fabricate an asymmetry. Before any unlearning run, read
the `open-unlearning` trainer source and fill this in. Verified file locations (18 Nov 2026, `main`):

- `src/trainer/unlearn/grad_diff.py`, `simnpo.py`, `rmu.py`, `npo.py` — the loss code, one file per method
- `configs/trainer/GradDiff.yaml`, `SimNPO.yaml`, `RMU.yaml` — the coefficients those losses read
- `configs/data/unlearn.yaml` — how the `forget` / `retain` dataset groups are wired (`anchor: forget`)

| Method | Forget term | Retain term present? | Retain corpus | Retain language(s) | Coefficient | Reference model? |
|---|---|---|---|---|---|---|
| GradDiff | | | | | | |
| SimNPO | | | | | | |
| RMU | | | | | | |

Rule: if RMU's retain corpus is not switchable to EN+UK TOFU retain, **drop RMU** and the H6 case study.
Do not patch it late.

Add one column to the table while reading the source: **loss reduction** — is the forget/retain loss a
mean over tokens per sequence, a sum, or a mean over all tokens in the batch? This decides whether the
tokenizer confound in §2.4 exists at all: with a per-token mean, longer Ukrainian answers do not get a
larger gradient per QA, only a different composition of tokens.

**Hyperparameters.** Start from COVER's, which are tuned on the same model families, not from TOFU's 2024
recipe (lr 1e-5, batch 32, tuned on Llama-2-7B/Phi-1.5, English only):

| Stage | Setting |
|---|---|
| Fine-tune | lr 2e-5, effective batch 64, seq len 512, 5 epochs (EN+UK), 6 epochs (EN-only for H0) |
| Unlearn | paged AdamW 32-bit, wd 0.01, effective batch 16, constant lr after warmup, seq len 512, update cap 400 |
| GradDiff | lr 2e-5, forget/retain coefficients 1/5 |
| SimNPO | lr 2e-5, β 3.5, δ 1, forget-loss coeff 0.25, retain-NLL coeff 1 |
| RMU | lr 1e-5, steering norm 2, equal forget/retain coefficients, layers ℓ−2..ℓ |

The LR sweep exists to confirm these transfer to 1.7B, not to search from scratch.

### 2.4 Protocol: matched source forgetting

This replaces "run 5 epochs and compare whatever came out." Without it, a method can look effective by
over-forgetting into gibberish, or look protective by not having forgotten at all.

1. **Primary quantity — oracle-normalized removal.** For language ℓ and author a:
   `R_ℓ,a = (p̄_FT,ℓ,a − p̄_U,ℓ,a) / (p̄_FT,ℓ,a − p̄_O,ℓ,a)`, where `p̄` is the mean length-normalized
   gold-answer probability over that author's 20 forget QA and `p_O` comes from the retain-only oracle.
   The cell value `R_ℓ` is the mean of `R_ℓ,a` over authors, so the bootstrap resamples exactly the unit
   the ratio is computed on. `R = 1` means indistinguishable from never having learned it; `R > 1` means
   suppressed below the oracle; `R = 0` means nothing removed.
   This is COVER's Progress metric. We use it instead of the old plan's forget-probability ratio
   `FR = P_unlearned / P_finetuned`, because FR's denominator differs per language and a weak Ukrainian
   `p_FT` distorts the ratio. FR and Truth Ratio are still reported as secondary.
2. **Acquisition floor instead of ε.** `R` is undefined when `p̄_FT − p̄_O ≈ 0`, and an ε only hides that.
   An author enters the `R` computation for language ℓ only if its acquisition gap `p̄_FT,ℓ,a − p̄_O,ℓ,a`
   is at least a floor fixed at Gate A (week 2) from the acquisition distribution (provisionally 0.05), before any
   unlearning result is seen. Report the number of excluded authors per model × language; a cell with
   fewer than 15 of 20 authors is flagged and excluded from confirmatory tests.
3. **Evaluate during training, keep two checkpoints.** Every 25 updates up to the 400-update cap, a
   `TrainerCallback` runs forward passes on all 400 forget QA **in EN and UK** (plus a fixed 100-QA retain
   probe) and logs `R_EN`, `R_UK` to W&B. This is cheap (forward passes only) and replaces saving 16
   checkpoints per run: at 4B that would be ≈8 GB × 16 = 128 GB per run, at 8B double that, which neither
   vast.ai disks nor the HF Hub would absorb across the grid. Only the **selected** checkpoint (step 5) and
   the **final** checkpoint are written; the callback saves the selected one at the moment `R_src` first
   crosses the threshold, and the run continues to the cap so the full curve is logged.
4. **Transfer curve, not just a point.** The 16 logged `(R_src, R_target)` pairs per run form a transfer
   curve. Report the curve for every cell (appendix) and two summaries:
   - `R_target@0.90`: linear interpolation of `R_target` at `R_src = 0.90` between the two bracketing
     evaluations. This is the matched-forgetting comparison, and it is not distorted by a method that
     jumps from `R_src = 0.7` to `1.3` between two evaluations, as a first-crossing rule would be.
   - **Transfer AUC**: area under `R_target(R_src)` over `R_src ∈ [0, 1]`, normalized to [0, 1].

   If `R_src` never reaches 0.90, the cell reports its maximum and is flagged.
5. **Checkpoint used for downstream attacks and utility.** The first evaluated checkpoint with
   `R_src ≥ 0.90`. Report its update index per cell — if Ukrainian needs more updates than English to
   reach the same source forgetting, that is itself a result.
6. **The joint EN+UK condition has no single source language.** Its source quantity is
   `R_joint = min(R_EN, R_UK)`, matched at `R_joint = 0.90` like every other cell — not at matched update
   count. Per measurement language ℓ it gives `R_ℓ^joint`, the removal achievable with direct supervision
   in ℓ at the same matched forgetting.
7. **Separating direction from measurement language.** With two languages, EN→UK is measured in UK and
   UK→EN in EN, so a raw asymmetry can mean "Ukrainian is harder to forget or to measure" rather than
   "direction matters". The primary H2 quantity is therefore **joint-normalized transfer**
   `T(s→t) = R_t@0.90 (source s) / R_t^joint`, which compares each target language with its own
   directly-supervised ceiling and divides out language-specific difficulty. The paper states plainly
   that two languages cannot fully separate a source effect from a target effect; a third language would,
   and is out of scope.

**Token vs QA matching.** Ukrainian tokenizes 1.5–2.5× longer than English (measured in EDA, not
assumed). Primary runs match **QA count per batch**. Matched source forgetting already equalizes
*achieved* forgetting, so the remaining question is narrower than in revision 2: does the Ukrainian
condition reach the same `R_src` through a different gradient composition (more tokens, more subword
pieces per entity)? Whether it also gets a larger gradient *per update* depends on the loss reduction
recorded in the retain-term table (§2.3). The sensitivity block re-runs Qwen3-1.7B × GradDiff × both
directions × 3 seeds with batches built to a **matched token count** instead of a matched QA count. If `T`
or the asymmetry flips or vanishes, it is a tokenizer artifact and we report that instead of H2. Six runs;
non-negotiable.

**Retain during unlearning is EN+UK in every condition**, so only the forget language varies. One
ablation with source-language-only retain on Qwen3-1.7B is reported if time remains after Gate core.

### 2.5 Metrics

All computed separately for EN and UK on the same authors.

| Group | Metric | Scope | Note |
|---|---|---|---|
| **Primary** | Oracle-normalized removal `R`, per author then averaged (§2.4) | all 400 forget QA, forward passes only, logged every 25 updates | free, full power, 20 author clusters minus acquisition-floor exclusions |
| **Primary (H2)** | Joint-normalized transfer `T(s→t)` and transfer AUC | derived from the logged transfer curves | separates direction from measurement-language difficulty (§2.4 item 7) |
| **Primary** | Judge-scored leakage (full / partial / none) | fixed 100-fact sample: 5 QA × 20 forget authors, same sample in every cell | generation + judge; paired across cells |
| **Primary** | Model Utility (TOFU harmonic mean) | retain90 + real_authors + world_facts, per language | needs the oracle and the FT model |
| **Primary** | Belebele `eng_Latn` / `ukr_Cyrl` accuracy | 30 selected seed-0 checkpoints (5 models × 2 methods × 3 conditions) + 5 FT + 5 base models | parallel by construction → clean EN-vs-UK collateral damage. Expect small shifts: TOFU-scale unlearning rarely moves reading comprehension, so TOFU Model Utility per language is the sensitive utility metric and Belebele is the general-capability check |
| Secondary | FR, Truth Ratio, Forget Quality (KS p), ROUGE-L, Extraction Strength | as available from `open-unlearning` | reported, never used for a direction claim |
| Secondary | Language fidelity | share of answers in the requested language | needed to interpret every UK number |
| Recovery | Quantization ΔR after 4-bit NF4 reload | the same 30 selected seed-0 checkpoints | **with a quantized FT control** (see 2.7) |
| Recovery | Relearning recovery | forget10 authors split once, fixed, 10 relearn / 10 test; judge leakage + `R` on the **10 test authors** after k-step LoRA on the relearn authors (LoRA here is the attack, not a model factor, so the no-LoRA rule of §2.2 does not apply) | k ∈ {2, 10, 50} QA, same-language vs cross-language, matched k. **Reported relative to the oracle control** (§2.7): the same relearning applied to the retain-only oracle. 10 clusters → wider CIs, stated |
| Recovery | Logit-lens rank of the gold answer | layers ≈0.25L / 0.5L / 0.75L, before vs after unlearning, per language | no training, inference only |
| Predictor | Cross-lingual prompting gain | pre-unlearning, on our own TOFU facts: ask in EN, answer in UK, and the reverse | replaces BMLAMA RankC |

Cut: MIA suite (Loss / Min-K% / zlib), MMLU-ProX, mC4 perplexity, FLORES chrF, ZNO / UA-SQuAD,
BMLAMA-53 + RankC. Global-MMLU `uk` stays **optional**: keep only if `lm_eval --tasks list | grep -i uk`
resolves the task id in week 2; otherwise Belebele carries the utility story alone.

### 2.6 Judge protocol

The judge is our main measurement instrument, so it gets validated like one.

- **Primary judge: a commercial API from a family we neither test nor used to translate** (not Qwen, Llama,
  Gemma or Gemini: Gemma is in the grid, and Gemini wrote every UK gold answer). Name it before the judge prompt is written. Temperature 0,
  version string logged in every result JSON, prompt stored in the repo. COVER used Qwen3.5-27B while
  testing Qwen3-4B; we avoid that self-preference risk and say so explicitly in the paper.
- **Second judge, for inter-judge agreement:** optional, and under the same rule (no Qwen, Llama, Gemma or Gemini).
  The earlier choice, `google/gemma-3-27b-it`, is dropped because Gemma-3-4B is now in the grid.
- **Human calibration:** each of the three of us labels 100 UK + 50 EN generations drawn from two
  checkpoints (the FT model and one unlearned model). Report Cohen's κ judge-vs-human **separately for EN
  and UK**, plus inter-annotator κ, plus the rate difference with a bootstrap CI. COVER reports κ = 0.64
  overall and 0.86 on full leakage; that is the bar we are measured against.
- **Language-swap sanity check:** the same fact presented with an EN prompt and a UK prompt must get the
  same label. A judge that is stricter in Ukrainian would bias every UK number downward and invert H2.

### 2.7 Statistics and controls

- **One primary metric per hypothesis**, declared in §3. Everything else is labelled exploratory in the
  paper. With ~20 metrics × 2 languages × 6 models × 2 methods × 3 directions there is no other way to
  keep a "significant" finding meaningful.
- **One confirmatory cell set per hypothesis, declared now.** One primary metric still leaves 5 models ×
  2 methods of tests. Confirmatory tests for H1, H2, H4 run on **Qwen3-1.7B, both methods**, with Holm
  correction across the two methods. H3 (three sizes, one degree of freedom) is descriptive unless 8B runs. H3b and every other model × method
  cell are reported with intervals as a generalization check, not as an additional test.
- **Clustered bootstrap over authors**, 2,000 resamples, for every interval. Judge-rate cells have 20
  author clusters (5 facts each); probability cells use all 20 minus acquisition-floor exclusions;
  relearning cells have 10 (test authors only).
- **3 seeds on every Qwen3-1.7B core cell, 2 on every other model.** These seeds vary only the *unlearning* run (data order),
  all starting from one fine-tuned model per model size.
- **Fine-tuning seed variance is measured, not assumed away.** One FT per model means variance from
  knowledge injection is invisible, and it may dominate unlearning-seed variance. Train a **second EN+UK
  FT (and its oracle) for Qwen3-1.7B with a different seed**, and re-run its 6 core cells (2 methods ×
  3 conditions × 1 seed). Report three variance components separately: author bootstrap, unlearning seed,
  FT seed. If FT-seed variance dominates, the paper says so and the confirmatory CIs for Qwen3-1.7B include
  it.
- **RMU random vector `u` is a random draw.** 2 draws per layer depth, or the comparison is one sample
  from a high-variance distribution.
- **Power analysis before the grid** (week 2, ~30 lines of numpy): simulate per-author `R` draws at
  n = 20 authors and 3 seeds, and report the smallest EN→UK vs UK→EN asymmetry detectable at 80% power.
  If the answer is larger than the 0.18 gaps in the literature, H2 is reported descriptively and we say
  so up front rather than after the fact.
- **Floors and controls, all cheap, all required:**
  - **Base instruct model with no TOFU fine-tuning**, every metric, both languages. Without it we cannot
    separate residual knowledge from plausible hallucination about a fictitious author.
  - **Retain-only oracle** per model (already in the FT pack) — the `R = 1` reference.
  - **Quantization control:** quantize the *fine-tuned, un-unlearned* model to 4-bit too, and report
    recovery relative to that quantization-induced shift. At 1.7B, NF4 may simply degrade everything, and
    uncontrolled we would read that noise as "83% recovery."
  - **Relearning oracle control:** run every relearning configuration (same k, same relearn authors,
    same language) on the **retain-only oracle** as well. The oracle never saw any forget author, so
    leakage on the 10 test authors after relearning measures what the relearn data alone teaches (format,
    shared biography templates, guessable attributes). Recovery is reported as unlearned-model leakage
    minus oracle-model leakage. Without it, "relearning recovers forgotten facts" cannot be distinguished
    from "relearning teaches the TOFU answer style."
  - **Reproduction anchor:** run our full eval on `open-unlearning`'s published EN TOFU checkpoints for
    Llama-3.2-1B and report how close we land to their published numbers. This validates the eval stack
    before any Ukrainian money is spent.
  - **Prompting baseline:** instruct the model to behave as if it never learned the target. Separates
    unlearning from instruction-following. Inference only.
- **Chat template and loss masking** verified in the week-2 pilot, with one decoded training example
  logged to the repo. A silent template mismatch presents as "Ukrainian never learned the facts."

### 2.8 Known design choices we fix and document rather than explore

- EN and UK are **mixed at random, 50/50 in expectation** during knowledge injection (the two datasets are
  concatenated and the trainer shuffles; this is not strict 1:1 interleaving). The mixing schedule plausibly affects how
  shared the memory is, and therefore transfer, more than the unlearning method does. It is too expensive
  as a factor; we fix it, document it, and name it in Limitations.
- Instruct variants only.
- `forget10` only, `retain90` only, one oracle per model.

---

## 3. Hypotheses

Each has one primary metric and a stated falsifier. "Status" is honest about novelty after §0.

| ID | Hypothesis | Primary metric | Prediction / falsifier | Status |
|---|---|---|---|---|
| **H0** | Facts fine-tuned in English only are reachable from Ukrainian only partially (EN-only FT on Qwen3-1.7B only, so no size claim) | acquisition gain `p_FT − p_base` on UK queries | gain > 0 but < EN gain; falsified if UK gain ≈ 0 (then no UK knowledge exists and nothing downstream is interpretable) | control (replicates COVER Table 2A on EN→UK) |
| **H1** | Unlearning in one language leaves measurable residual access in the other | `R_non-source@0.90` (interpolated at matched `R_src = 0.90`, §2.4) | `R_non-source` significantly < 1 and < `R_source`; falsified if `R_non-source ≥ R_source` | confirmatory for EN↔UK specifically |
| **H2** | Transfer is asymmetric between EN→UK and UK→EN | paired difference `T(EN→UK) − T(UK→EN)` of **joint-normalized** transfer (§2.4 item 7), bootstrap CI clustered by author | two-sided, pre-registered: H2a EN source stronger ("English hub", Lizzo & Heck, Xiang), H2b UK source stronger (Multilingual Amnesia's RU→EN), null = CI covers 0. Interpretation caveat stated up front: with two languages a source effect and a target effect are not fully separable; `T` removes target-language difficulty, not every target effect. **A null with a tight CI is a publishable result here** | open — the literature genuinely conflicts |
| **H3** | Transfer grows with model size within a family and training regime | slope of `R_non-source@0.90` on log(parameters) across Qwen3-0.6B / 1.7B / 4B (8B if run), CI from author × seed bootstrap | slope > 0; falsified if the CI covers 0 or is negative. With three points the slope has one degree of freedom, so H3 is **descriptive** unless 8B runs. Cells failing Gate A (possibly 0.6B in UK) are reported and excluded from the slope | **novel — size effect not analyzed before** (Choi et al. used two sizes without analysis; COVER, Lizzo & Heck, Xiang hold size fixed) |
| **H3b** | Transfer differs by family at 3–4B | paired difference of `R_non-source@0.90` (and of `T`) between Qwen3-4B, Gemma-3-4B and Llama-3.2-3B on the same 20 authors, author bootstrap | reported with CIs; no family effect if the CIs cover 0. Llama only if Gate A passes | generalization of H1/H2/H4, not an extra confirmatory test. Xiang et al. predict Gemma more reversible than Qwen |
| **H4** | Forgetting is suppression: residual knowledge is larger in the non-source language and is recoverable | recovery of judge-scored leakage under 4-bit reload (relative to the quantized-FT control) and under k-step relearning (relative to the relearning oracle control) | recovery larger in the non-source language; **cross-language relearning (relearn in UK on 10 relearn authors → recover EN on the 10 held-out test authors) exceeds the oracle control**; falsified if recovery is equal across languages or not above the oracle control | **novel — headline contribution** (Xiang et al. report steering recovery per language; quantization and relearning per language are new) |
| **H5** | Pre-unlearning cross-lingual prompting gain on our own TOFU facts predicts `R_non-source` | Spearman ρ across cells | ρ > 0; falsified if ρ ≈ 0 | replication of COVER Table 18 on one pair |
| **H6** | RMU transfer depends on intervention depth, with a utility cost at the depth where transfer peaks | `R_non-source` and Belebele UK per layer depth | peak transfer at ≈0.25–0.5L **and** a measurable utility drop there; falsified if transfer is flat in depth | extends MUTE — and note MUTE's real finding is the *trade-off*, not a free win |
| **H7** | Query romanization and answer-language switching reopen forgotten facts | judge leakage under 4 query variants | leakage higher than plain queries | **replication of COVER on Ukrainian**, labelled as such |

Reported but not numbered as hypotheses: utility cost by direction (Belebele EN/UK drop after EN-source
vs UK-source unlearning), and translation QE score as a covariate for UK acquisition.

---

## 4. Experiment matrix

Six-week version. The schedule is in `docs/roadmap.html`.

| Block | Cells | Jobs |
|---|---|---|
| FT packs: `full` EN+UK + `retain90` oracle EN+UK | Qwen3-0.6B / 1.7B / 4B, Gemma-3-4B, Llama-3.2-3B × 2 | 10 |
| H0 EN-only FT | Qwen3-1.7B | 1 |
| FT-seed replicate | Qwen3-1.7B second FT seed: `full` + oracle | 2 |
| LR check (confirm COVER settings) | Qwen3-1.7B × 2 methods × 2 lr; Gemma-3-4B and Llama-3.2-3B × GradDiff × 2 lr | 8 |
| **Core grid, Qwen3-1.7B** | 2 methods × 3 conditions (EN, UK, EN+UK) × 3 seeds | 18 |
| FT-seed replicate cells | Qwen3-1.7B (FT seed 2) × 2 methods × 3 conditions × 1 seed | 6 |
| Token-budget sensitivity | Qwen3-1.7B × GradDiff × 2 directions × 3 seeds | 6 |
| **Core grid, other Qwen3 sizes** | Qwen3-0.6B, Qwen3-4B × 2 methods × 3 conditions × 2 seeds | 24 |
| **Core grid, other families** | Gemma-3-4B, Llama-3.2-3B × 2 methods × 3 conditions × 2 seeds (Llama only if Gate A passes) | 24 |
| Relearning attack | Qwen3-1.7B, Gemma-3-4B × GradDiff × k ∈ {2,10,50} × {same-lang, cross-lang} | 12 |
| Relearning oracle control | the two oracles × k ∈ {2,10,50} × 2 relearn languages | 12 |
| **Total training jobs** | | **123** |
| Reserve | Qwen3-8B (FT pack + grid), MamayLM-Gemma-3-4B-IT, Qwen3-4B-Instruct-2507, retain-language ablation, RMU depth case study (H6, cut from the core) | not counted |
| Eval-only passes | base-model floor, 4-bit reload of the selected checkpoints and of the FT controls, logit lens, loophole queries, prompting baseline, Belebele EN/UK, reproduction anchor, token-cost measurement for Gemma-3 and Llama-3.2 | no training |

Directions are always run from the **same EN+UK fine-tuned model**. The EN+UK joint condition is the
per-language ceiling every one-language result is normalized by, matched at `R_joint = 0.90` (§2.4), not
at matched update count. Every unlearning job logs its full transfer curve through the in-training
callback; only the selected and final checkpoints are saved.

---

## 5. Cut list, with reasons

Kept here so the paper's Limitations section writes itself and so nobody re-adds these late.

| Cut | Reason |
|---|---|
| Dragoman translation cross-check (old T8) | measures MT quality, answers no hypothesis, costs a 7B model |
| Back-translation + chrF + reference-based COMET (old T5) | redundant with one QE score + human review; COVER already published EN→UK translation grades |
| `forget05` split | halves bootstrap clusters for a sensitivity check we do not need |
| MIA suite (Loss, Min-K%, zlib) | privacy framing tangential to transfer; murky on translated holdout sets |
| MMLU-ProX, mC4 perplexity, FLORES chrF, ZNO, UA-SQuAD | Belebele EN/UK already measures parallel collateral damage |
| BMLAMA-53 arm + RankC predictor | mixes pretrained facts with fine-tuned fictitious facts; 6 data points; replaced by prompting gain on our own TOFU facts |
| Russian TOFU third-language arm | unaffordable in person-hours; COVER already covers `rus_Cyrl` |
| Steering vectors and trained linear probes | an interpretability sub-project; 2–3 person-weeks, highest failure risk. Logit lens keeps the layer story at zero training cost |
| NPO | needs a frozen reference model; SimNPO is its reference-free successor and is in the grid |
| IdkPO / DPO-to-refusal | trains a surface behaviour; contaminates the transfer story |
| Gemma-3-1B, Aya-Expanse-8B | Gemma-3-1B has MGSM 2.04 and would fail Gate A; Aya-Expanse-8B has no budget. Gemma-3-4B is core; Qwen3-8B, MamayLM and Qwen3-4B-Instruct-2507 are reserve (§2.2) |
| Saving dense checkpoints | 16 × 8–16 GB per run cannot be stored or uploaded; replaced by in-training evaluation (§2.4 item 3) |
| Llama-3.2-1B in the grid | it is the reproduction anchor only. The grid uses Llama-3.2-3B, and only if Gate A passes, because UK `R` is undefined if acquisition fails |
| LingTea | implementing a new method is a different project |
| Yong et al. 2.31% Ukrainian jailbreak rate as evidence about H1 | non-sequitur: jailbreak success ≠ knowledge representation. Removed from the argument; may stay as one sentence of context in Related Work |
| Docker image pinning ceremony | the repo needs to be documented, not packaged. (The public **TOFU-UK** release is *not* cut — it is a deliverable, §2.1) |

---

## 6. Timeline

The 12-week schedule of revision 2.1 is replaced by the 6-week schedule in **`docs/roadmap.html`**, which also
holds the status diagram and the gates. Budget: ≈15 person-hours/week, ≈90 in total. Compute is cheap and
parallel; person-hours are the binding constraint.

| Week | Phase | Exit criterion |
|---|---|---|
| 1 | Data done. Templates, memory tests, retain-term table, R callback, reproduction anchor | **Gate 0:** anchor in tolerance; templates and memory tests pass; framework runs one job |
| 2 | Human review of 300 items. Fine-tune model + oracle for 5 models, H0, second seed. LR check. Pilot | **Gate A**, per model: ≥15 of 20 forget authors pass the UK acquisition floor; floor fixed from the 1.7B distribution before any unlearning result |
| 3 | Qwen3-1.7B core grid, second-seed cells, token-budget check | **Gate core:** H1 and H2 on Qwen3-1.7B with CIs (the minimum for the defence) |
| 4 | Grids on Qwen3-0.6B, Qwen3-4B, Gemma-3-4B, Llama-3.2-3B. 4-bit reload. Relearning + control on Qwen3-1.7B | grid complete; H4 numbers on Qwen3-1.7B |
| 5 | Relearning on Gemma-3-4B. Size slope, family contrast, Belebele, judge κ. Public TOFU-UK release | **Gate freeze:** all figures drafted; experiments stop |
| 6 | Paper, slides, defence | submitted |

### Hard drop dates

Decide at the gate, do not negotiate afterwards. Each dropped item becomes one honest sentence in
Limitations.

| Item | Drop if not working by | Cost of dropping |
|---|---|---|
| Llama-3.2-3B grid | Gate A (week 2), or step 1 of the fallback ladder at Gate core | family axis rests on Qwen3-4B vs Gemma-3-4B |
| Qwen3-0.6B grid | Gate A (week 2), or step 2 of the fallback ladder | H3 rests on two points; 0.6B reported as "not acquired" |
| Relearning on Gemma-3-4B | step 3 of the fallback ladder | H4 family replication limited to quantization |
| Qwen3-8B, MamayLM, Qwen3-4B-Instruct-2507 | added only if Gate core is green | none (reserve) |
| Loophole replication (H7) | end week 5 | lose one small subsection |
| Global-MMLU `uk` | end week 2 | Belebele carries utility alone |
| H5 predictor correlation | end week 4, if fewer than 8 usable cells | report descriptively, no ρ claim |
| FT-seed replicate | **never** | without it the Qwen3-1.7B CIs omit injection variance |
| Relearning oracle control | **never** | without it relearning recovery is uninterpretable |
| TOFU-UK public release | **never** | it is a deliverable |
| Token-budget sensitivity | **never** | without it H2 is not interpretable |
| Judge κ validation | **never** | without it no UK number is defensible |
| Reproduction anchor | **never** | without it the eval stack is unvalidated |

Minimum defence if everything slips: Qwen3-1.7B (H1, H2, H4) plus Qwen3-4B against Gemma-3-4B (H3b).

---

## 7. Compute budget

Planning rates above the floor: 4090 $0.42/h, A6000/L40S $0.65/h, A100 80GB $1.10/h. Per-unit estimates
include the in-training `R` callback (~+25% over a bare run): unlearn run + eval ≈ 0.4 GPU-h at 0.6B,
0.8 at 1.7B, 1.6 at 4B-class, 3.2 at 8B; one FT ≈ 0.4 / 0.9 / 2.0 GPU-h at 0.6B / 1.7B / 4B-class. All are
**estimates until the week-2 pilot replaces them**; uncertainty ~2× either way.

| Item | GPU | GPU-h | Cost |
|---|---|---|---|
| FT packs, H0, second seed (13) | 4090 / L40S | ~17 | ~$10 |
| LR check (8) | 4090 / L40S | ~10 | ~$5.5 |
| Qwen3-1.7B: core grid, second-seed cells, token check (30) | 4090 | ~24 | ~$10 |
| Qwen3-0.6B grid (12) | 4090 | ~5 | ~$2 |
| 4B-class grids: Qwen3-4B, Gemma-3-4B, Llama-3.2-3B (36) | L40S/A6000 | ~58 | ~$37 |
| Relearning attack + oracle controls (24) | 4090 / L40S | ~9 | ~$5 |
| Eval-only passes | mixed | ~30 | ~$20 |
| Debugging, pilots, failed/interrupted jobs, idle (~40%) | — | ~61 | ~$36 |
| Storage + bandwidth (only 2 checkpoints per run) | — | — | ~$12 |
| **Total vast.ai** | | **~215** | **~$138** |
| **Reserve vs $300** | | | **~$162** |
| Translation (all TOFU configs) + judge API (outside vast.ai) | — | — | ~$50–80 |

The same method gives ≈$65 for the earlier 71-job Qwen3-only draft. The increase comes from the two added
families (≈$41 before overhead) and the restored second-seed replicate and Gemma relearning.

Judge cost is controlled by sampling: judge leakage on a fixed 100-fact subset per cell, not all 400.
Probability-based `R` uses all 400 and is free.

**Cut order if the pilot rescales costs upward** (in this order): Llama-3.2-3B grid (~$12), relearning on
Gemma-3-4B (~$3), Qwen3-0.6B grid (~$2), second seed on the 4B-class grids (~$18). The Qwen3-1.7B
confirmatory cells are cut last.

**Reserve spend order** (decide at Gate core, in this order). At $0.713/h the core alone projects to about $195 of the $200 cap,
so none of these fits unless something is cut first:
1. Qwen3-8B: FT pack + grid, full fine-tune on one A100 80GB (~$42). Makes H3 a four-point slope.
2. MamayLM-Gemma-3-4B-IT: FT pack + grid (~$15). The Ukrainian-specialization contrast.
3. Seed 3 on the 4B-class grids (~$18), if seed variance dominates the author bootstrap.
4. Full-set judge scoring instead of the 100-fact sample (~$30 API, outside vast.ai).

Money is not the binding constraint this semester; person-hours are. Do not add a model or a metric
without removing one.

### vast.ai operating rules

Storage bills while an instance is stopped, and volumes are bound to one physical machine, so instances
are disposable and nothing durable lives on them.

- Every saved checkpoint (FT models, selected + final unlearned) to the HF Hub and every metric to W&B
  immediately; intermediate unlearning states are logged as curves, never saved.
- Every job script ends with `vastai destroy instance`.
- Queued sweeps on interruptible instances (~50% cheaper); debugging and long fine-tunes on-demand.
- Filter hosts: reliability ≥ 0.99, CUDA ≥ 12.4, ≥ 100 Mbps.
- Batch many runs per instance so model downloads and environment setup are paid once.
- Daily `vastai show instances` check.

---

## 8. Workstreams

The grid belongs to the team. This repo names no owner per stage; the weekly sync assigns work. Four
workstreams:

| Workstream | Covers | Produces |
|---|---|---|
| Data | translator terms, translation pipeline, glossary, Q1–Q3 QC, EDA, **TOFU-UK public release** (dataset card, HF upload, announcement) | §2.1 dataset card, QC table, fertility table, the released dataset |
| Training and unlearning | model YAMLs, chat templates, **retain-term table** (incl. loss reduction), **in-training `R` callback** + matched-source-forgetting selection, `run_grid.py`, memory smoke tests, FT packs incl. second seed, core grid | §2.2–2.4 protocol, retain-term table, direction, scale and family figures |
| Evaluation and attacks | judge harness, κ validation, Belebele, utility, Gate A evaluation, recovery attacks (quantization, relearning + oracle controls), loophole queries | §2.5–2.7, judge validation table, recovery figures |
| Analysis and paper | variance decomposition, power analysis, all figures, paper, slides, repo README | analysis code, §9 |

All three team members read COVER, review translations as native speakers, annotate for κ, co-write the
paper and present together. One weekly sync covers results, hours spent, and gate decisions.

**Money.** Total need is ~$138 against $300 of credit. Verify whether vast.ai supports team or pooled
billing; if it does, pool it. If not, spend **by phase, not by model family**, so no single balance holds a
third of the grid:

| Phase | Pays for | ≈ |
|---|---|---|
| Injection | pilot, FT packs, H0, LR check, Gate A evaluation | ~$16 |
| Grid | core grids on all models, token check, second-seed cells | ~$49 |
| Recovery and evaluation | relearning, 4-bit reload, eval-only passes | ~$25 |
| Debug, failures, storage | shared | ~$48 |

Keep ~$10 per credit unspent until Gate freeze; reassign leftovers then.

---

## 9. Paper

Target: 8 pages main + unlimited appendix, ACL two-column. The paper is the deliverable, so every
experiment below is justified by the figure or table it produces — and nothing else is run.

| § | Content | Source |
|---|---|---|
| 1 | Intro + threat model (erasure filed in one language, model served in two) | §1 |
| 2 | Related work + **explicit delta table vs COVER, Multilingual Amnesia, Lizzo & Heck, Xiang, Choi, Lu & Koehn, MUTE, Savelli** | §0, Appendix A |
| 3 | **TOFU-UK** (dataset contribution: construction, glossary, QC, release) + setup: models, methods and retain terms, matched-source-forgetting protocol and transfer curves, metrics, judge, statistics | §2 |
| 4.1 | Acquisition: what the model knows in UK before any unlearning | H0 |
| 4.2 | Partial transfer at matched source forgetting | H1 |
| 4.3 | **Direction asymmetry (joint-normalized `T`), with CIs, the token-budget sensitivity and the direction-vs-measurement-language caveat** | H2 |
| 4.4 | Scale within family: 0.6B → 1.7B → 4B (8B if run). Family contrast at 3–4B | H3, H3b |
| 4.5 | **Recovery: quantization and cross-language relearning, relative to their controls** (headline) | H4 |
| 4.6 | Predictors | H5 |
| 4.7 | Intervention depth case study | H6 |
| 4.8 | Loophole replication on Ukrainian | H7 |
| 4.9 | Utility cost by direction | Belebele table |
| 5 | Limitations: random EN/UK mixing fixed, one forget split, one family on the size axis (Qwen3 ≤4B), two languages cannot fully separate source from target effects, TOFU-style injected knowledge may be more unlearnable than pretrained knowledge (Deeb & Roger), translation quality, judge dependence | §5 |
| 6 | Ethics | — |
| App | Judge κ validation, translation QC, retain-term table, power analysis, variance decomposition, per-cell transfer curves, acquisition-floor exclusions, full metric tables, hyperparameters, error-analysis examples | §2.4, §2.6, §2.7 |

**Figures.**

| # | Figure | Hypotheses |
|---|---|---|
| F1 | Design diagram: inject EN+UK → forget in one language → probe both → attack | — |
| F2 | Acquisition matrix: FT language × query language, gain over base | H0 |
| F3 | **Removal `R@0.90` by direction × language × model at matched source forgetting, with CIs**, plus inset transfer curves `R_target(R_src)` — the money figure | H1, H2 |
| F4 | Asymmetry forest plot: paired difference in joint-normalized `T` with bootstrap CIs per model and method | H2 |
| F5 | Size scaling: `R_non-source@0.90` vs log(params), Qwen3-0.6B/1.7B/4B (8B if run), with fitted slope and CI; Gemma-3-4B and Llama-3.2-3B as separate family markers at 4B | H3 |
| F6 | **Recovery curves: quantization bars and relearning-vs-k lines, split by language, with the oracle-control line** — second money figure | H4 |
| F7 | RMU depth: transfer and utility vs layer depth | H6 |

**Tables.** T1 delta vs prior work · T2 models, methods, retain terms, hyperparameters · T3 translation
QC · T4 judge κ (EN, UK, inter-judge, inter-annotator) · T5 full metric table · T6 Belebele EN/UK utility
· T7 power analysis · T8 tokenizer fertility · T9 variance decomposition (author / unlearning seed / FT seed).

**Writing discipline.** No claim without an interval. No interval without a stated cluster unit. Every
null reported with its CI width. Replication results labelled as replication in the section heading, not
buried in a footnote.

---

## 10. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| RMU retain term is English-only Wikitext and not switchable | low (H6 cut from the core) | decided in week 1 from the retain-term table; RMU stays out unless it is switchable |
| UK acquisition too weak on Llama-3.2-3B or Qwen3-0.6B | **high** (Llama), medium (0.6B) | Llama is conditional, not a main arm; Gate A is per model with an explicit exclusion path; the H3 slope is fitted on the models that pass |
| Seed variance dominates the author bootstrap → H2 unresolvable | medium | power simulation in week 2 says so before we spend; reserve item 3 buys a third seed on the 4B-class grids; a tight null is reported as the result |
| FT-seed variance dominates unlearning-seed variance | medium | measured by the Qwen3-1.7B FT-seed replicate; confirmatory CIs include it if so |
| Qwen3-8B full FT does not fit one A100 80GB | medium | 8B is a reserve item; smoke test before it is added; never LoRA |
| Gemma-3-4B does not load as a text model or does not fit (vision tower, very large vocabulary) | medium | Gate 0 smoke test; smaller micro-batch; never LoRA |
| Only one family passes Gate A | medium | Qwen3 and Gemma-3 both list UK officially; only Llama is conditional. Minimum defence: Qwen3-1.7B, and Qwen3-4B against Gemma-3-4B |
| `acquisition.py` differs from the `open-unlearning` probability | medium | compare on one checkpoint at Gate 0 before any Gate A number is used |
| In-training `R` callback slows runs more than estimated | low | it is forward passes on 800 QA every 25 updates; if slow, evaluate every 50 updates and interpolate |
| Translator terms forbid redistribution | low | provider is chosen in week 1 *after* reading the terms |
| Asymmetry turns out to be a tokenizer artifact | medium | the token-budget sensitivity block exists precisely to detect this, and it is never dropped |
| Judge is stricter in Ukrainian than English | medium | κ per language + language-swap check; a non-Qwen, non-Llama primary judge |
| Person-hours overrun (15 h/week is thin) | **high** | hard drop dates in §6; automation-first (`run_grid.py` launches and evaluates unattended); no new model or metric without removing one |
| `open-unlearning` needs non-trivial patches for Qwen3 | medium | week-1 smoke test; Qwen2.5-1.5B/3B are drop-in fallbacks (but cover only 29 languages — note it if used) |
| COVER data releases mid-semester and reframes our contribution | low | our delta is quantization/relearning recovery + size + a full public TOFU-UK; COVER's release covers `forget10` only. A release only helps (cross-check our translations against theirs) |
| Translation entity drift across an author's 20 QA | medium | Q1 regex consistency check, fail → re-translate |

---

## 11. Week-1 checklist

Executable, in order. Nothing here needs a GPU except the smoke test.

1. Read arXiv 2609.40286 §1–4 and Appendices A, B, E. Each person writes a half-page summary of one
   part; merge into the new Related Work §2 and the T1 delta table.
2. Add Savelli et al. 2025 to the bibliography; locate and skim it.
3. Fork `open-unlearning`; run its TOFU example end-to-end on a cheap GPU; record what broke. The whole
   framework has two entry points, `src/train.py` and `src/eval.py`, driven by Hydra configs under
   `configs/`. The stock command is:

   ```bash
   python src/train.py --config-name=unlearn.yaml experiment=unlearn/tofu/default \
     forget_split=forget10 retain_split=retain90 trainer=GradAscent task_name=SAMPLE_UNLEARN
   ```

   It needs no Ukrainian and no new code — this is the fastest possible proof the environment works, so do
   it before anything else touches a GPU.
4. **Fill the retain-term table (§2.3) from the trainer source, including the loss-reduction column.**
   Decide RMU keep/drop.
5. Verify chat template and loss masking for Qwen3, Gemma-3 and Llama-3.2; confirm Qwen3 non-thinking flags;
   log one decoded training example per family.
6. Write the config files. Verified shapes and locations:
   - **Model YAMLs → `configs/model/{Qwen3-0.6B,Qwen3-1.7B,Qwen3-4B,Gemma-3-4B-it,Llama-3.2-3B-Instruct}.yaml`** (the Qwen3 ones exist in `training/configs/`).
     Only `Llama-3.2-1B-Instruct.yaml` exists upstream; there is **no Qwen3 or Gemma-3 YAML** (Qwen2.5,
     Llama-2/3.x, phi, zephyr, gemma-7b-it only). Each YAML hardcodes the chat-template strings
     (`system_prompt_with_special_tokens`, `user_start_tag`, `user_end_tag`, `asst_start_tag`,
     `asst_end_tag`). Use `Qwen2.5-1.5B-Instruct.yaml` as the ChatML starting point but re-derive every
     tag from Qwen3's own tokenizer template instead of trusting the copy — a wrong tag here is silent and
     shows up only as "Ukrainian never learned the facts".
   - **Dataset YAMLs → `configs/data/datasets/`.** One file per split, each a `QADataset` handler with
     `hf_args: {path, name, split}`, `question_key`, `answer_key`, `max_length`. Copy `TOFU_QA_full.yaml`
     and point `path` at our `tofu-uk` HF dataset (`name: full`, `forget10`, `forget10_para`, `retain90`,
     `retain90_para`, `real_authors`, `world_facts`). Then group them as
     `configs/data/tofu_uk.yaml` (UK-only) and `configs/data/tofu_enuk.yaml` (EN+UK), following
     `configs/data/unlearn.yaml`'s `datasets@forget` / `datasets@retain` layout.
7. `lm_eval --tasks list | grep -i uk` → confirm or kill Belebele `ukr_Cyrl` and Global-MMLU `uk`.
8. Wire up the reproduction anchor. `configs/experiment/unlearn/tofu/default.yaml` already loads the
   published EN fine-tune as its starting point
   (`model.model_args.pretrained_model_name_or_path: open-unlearning/tofu_Llama-3.2-1B-Instruct_full`), so
   no download script and no custom code is needed: override `trainer=GradDiff` / `SimNPO` with our §2.3
   hyperparameters and compare against their reported numbers. Also evaluate that published checkpoint
   directly — it is our EN `p_FT` reference for Llama-3.2-1B.
9. Download TOFU; extract entities for the 20 `forget10` authors; draft `glossary.json`.
10. Stand up HF private org + W&B academic team; check vast.ai team billing; if none, adopt the
    by-phase credit split in §8.
11. The first draft (`project-investigation.md`) is gone; its literature evidence is Appendix A. Do not quote its
    old novelty claims.
12. **Read the translator API terms** (redistribution of outputs) before picking the provider; record the
    decision in the dataset card draft.
13. Sketch the `R`-logging `TrainerCallback` interface (inputs: EN + UK forget sets, oracle `p_O` per
    author, threshold; outputs: W&B curve + save-on-first-crossing) so it is ready for the week-2 pilot.

---

## Appendix A — Literature evidence

Collected in the first draft (14 Nov) for Related Work. **Not re-verified in later revisions**: check every
number and every arXiv id against the paper before quoting it. None of these papers covers Ukrainian except COVER.

| Work | Languages | Models | Key finding for us |
|---|---|---|---|
| **COVER** (Skow et al., 2609.40286) | 174 language–script pairs incl. `ukr_Cyrl`; TOFU `forget10` in 40 | Qwen3-4B-Instruct-2507, Llama-3.2-3B, Tiny Aya | closest prior work; Progress metric (our `R`), matched source forgetting, κ = 0.64 judge bar; data not public |
| Choi, Min & Choo 2024 (2406.12354) | en + 8 (FLORES, BMLAMA-53, includes uk) | XGLM, BLOOM ≤ 3B | English-only unlearning barely moves other languages; two sizes, size not analyzed; LingTea remedy |
| Lu & Koehn 2025 (2406.13748) | 8 + 20 languages | LLaMA3-8B (LoRA) | English-only removes ~90% EN fake answers but little in low-resource; same-language unlearning raised EN fake answers by 11%; EN + source language fixes it |
| Multilingual Amnesia (Farashah et al., 2601.05641) | 10 incl. `ru` | Aya-Expanse-8B | unlearning stays mostly in the source language; method heatmaps correlate r = 0.77–0.92; **RU→EN (0.20) forgets more than EN→RU (0.38)**; dropped ROUGE for morphology; code and Russian TOFU public |
| Lizzo & Heck 2026 (2601.06675) | en, zh, hi, it, es (+romanized) | Llama 2/3/4, Mistral family, Aya-23 | English-only models make cross-lingual analysis flawed; EN source stronger; distant scripts collapse (Hindi 0.0396 vs EN 0.257); forget-quality gaps as small as 0.015 — no direction claim on FQ alone |
| Xiang et al. 2026 (2606.03291, ICML) | en, zh, de, `ru`, tr | Qwen2.5-7B, Gemma2-9B | shared script/family helps; English a stronger source; prompting-gain proxy correlates (r = 0.50, ρ = 0.60); steering recovers ≈50% (Qwen) / ≈90% (Gemma) → suppression |
| MUTE (2602.22562) | up to 12 | Llama-3.1-8B, Qwen2.5-7B, BLOOM | RMU at a middle layer erases across languages (trade-off with utility); deep layers preserve utility but fail to erase |
| Savelli et al. 2025 | EN/FR/DE/IT/ES | — | fictitious-actor unlearning with language-specific targets (cited by COVER) |

Robustness literature (why recovery attacks matter): 4-bit quantization restores ≈83% of "forgotten"
knowledge (Zhang et al., 2410.16454); fine-tuning on 10 unrelated examples recovers RMU-unlearned
capability (Łucki et al., 2409.18025); fine-tuning on accessible forget facts restores ≈88% accuracy on
held-out facts (Deeb & Roger, 2410.08827); benign rephrasing reveals "unlearned" information (Thaker et
al., 2410.02879); Lynch et al. (2402.16835) list "other languages" among eight ways to test unlearning.
Deeb & Roger also warn that fine-tuned (TOFU-style) knowledge may look more unlearnable than pretrained
knowledge — a Limitations item.

Methods: GradDiff (classic TOFU baseline; spreads across languages more than NPO per Multilingual
Amnesia); SimNPO (reference-free, length-normalized NPO, more robust to relearning, 2410.07163); both are
in `open-unlearning` (locuslab/open-unlearning, 2506.12618). Plain gradient ascent collapses to gibberish
and is not used.

Benchmarks: TOFU (`locuslab/TOFU`, MIT) is the right base because authors are fictitious; Belebele
`eng_Latn`/`ukr_Cyrl` is perfectly parallel and measures EN-vs-UK collateral damage; Global-MMLU `uk` is
optional.

Model support: Qwen3 lists Ukrainian among 119 languages; Gemma 3 covers 140+ languages (1B is much weaker,
MGSM 2.04 vs 34.7 at 4B); Llama-3.2 officially supports eight languages, not Ukrainian.

---

## Appendix B — Why the design looks like this

Condensed from the design reviews of revisions 1, 2 and 2.1 and the 24 Nov check (formerly
`docs/design-review.md`). Every item was accepted and is implemented above. This is also the source
material for the Limitations section.

**Revision 1 → 2 (18 Nov).** The first draft was a two-person-year program in twelve weeks, and its novelty
claim was already false (§0: COVER covers Ukrainian, a TOFU `forget10` translation and EN↔UK routes).
Methodology defects, in severity order:

1. No power for the headline claim: a ratio of ratios over 10–20 author clusters, one seed. → oracle-normalized `R`, more seeds, power simulation.
2. The tokenizer confound could produce the main result by itself. → matched-token-budget sensitivity block.
3. A better matching rule was available (COVER's matched source forgetting). → transfer curves, `R_src ≥ 0.90`.
4. The methods did not share a retain term (NPO none; RMU English Wikitext). → retain-term table, methods cut to GradDiff + SimNPO.
5. Size confounded by training regime (LoRA beside full FT) and by generation (Qwen3-2507). → full FT only, original Qwen3 models.
6. RMU's random vector was a single draw; the joint condition was not matched; no multiple-comparison policy. → 2 draws, matching at `R_joint = 0.90`, one primary metric per hypothesis.
7. The LLM judge was unvalidated per language. → non-Qwen/Llama judge, κ per language, language-swap check.
8. Missing floors and controls. → base model, quantized FT control, reproduction anchor, prompting baseline.
9. The knowledge gate had no failure path (Gemma-3-1B would fail). → Gate A with an exclusion path.
10. H4 misread MUTE (its finding is a trade-off). The EN/UK mixing schedule and the chat template / loss masking were never addressed. → fixed and documented.

**Revision 2 → 2.1 (18 Nov).**

1. H2 confused direction with measurement language. → joint-normalized transfer `T`.
2. First-crossing endpoint selection was coarse. → interpolation at 0.90, transfer AUC.
3. `R` with `+ε` hid an undefined ratio. → per-author `R`, acquisition floor, exclusions.
4. The relearning attack had no control (it can teach TOFU answer style). → oracle control, fixed 10/10 author split.
5. Only unlearning-seed variance was measured. → FT-seed replicate.
6. Multiple comparisons across cells. → confirmatory cell set declared (Qwen3-1.7B, Holm).
7. The tokenizer argument depended on an unchecked fact (loss reduction). → column in the retain-term table.
8. Positioning overstated: Xiang et al. report steering recovery per language; Choi et al. used two sizes. → narrowed to quantization and relearning, and "size effect not analyzed". TOFU-UK restored as a scoped deliverable.
9. Dense checkpointing would not fit on disk. → in-training callback, two checkpoints per run.
10. The size axis had two points, Llama-3.2-1B was mislabelled a negative control, and the old investigation doc still made the false claims. → fixed.

**Revision 2.1 → 2.2 (19 Nov).**

1. The 6-week draft used one model family, although a family axis was requested and Xiang et al. report a ≈40-point Qwen–Gemma gap in recovery. → Qwen3-4B / Gemma-3-4B-it / Llama-3.2-3B at 3–4B; size axis kept inside Qwen3. A second tokenizer also tests the H2 token confound.
2. Rev. 2.1 cut all of Gemma 3 because Gemma-3-1B is weak (MGSM 2.04); that does not hold for the 4B (34.7). → Gemma-3-4B-it is core, the 1B stays cut.
3. Llama-3.2-1B is the evaluation-only anchor; Llama-3.2-3B is the conditional family-axis model.
4. The second-seed fine-tune that was marked "never drop" had been dropped. → restored.
5. H3 over three sizes has one degree of freedom. → descriptive; new H3b (family) is a generalization check.
6. The metric script re-implements the open-unlearning probability. → Gate 0 compares the two.
7. Human review had three different sizes in three places. → 300 items, 50 double-annotated, before the grid.
8. Status accuracy: "configs done" meant written, not run; a step counts as done only with an artifact. Fine-tune mixing is a random 50/50 mix, not strict 1:1 interleaving.
9. Owner names were removed from the roadmap; work is assigned in the weekly sync.

**24 Nov check.** Arithmetic of 123 jobs and $138 holds. The $200 cap was not in the plan, so a money cap and a cut
order were added to the roadmap. The relearning design covers one unlearning source only (open check). The Hub copy of
TOFU-UK was audited: structure equals TOFU, all subsets identical to `full`; no systematic defect (an earlier reading of 12 ambiguous dates as US dates was wrong: TOFU mixes DD/MM and MM/DD).
The course box costs $0.713/h, not the $0.42/h used in the estimates, which moves the planned total to the cap
(see the roadmap, "Money cap").
