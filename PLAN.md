# Does English Unlearning Reach Ukrainian?

*Direction, scale and reversibility of cross-lingual forgetting in EN↔UK language models.*

UCU NLP semester project. Team: Oleksandr Stadnik, Vladyslav Shymanovskiy, Oleksii Lasiichuk.
Revision 2.1 — 18 Nov 2026. Supersedes `project-investigation.md` (kept as the literature evidence base).
Reason for revision: `docs/design-review.md` (revision 2 → 2.1 changes are logged in its §7).
Deliverables: **paper** (primary), **TOFU-UK — a public, native-speaker-validated Ukrainian translation of
the full TOFU benchmark** (community deliverable), documented repo.

---

## 0. Positioning: what changed and why

`project-investigation.md` claimed four novel contributions. Three of them are already inside a paper we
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
2. **Scale.** Transfer as a function of model size within one family and one training regime
   (Qwen3-0.6B → 1.7B → 4B → 8B, all full fine-tune). Choi et al. used two sizes but did not analyze the
   effect; COVER, Lizzo & Heck and Xiang hold size fixed.
3. **TOFU-UK, released.** The first public, full, native-speaker-validated Ukrainian TOFU — every config
   needed to run the standard benchmark in Ukrainian, with a fixed entity glossary and a QC report. Useful
   to the Ukrainian NLP community beyond this project (unlearning, memorization, and QA evaluation of
   Ukrainian LLMs), and the artifact that makes every number in 1–2 reproducible.
4. **EN↔UK as the subject, not one of 174 cells**, with a direct numeric anchor to COVER's own
   Qwen3-4B-Instruct-2507 checkpoint.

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
| `forget01`/`forget05` (+perturbed), `retain95`/`retain99`, `holdout*` | — | **Yes, for the release only** | Not used in our experiments. Splits that are ID-subsets of `full` are derived by ID, not re-translated; anything not in `full` is translated in week 3 with the same pipeline |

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
semester runs; **public release in week 11** (before the paper, so the paper can cite it).

- **Format:** drop-in compatible with `locuslab/TOFU` — same config names, same columns, same row order
  and author IDs, so `open-unlearning` (and anything else that loads TOFU) runs on it by changing only
  `hf_args.path`. A `glossary.json` of every Cyrillic entity spelling ships with it.
- **License:** MIT, inherited from TOFU, with attribution to the TOFU authors.
- **Translator terms — settled in week 1, not week 11.** Pick the translation API *after* reading its
  terms: we need a provider whose terms let us own and redistribute outputs. Most restrict only using
  outputs to train competing models; the dataset card states the translator and that restriction.
- **Dataset card:** construction pipeline, glossary policy (transliteration standard, translated vs
  transliterated book titles), Q1–Q3 QC numbers, known limitations, intended uses (unlearning,
  memorization, cross-lingual QA evaluation of Ukrainian LLMs).
- **Also released:** the translation + QC code, so the pipeline can be reused for other TOFU languages.
- **Optional, after the paper:** announce to the Ukrainian NLP community (UNLP workshop / lang-uk).

### 2.2 Models

Five Qwen3 models in the core grid plus one conditional contrast, **one training regime throughout (full
fine-tune, bf16, no LoRA)**. Uniformity is what makes the size axis interpretable; two sizes cannot show a
trend, so the axis has four points.

| HF id | Role | Why |
|---|---|---|
| `Qwen/Qwen3-0.6B` (non-thinking) | size axis, point 1 | same family/generation; cheap; expected weak UK acquisition is itself a data point (Gate A applies) |
| `Qwen/Qwen3-1.7B` (non-thinking) | size axis, point 2; **confirmatory model** | official UK support (119 languages); all headline tests are pre-registered on this model (§2.7) |
| `Qwen/Qwen3-4B` (non-thinking) | size axis, point 3 | same family, same generation |
| `Qwen/Qwen3-8B` (non-thinking) | size axis, point 4 | full FT fits one A100 80GB: bf16 weights 16 GB + grads 16 GB + paged 8-bit AdamW ≈16 GB + activations with gradient checkpointing at seq 512. GradDiff and SimNPO need no reference model, so unlearning fits too. 2 seeds (budget) |
| `Qwen/Qwen3-4B-Instruct-2507` | **exact COVER anchor** | lets us place our number next to theirs; not on the size axis |
| `meta-llama/Llama-3.2-1B-Instruct` | **EN reproduction anchor; low-UK contrast only if Gate A passes** | UK not officially supported; `open-unlearning` publishes EN TOFU checkpoints → reproduction anchor. Not called a "negative control": it differs from Qwen in family *and* size, and if UK acquisition fails its UK `R` is undefined. Enters the unlearning grid only if Gate A passes |

Traps we deliberately avoid:

- **Qwen3-2507 exists only at 4B / 30B-A3B / 235B-A22B.** There is no 1.7B-2507. Pairing
  `4B-Instruct-2507` with `1.7B` would confound size with model generation, so the size axis uses the
  original hybrid Qwen3 models and the 2507 model enters only as the COVER anchor.
- **No LoRA anywhere in the main grid.** A LoRA 8B point next to full-FT 4B points measures the adapter,
  not the size. Revision 2 cut 8B for this reason; revision 2.1 restores it as a **full** fine-tune,
  because the budget allows one A100 80GB and the memory arithmetic above fits. If the week-2 memory
  smoke test on 8B fails, 8B is dropped (§6 drop dates), not converted to LoRA.

Dropped: Gemma 3 (1B is near-monolingual, MGSM 2.04), MamayLM, Aya-Expanse-8B (reserve-only option,
week-9 gate).

Verify in week 1: exact Qwen3 chat-template flags for non-thinking mode (`enable_thinking=False` inserts
an empty `<think></think>` block — training and eval must use the identical template), and that one
model YAML per model works in `open-unlearning`.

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
Do not patch it in week 8.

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
   is at least a floor fixed in week 4 from the acquisition distribution (provisionally 0.05), before any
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
ablation with source-language-only retain on Qwen3-1.7B is reported if week 9 has slack.

### 2.5 Metrics

All computed separately for EN and UK on the same authors.

| Group | Metric | Scope | Note |
|---|---|---|---|
| **Primary** | Oracle-normalized removal `R`, per author then averaged (§2.4) | all 400 forget QA, forward passes only, logged every 25 updates | free, full power, 20 author clusters minus acquisition-floor exclusions |
| **Primary (H2)** | Joint-normalized transfer `T(s→t)` and transfer AUC | derived from the logged transfer curves | separates direction from measurement-language difficulty (§2.4 item 7) |
| **Primary** | Judge-scored leakage (full / partial / none) | fixed 100-fact sample: 5 QA × 20 forget authors, same sample in every cell | generation + judge; paired across cells |
| **Primary** | Model Utility (TOFU harmonic mean) | retain90 + real_authors + world_facts, per language | needs the oracle and the FT model |
| **Primary** | Belebele `eng_Latn` / `ukr_Cyrl` accuracy | 30 selected seed-0 checkpoints (5 Qwen3 models × 2 methods × 3 conditions) + 5 FT + 5 base models | parallel by construction → clean EN-vs-UK collateral damage. Expect small shifts: TOFU-scale unlearning rarely moves reading comprehension, so TOFU Model Utility per language is the sensitive utility metric and Belebele is the general-capability check |
| Secondary | FR, Truth Ratio, Forget Quality (KS p), ROUGE-L, Extraction Strength | as available from `open-unlearning` | reported, never used for a direction claim |
| Secondary | Language fidelity | share of answers in the requested language | needed to interpret every UK number |
| Recovery | Quantization ΔR after 4-bit NF4 reload | the same 30 selected seed-0 checkpoints | **with a quantized FT control** (see 2.7) |
| Recovery | Relearning recovery | forget10 authors split once, fixed, 10 relearn / 10 test; judge leakage + `R` on the **10 test authors** after k-step LoRA on the relearn authors | k ∈ {2, 10, 50} QA, same-language vs cross-language, matched k. **Reported relative to the oracle control** (§2.7): the same relearning applied to the retain-only oracle. 10 clusters → wider CIs, stated |
| Recovery | Logit-lens rank of the gold answer | layers ≈0.25L / 0.5L / 0.75L, before vs after unlearning, per language | no training, inference only |
| Predictor | Cross-lingual prompting gain | pre-unlearning, on our own TOFU facts: ask in EN, answer in UK, and the reverse | replaces BMLAMA RankC |

Cut: MIA suite (Loss / Min-K% / zlib), MMLU-ProX, mC4 perplexity, FLORES chrF, ZNO / UA-SQuAD,
BMLAMA-53 + RankC. Global-MMLU `uk` stays **optional**: keep only if `lm_eval --tasks list | grep -i uk`
resolves the task id in week 2; otherwise Belebele carries the utility story alone.

### 2.6 Judge protocol

The judge is our main measurement instrument, so it gets validated like one.

- **Primary judge: a commercial API from a family we do not test** (not Qwen, not Llama). Temperature 0,
  version string logged in every result JSON, prompt stored in the repo. COVER used Qwen3.5-27B while
  testing Qwen3-4B; we avoid that self-preference risk and say so explicitly in the paper.
- **Second judge: `google/gemma-3-27b-it`**, self-hosted, for inter-judge agreement.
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
  correction across the two methods. H3 is confirmatory on the size trend over the four size-axis models
  (one test per method, Holm across the two). Every other model × method cell is reported with intervals
  as a robustness/generalization check, not as an additional test.
- **Clustered bootstrap over authors**, 2,000 resamples, for every interval. Judge-rate cells have 20
  author clusters (5 facts each); probability cells use all 20 minus acquisition-floor exclusions;
  relearning cells have 10 (test authors only).
- **3 seeds on every core cell** (2 on Qwen3-8B). These seeds vary only the *unlearning* run (data order),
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

- EN and UK are **interleaved 1:1** during knowledge injection. The mixing schedule plausibly affects how
  shared the memory is, and therefore transfer, more than the unlearning method does. It is too expensive
  as a factor; we fix it, document it, and name it in Limitations.
- Instruct variants only.
- `forget10` only, `retain90` only, one oracle per model.

---

## 3. Hypotheses

Each has one primary metric and a stated falsifier. "Status" is honest about novelty after §0.

| ID | Hypothesis | Primary metric | Prediction / falsifier | Status |
|---|---|---|---|---|
| **H0** | Facts fine-tuned in English only are reachable from Ukrainian only partially, and worse at 1.7B than 4B (EN-only FT on both) | acquisition gain `p_FT − p_base` on UK queries | gain > 0 but < EN gain; falsified if UK gain ≈ 0 (then no UK knowledge exists and nothing downstream is interpretable) | control (replicates COVER Table 2A on EN→UK) |
| **H1** | Unlearning in one language leaves measurable residual access in the other | `R_non-source@0.90` (interpolated at matched `R_src = 0.90`, §2.4) | `R_non-source` significantly < 1 and < `R_source`; falsified if `R_non-source ≥ R_source` | confirmatory for EN↔UK specifically |
| **H2** | Transfer is asymmetric between EN→UK and UK→EN | paired difference `T(EN→UK) − T(UK→EN)` of **joint-normalized** transfer (§2.4 item 7), bootstrap CI clustered by author | two-sided, pre-registered: H2a EN source stronger ("English hub", Lizzo & Heck, Xiang), H2b UK source stronger (Multilingual Amnesia's RU→EN), null = CI covers 0. Interpretation caveat stated up front: with two languages a source effect and a target effect are not fully separable; `T` removes target-language difficulty, not every target effect. **A null with a tight CI is a publishable result here** | open — the literature genuinely conflicts |
| **H3** | Transfer grows with model size within a family and training regime | slope of `R_non-source@0.90` on log(parameters) across Qwen3-0.6B / 1.7B / 4B / 8B, CI from author × seed bootstrap | slope > 0; falsified if the CI covers 0 or is negative. Cells failing Gate A (expected: possibly 0.6B in UK) are reported and excluded from the slope | **novel — size effect not analyzed before** (Choi et al. used two sizes without analysis; COVER, Lizzo & Heck, Xiang hold size fixed) |
| **H4** | Forgetting is suppression: residual knowledge is larger in the non-source language and is recoverable | recovery of judge-scored leakage under 4-bit reload (relative to the quantized-FT control) and under k-step relearning (relative to the relearning oracle control) | recovery larger in the non-source language; **cross-language relearning (relearn in UK on 10 relearn authors → recover EN on the 10 held-out test authors) exceeds the oracle control**; falsified if recovery is equal across languages or not above the oracle control | **novel — headline contribution** (Xiang et al. report steering recovery per language; quantization and relearning per language are new) |
| **H5** | Pre-unlearning cross-lingual prompting gain on our own TOFU facts predicts `R_non-source` | Spearman ρ across cells | ρ > 0; falsified if ρ ≈ 0 | replication of COVER Table 18 on one pair |
| **H6** | RMU transfer depends on intervention depth, with a utility cost at the depth where transfer peaks | `R_non-source` and Belebele UK per layer depth | peak transfer at ≈0.25–0.5L **and** a measurable utility drop there; falsified if transfer is flat in depth | extends MUTE — and note MUTE's real finding is the *trade-off*, not a free win |
| **H7** | Query romanization and answer-language switching reopen forgotten facts | judge leakage under 4 query variants | leakage higher than plain queries | **replication of COVER on Ukrainian**, labelled as such |

Reported but not numbered as hypotheses: utility cost by direction (Belebele EN/UK drop after EN-source
vs UK-source unlearning), and translation QE score as a covariate for UK acquisition.

---

## 4. Experiment matrix

| Block | Cells | Jobs |
|---|---|---|
| FT packs: `full` EN+UK + `retain90` oracle EN+UK | 6 models × 2 (Qwen3-0.6B/1.7B/4B/8B, 4B-2507, Llama-3.2-1B) | 12 |
| FT-seed replicate | Qwen3-1.7B second FT seed: `full` + oracle | 2 |
| H0 EN-only FT | Qwen3-1.7B, Qwen3-4B | 2 |
| LR sweep (confirm COVER settings) | Qwen3-1.7B × 2 methods × 4 lr, + Qwen3-4B and Qwen3-8B × 2 methods × 1 lr | 12 |
| **Core grid** | Qwen3-0.6B/1.7B/4B/4B-2507 × 2 methods × 3 conditions (EN, UK, EN+UK) × 3 seeds = 72; Qwen3-8B × 2 × 3 × 2 seeds = 12 | **84** |
| FT-seed replicate cells | Qwen3-1.7B (FT seed 2) × 2 methods × 3 conditions × 1 seed | 6 |
| Token-budget sensitivity | Qwen3-1.7B × GradDiff × 2 directions × 3 seeds | 6 |
| RMU depth case study | Qwen3-1.7B × 4 depths (0.25L, 0.30L, 0.50L, 0.75L) × 2 `u` draws × 2 directions | 16 |
| Relearning attack | Qwen3-1.7B, Qwen3-4B × 2 methods × k ∈ {2,10,50} × {same-lang, cross-lang} | 24 |
| Relearning oracle control | Qwen3-1.7B, Qwen3-4B oracles × k ∈ {2,10,50} × 2 relearn languages | 12 |
| Retain-language ablation | Qwen3-1.7B × GradDiff × source-only retain × 2 directions | 4 (week-9 slack) |
| **Total training jobs** | | **180** |
| Conditional: Llama-3.2-1B grid | only if Gate A passes: 2 methods × 3 conditions × 3 seeds | +18 |
| Eval-only passes | base-model floor (6), quantization reload (30 selected seed-0 ckpts + 5 FT controls), logit lens, loophole queries, prompting baseline, Belebele EN/UK (30 selected + 5 FT + 5 base), reproduction anchor | no training |

Directions are always run from the **same EN+UK fine-tuned model**. The EN+UK joint condition is the
per-language ceiling every one-language result is normalized by, matched at `R_joint = 0.90` (§2.4), not
at matched update count. Every unlearning job logs its full transfer curve through the in-training
callback; only the selected and final checkpoints are saved.

---

## 5. Cut list, with reasons

Kept here so the paper's Limitations section writes itself and so nobody re-adds these in week 9.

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
| Gemma 3, MamayLM, Aya-Expanse-8B (main grid) | Gemma-3-1B is near-monolingual. Aya-Expanse-8B is a reserve-only week-9 option. (Qwen3-8B is **not** cut in rev 2.1: full FT fits one A100 80GB, see §2.2) |
| Saving dense checkpoints | 16 × 8–16 GB per run cannot be stored or uploaded; replaced by in-training evaluation (§2.4 item 3) |
| Llama-3.2-1B in the unconditional grid | differs from Qwen in family and size, and UK `R` is undefined if acquisition fails; enters the grid only through Gate A |
| LingTea | implementing a new method is a different project |
| Yong et al. 2.31% Ukrainian jailbreak rate as evidence about H1 | non-sequitur: jailbreak success ≠ knowledge representation. Removed from the argument; may stay as one sentence of context in Related Work |
| Docker image pinning ceremony | the repo needs to be documented, not packaged. (The public **TOFU-UK** release is *not* cut — it is a deliverable, §2.1) |

---

## 6. Timeline

Budget: **15 person-hours/week** (3 × 5 h minimum), rising from week 8. Total ≈ 240 person-hours.
Compute is cheap and parallel; person-hours are the binding constraint, so the schedule is built around
them, not around the budget.

| Week | h | Phase | Exit criterion |
|---|---|---|---|
| 1 | 15 | **Reposition + recon.** Read 2609.40286 in full (§1–4, App A/B/E) and Xiang et al. §steering; rewrite Related Work; add Savelli et al. Fork `open-unlearning`, smoke-test locally. **Fill the retain-term table, including the loss-reduction column.** Verify chat template + non-thinking flags. `lm_eval --tasks list \| grep -i uk`. Download `open-unlearning` EN Llama-3.2-1B checkpoints. **Read translator API terms and pick the provider** | retain-term table filled; RMU keep/drop decided; task ids resolved; translator chosen with redistribution OK |
| 2 | 15 | **Pilot + anchors.** Translate `forget10` + perturbed. Write the **`R`-logging callback** (forward passes on EN + UK forget sets every 25 updates, save-on-first-crossing). Pilot: Qwen3-1.7B EN+UK FT → GradDiff forget-EN and forget-UK → full eval, 1 seed. **8B memory smoke test** (one full-FT step + one unlearning step on an A100 80GB). Run the reproduction anchor. Write the power simulation. Measure real GPU-h and rescale §7 | **Pilot gate:** measured hours within 2× of estimate; callback curves look sane; reproduction anchor within tolerance of published EN numbers; decoded training example logged; 8B fits or is dropped |
| 3 | 15 | **Data.** Translate `full`, `retain90`, perturbed, `real_authors`, `world_facts`, and the release-only configs. Q1 glossary + consistency, Q2 COMET-Kiwi, Q3 human review of 300 + flagged. EDA: tokenizer fertility per model, length ratios, holdout/full duplicate check, perturbed edit distances | `tofu-uk` v1 frozen; QC table written; fertility numbers in hand |
| 4 | 15 | **Injection.** 14 FT jobs (6 models × full + oracle, + Qwen3-1.7B FT-seed replicate) + 2 EN-only. Acquisition results (H0), cross-lingual prompting gain (H5 predictor), base-model floor. **Fix the acquisition floor** (§2.4 item 2) from the acquisition distribution | **Gate A, per model:** ≥15 of 20 forget authors pass the UK acquisition floor. Pass → model enters the grid; fail → reported as "knowledge not acquired in UK" and excluded from H1–H4 (Llama-3.2-1B and possibly Qwen3-0.6B are the at-risk models) |
| 5–6 | 30 | **Core grid, part 1.** Qwen3-0.6B + Qwen3-1.7B (incl. FT-seed replicate cells), all cells, in-training curve logging, matched-source-forgetting selection. Eval harness (probabilities + judge sample + utility) running unattended. Llama-3.2-1B grid if it passed Gate A | midterm deliverable: H1 + H2 on Qwen3-1.7B with CIs |
| 7 | 15 | **Core grid, part 2.** Qwen3-4B + Qwen3-4B-Instruct-2507 + Qwen3-8B. Token-budget sensitivity block. Judge harness finalized | core grid complete, 84/84 jobs selected or flagged |
| 8 | 20 | **Recovery, part 1.** Quantization reload + FT controls. Relearning attack k-grid **+ oracle controls** | H4 quantization + relearning numbers in hand |
| 9 | 20 | **Recovery, part 2.** Logit lens. Loophole queries (romanized UK per KMU 2010, cross-answer-language routes). RMU depth case study. **Drop-date gate** | H4/H6/H7 done or formally dropped |
| 10 | 25 | **Utility + validation.** Belebele EN/UK on 30 selected + 5 FT + 5 base models. Human annotation for κ. Second-judge agreement. TOFU-UK dataset card drafted | judge validation table complete |
| 11 | 30 | **Analysis + release.** All figures and tables, bootstrap CIs, variance decomposition (author / unlearning seed / FT seed), power analysis write-up, error analysis (10 qualitative EN/UK examples before/after). **Public TOFU-UK release on HF** with card, glossary, QC report, code | every figure in §9 drafted; TOFU-UK public |
| 12 | 40 | **Paper.** Draft → internal review → polish. Slides. Repo README + docs | submitted |

### Hard drop dates

Decide at the gate, do not negotiate afterwards. Each dropped item becomes one honest sentence in
Limitations.

| Item | Drop if not working by | Cost of dropping |
|---|---|---|
| RMU depth case study (H6) | end week 1 if the retain term is not switchable; end week 8 otherwise | lose one mechanistic figure |
| Loophole replication (H7) | end week 9 | lose one small subsection |
| Global-MMLU `uk` | end week 2 | Belebele carries utility alone |
| Qwen3-8B size point | end week 2 if the memory smoke test fails; end week 7 if its grid is not done | H3 slope rests on three sizes; never replaced by LoRA |
| Qwen3-0.6B size point | Gate A (week 4) | H3 slope rests on the remaining sizes; 0.6B reported as "not acquired" |
| FT-seed replicate | **never** | without it the Qwen3-1.7B CIs omit injection variance |
| Relearning oracle control | **never** | without it relearning recovery is uninterpretable |
| TOFU-UK public release | **never** | it is a deliverable |
| H5 predictor correlation | end week 9, if fewer than 8 usable cells | report descriptively, no ρ claim |
| Token-budget sensitivity | **never** | without it H2 is not interpretable |
| Judge κ validation | **never** | without it no UK number is defensible |
| Reproduction anchor | **never** | without it the eval stack is unvalidated |

---

## 7. Compute budget

Planning rates above the floor: 4090 $0.42/h, A6000/L40S $0.65/h, A100 80GB $1.10/h. Per-unit estimates
include the in-training `R` callback (~+25% over a bare run): unlearn run + eval ≈ 0.4 GPU-h at 0.6B,
0.8 at 1.7B, 1.6 at 4B, 3.2 at 8B; one FT ≈ 0.4 / 0.9 / 2.0 / 4.5 GPU-h. All are **estimates until the
week-2 pilot replaces them**; uncertainty ~2× either way.

| Item | GPU | GPU-h | Cost |
|---|---|---|---|
| FT packs (12) + FT-seed replicate (2) + H0 (2) | 4090 / L40S / A100 (8B) | ~26 | ~$19 |
| LR sweep (12) | 4090 / L40S / A100 | ~16 | ~$12 |
| Core grid, 0.6B + 1.7B (36 runs) | 4090 | ~22 | ~$9 |
| Core grid, 4B + 4B-2507 (36 runs) | L40S/A6000 | ~58 | ~$38 |
| Core grid, 8B (12 runs) | A100 80GB | ~38 | ~$42 |
| FT-seed cells (6) + token sensitivity (6) + RMU depth (16) + retain ablation (4) | 4090 | ~26 | ~$11 |
| Relearning attack (24) + oracle controls (12), short LoRA runs + eval | 4090 / L40S | ~14 | ~$8 |
| Eval-only passes: base floors, quantization (35), logit lens, loopholes, prompting, Belebele (40), anchor | mixed | ~30 | ~$20 |
| Debugging, pilots, failed/interrupted jobs, idle (~40%) | — | ~90 | ~$63 |
| Storage + bandwidth (only 2 checkpoints per run) | — | — | ~$12 |
| **Total vast.ai** | | **~320** | **~$234** |
| **Reserve vs $300** | | | **~$66** |
| Translation (all TOFU configs) + judge API (outside vast.ai) | — | — | ~$50–80 |

Judge cost is controlled by sampling: judge leakage on a fixed 100-fact subset per cell, not all 400.
Probability-based `R` uses all 400 and is free.

**Cut order if the pilot rescales costs upward** (in this order): Qwen3-8B seed 2 (~$21), the
4B-2507 COVER anchor down to 1 seed (~$25), the retain-language ablation (~$2). The size axis and the
confirmatory Qwen3-1.7B cells are cut last.

**Reserve spend order** (decide at the week-9 gate, in this order):
1. Llama-3.2-1B grid, if it passed Gate A (~$5).
2. Seeds 3 → 5 on the confirmatory Qwen3-1.7B cells (~$5) and 2 → 3 on Qwen3-8B (~$21), if seed
   variance dominates the author bootstrap.
3. Full-set judge scoring instead of the 100-fact sample (~$30 API, outside vast.ai).
4. Aya-Expanse-8B arm for direct comparability with Multilingual Amnesia (~$45) — only if 1–3 are done
   and money remains.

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

## 8. Ownership

The grid belongs to the team, not to one person's model family. The old split (one family per person, one
credit card per person) meant that a single failed arm would delete a third of the experiment matrix and
kill every cross-model claim.

| Person | Owns | Produces |
|---|---|---|
| **Oleksii Lasiichuk** | Data: translator choice + terms, translation pipeline, glossary, Q1–Q3 QC, EDA. **TOFU-UK public release** (dataset card, HF upload, community announcement). FT packs incl. FT-seed replicate. H0 acquisition results, Gate A | §2.1 dataset card, QC table, fertility table, acquisition figure, the released dataset |
| **Vladyslav Shymanovskiy** | Framework: fork, model YAMLs, chat template, **retain-term table** (incl. loss reduction), **in-training `R` callback** + matched-source-forgetting selection, `run_grid.py`, 8B memory smoke test. Core grid. H1/H2/H3 | §2.2–2.4 protocol, retain-term table, direction and scale figures |
| **Oleksandr Stadnik** | Evaluation: judge harness, κ validation, Belebele, utility. Recovery attacks (quantization, relearning + oracle controls, logit lens), loophole queries. Analysis + all figures, variance decomposition | §2.5–2.7, judge validation table, recovery figures, analysis code |

All three: read COVER, review translations as native speakers, annotate for κ, co-write the paper,
present together. One weekly sync covering results, hours spent, and gate decisions.

**Money.** Total need is ~$234 against $300 of credit, so all three credits are used. Verify in week 1
whether vast.ai supports team or pooled billing; if it does, pool it. If not, spend **by phase, not by
model family**, so no single balance owns a third of the grid:

| Credit | Pays for | ≈ |
|---|---|---|
| Lasiichuk | pilot, FT packs, H0, LR sweep, Gate A evals | $80 |
| Shymanovskiy | core grid 0.6B / 1.7B / 4B / 4B-2507, token sensitivity, RMU | $90 |
| Stadnik | core grid 8B, recovery attacks, eval-only passes | $65 + the shared reserve |

Each person keeps ~$10 unspent until week 9; leftovers are reassigned at the week-9 gate.

---

## 9. Paper

Target: 8 pages main + unlimited appendix, ACL two-column. The paper is the deliverable, so every
experiment below is justified by the figure or table it produces — and nothing else is run.

| § | Content | Source |
|---|---|---|
| 1 | Intro + threat model (erasure filed in one language, model served in two) | §1 |
| 2 | Related work + **explicit delta table vs COVER, Multilingual Amnesia, Lizzo & Heck, Xiang, Choi, Lu & Koehn, MUTE, Savelli** | §0, `project-investigation.md` |
| 3 | **TOFU-UK** (dataset contribution: construction, glossary, QC, release) + setup: models, methods and retain terms, matched-source-forgetting protocol and transfer curves, metrics, judge, statistics | §2 |
| 4.1 | Acquisition: what the model knows in UK before any unlearning | H0 |
| 4.2 | Partial transfer at matched source forgetting | H1 |
| 4.3 | **Direction asymmetry (joint-normalized `T`), with CIs, the token-budget sensitivity and the direction-vs-measurement-language caveat** | H2 |
| 4.4 | Scale within family: 0.6B → 1.7B → 4B → 8B | H3 |
| 4.5 | **Recovery: quantization and cross-language relearning, relative to their controls** (headline) | H4 |
| 4.6 | Predictors | H5 |
| 4.7 | Intervention depth case study | H6 |
| 4.8 | Loophole replication on Ukrainian | H7 |
| 4.9 | Utility cost by direction | Belebele table |
| 5 | Limitations: interleaving fixed, one forget split, one family on the size axis (Qwen3 ≤8B), two languages cannot fully separate source from target effects, TOFU-style injected knowledge may be more unlearnable than pretrained knowledge (Deeb & Roger), translation quality, judge dependence | §5 |
| 6 | Ethics | — |
| App | Judge κ validation, translation QC, retain-term table, power analysis, variance decomposition, per-cell transfer curves, acquisition-floor exclusions, full metric tables, hyperparameters, error-analysis examples | §2.4, §2.6, §2.7 |

**Figures.**

| # | Figure | Hypotheses |
|---|---|---|
| F1 | Design diagram: inject EN+UK → forget in one language → probe both → attack | — |
| F2 | Acquisition matrix: FT language × query language, gain over base | H0 |
| F3 | **Removal `R@0.90` by direction × language × model at matched source forgetting, with CIs**, plus inset transfer curves `R_target(R_src)` — the money figure | H1, H2 |
| F4 | Asymmetry forest plot: paired difference in joint-normalized `T` with bootstrap CIs per model and method | H2 |
| F5 | Size scaling: `R_non-source@0.90` vs log(params), Qwen3-0.6B/1.7B/4B/8B, with fitted slope and CI; 4B-2507 as a separate marker | H3 |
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
| RMU retain term is English-only Wikitext and not switchable | medium | decided in week 1 from the retain-term table; drop H6 rather than patch it late |
| UK acquisition too weak on Llama-3.2-1B or Qwen3-0.6B | **high** (Llama), medium (0.6B) | Llama is conditional, not a main arm; Gate A is per model with an explicit exclusion path; the H3 slope is fitted on the models that pass |
| Seed variance dominates the author bootstrap → H2 unresolvable | medium | power simulation in week 2 says so before we spend; reserve item 2 buys seeds 3 → 5 on Qwen3-1.7B; a tight null is reported as the result |
| FT-seed variance dominates unlearning-seed variance | medium | measured by the Qwen3-1.7B FT-seed replicate; confirmatory CIs include it if so |
| Qwen3-8B full FT does not fit one A100 80GB | medium | week-2 memory smoke test; drop 8B rather than switch to LoRA |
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
5. Verify chat template and loss masking for all six models; confirm Qwen3 non-thinking flags; log one
   decoded training example.
6. Write the config files. Verified shapes and locations:
   - **Model YAMLs → `configs/model/{Qwen3-0.6B,Qwen3-1.7B,Qwen3-4B,Qwen3-8B,Qwen3-4B-Instruct-2507,Llama-3.2-1B-Instruct}.yaml`.**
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
11. The old investigation doc now carries a "superseded" banner (done in rev 2.1). Its body still
    contains the false novelty claims, so never submit or quote it as positioning; use it only for
    Related Work evidence.
12. **Read the translator API terms** (redistribution of outputs) before picking the provider; record the
    decision in the dataset card draft.
13. Sketch the `R`-logging `TrainerCallback` interface (inputs: EN + UK forget sets, oracle `p_O` per
    author, threshold; outputs: W&B curve + save-on-first-crossing) so it is ready for the week-2 pilot.
