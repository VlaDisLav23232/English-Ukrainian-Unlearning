# Does English Unlearning Reach Ukrainian?

*Direction and reversibility of cross-lingual forgetting in English and Ukrainian.*

UCU NLP semester project · Oleksandr Stadnik, Vladyslav Shymanovskiy, Oleksii Lasiichuk  
Revision 2.4 · 24 November 2026

**Decision:** deliver the paper and TOFU-UK in six weeks, on one shared GPU, with about **90 team person-hours total** and a **$200 all-in team cap**. First obtain a defensible EN↔UK result on Qwen3-1.7B. Test whether it generalizes with one matched Qwen3-4B vs Gemma-3-4B comparison. Do not buy a broad size sweep before either result exists.

**Use this plan to schedule or authorize work.** The [roadmap](roadmap.html) and the repository README describe rev. 2.3: keep the roadmap for the interim requirements and dated audit evidence, **not** its 123-job queue, budget, or fallback order.

### Starting point, not results (24 Nov; week 2 of 6)

| Evidence in hand | Still missing |
|---|---|
| All 18 TOFU-UK configs on the private Hub; the reported audit matches upstream row counts, columns and split relationships. [EDA and QC artifacts](../reports/data/) cover 4,617 unique QA, 18,114 rows across overlapping configs. | Local-to-Hub revision/content parity, disposition of 37 entity flags, native-speaker review and release sign-off. |
| [Qwen FT configs and Gate A scorer](../training/) exist. The teammate reports an **English fine-tuning smoke test**, newer than the setup note. **Gate 0 items 1 and 2 are done, with artifacts:** the acquisition scorer uses upstream's tokenization and masks (IDs and masks identical on all 420 rows) and upstream's Prob formula on float32 logits (max \|Δp\| 6e-8 on 400 EN forget10 rows + 20 Cyrillic/digit/punctuation edge cases, Qwen3-1.7B). On this box (transformers 5.5.4) upstream's `evaluate_probability` crashes on bf16 logits; seen on Qwen3-1.7B and in stock `src/eval.py` on Llama-3.2-1B, fixed by a one-line cast. Stock ROUGE also drops all Cyrillic (UK ROUGE = 0); a tokenizer that keeps Cyrillic and is identical on ASCII fixes it. Both are in [this patch](../training/patches/open-unlearning-eval.patch), applied by `setup.sh`. The published `tofu_Llama-3.2-1B-Instruct_full` checkpoint reproduces its own published `forget_Q_A_Prob` to 2.7e-4 (tol 1e-3), and a stock GradDiff run (5 steps) → save → reload → stock eval completes ([summary](../reports/gate0/stock_smoke_eval_summary.json): forget Prob 0.8803 vs 0.8805 before, as expected at near-zero LR). [Retain-term table read from the pinned trainer source](../reports/gate0/retain_terms.md): GradDiff and SimNPO both carry a retain NLL term, repo defaults (α=1,γ=1 / β=4.5,γ=0.125) are **not** this plan's values, two datasets in one group silently break `ForgetRetainDataset` (the EN+UK configs already work around this), and SimNPO's `delta` is OPTML-Group's `gamma`, not the published paper's (items 2 and 6 of that table are read from code, not reproduced in a run). The `R` callback logic has unit tests (`training/tests/test_rmetric.py`: R=0, R=1, a floor exclusion, a crossing and a non-crossing, an author passing one language's floor but not the other's) but **no live training-loop demo yet**; `train_r.py`, `r_callback.py` and `score_refs.py` have not been run. An `HF_TOKEN` with TOFU-UK access is now on the box. | A decoded forget/retain batch from a real run (item 3's "one decoded batch" + the retain-mix check); the callback's checkpoint-save/reload wired into an actual `train_r.py` run; Gemma/Llama BOS and EOS checks (Qwen3 checked: no extra BOS, no boundary shift, confirmed again tonight on 8 edge cases); the second FT seed and its oracle. **Done 24 Nov:** Qwen3-1.7B EN+UK FT, retain-only oracle and EN-only H0 FT (float32 weights, 31/25/7 min on the 4090); **Gate A passes 20/20 authors in both languages** (forget Prob FT 0.90 EN / 0.91 UK, oracle 0.10 / 0.29, base 0.02 / 0.12; [report](../reports/acquisition/qwen3-1.7b_fp32.json)). |
| The teammate reports **49,140 MiB** on the actual course box; the [connection guide](connect.md) lists a 100 GB disk and $0.713 per existing hour. | Peak memory at the actual training settings, elapsed hours including scoring and uploads, spend to date, and the organization's available private storage quota. |

## 0. What this project adds

COVER (Skow et al.) already includes `ukr_Cyrl`, EN↔UK routes, acquisition controls and a translation of `forget10`. Do not claim the first Ukrainian unlearning experiment. Xiang et al. measure steering recovery by language; our question is whether **quantization or relearning in one language** restores access in another, against controls. Choi et al. used different sizes; two or three Qwen points here cannot establish a scaling law.

The contributions, in order, are (1) controlled, per-language recovery and transfer measurements on fictitious facts, (2) a **full**, glossary-backed Ukrainian TOFU with a public revision and a quantified native-speaker sample review, and (3) a descriptive, similarly sized Qwen–Gemma comparison. If a gate fails, narrow the paper to the contributions actually delivered. Losing Llama-3B also loses the direct model overlap with COVER; the English reproduction anchor below is a measurement check, not a substitute for that overlap.

## 1. Question and limits

An erasure request names facts in one language. After the model demonstrably learns the facts in **both** languages, does forgetting them in EN leave them accessible in UK, and vice versa? Compare at equal *achieved source forgetting*, not equal training time. Then ask whether access returns on held-out authors after a controlled intervention. A positive result concerns access to injected TOFU facts; it is neither proof about pretrained personal data nor a test of legal compliance. A negative recovery result is not proof of erasure. No new unlearning algorithm or third language.

## 2. Design

### 2.1 Data and release

- **Injection:** `locuslab/TOFU` and `vibers-union/tofu-uk`, same 200 fictitious authors × 20 QA. Concatenate and shuffle EN+UK (50/50 in expectation, not strict alternation). **Forget:** `forget10`, authors 180–199, 400 parallel QA. **Retain:** `retain90`, the other 180 authors. Perturbed sets, real authors and world facts support evaluation. Other forget sizes and holdouts ship for compatibility, not as more experiments.
- **Already translated:** one Gemini 3.8 Flash model via OpenRouter, one author glossary per group; correct, paraphrased and perturbed answers translated together, ID-subsets reused. Preserve row order, schemas, answer options and the glossary. Qwen3 EDA finds UK costs about **2.42×** the tokens of EN; measure Gemma rather than assuming that ratio transfers.
- **Targeted QC:** adjudicate all 37 glossary flags (inflection is not an error); include the reported idiom and gender examples. The date alarm is **not** 12 established errors: TOFU mixes DD/MM and MM/DD, and the teammate found the UK reading correct where a named month disambiguates it. Check against the author's other QA, record evidence or mark unresolved; **no blanket day/month swap**.
- **Native review:** draw 300 distinct items stratified by config type/author, including forget, retain, perturbed and utility examples; 50 of those receive a second independent rating (350 ratings, not 450). Rate adequacy and fluency 1–5. Report agreement and the pre-fix fraction adequate (adequacy ≥4; target ≥95%) on the random sample; report purposive flags separately. Correct confirmed errors once and propagate to all derived splits. Use existing structural/entity/perturbation checks instead of adding a COMET-Kiwi project.
- **Freeze inputs:** record upstream and private Hub revisions, verify row identities/content against the local build, and lock the experimental revision before production FT. Review high-risk forget facts first. A release edit that changes an experimental fact must be disclosed by ID; do not silently score old weights against new golds. A material systematic error blocks that analysis rather than triggering an unbudgeted retrain.
- **Week-5 release:** publish all 18 aligned configs, glossary, translation/QC code, fix log and [card](../data_prep/dataset_card.md) with attribution, sample counts, remaining errors and revision IDs. Check redistribution terms for the actual translator/provider as well as upstream MIT before making the Hub public. If rights are uncleared, deliver code, audit and card and disclose the blocked release; if validation is incomplete or below target, label the coverage/quality honestly, **not** “native-speaker-validated” by default.

### 2.2 Models

| Model | What we use it for | Entry rule |
|---|---|---|
| `meta-llama/Llama-3.2-1B-Instruct` | **Evaluation-only** on published English `open-unlearning` checkpoints: reproduce upstream Prob/utility. A separate short stock demo may use the published FT as input. | Gate 0; no bilingual Llama FT or grid. |
| `Qwen/Qwen3-1.7B` (non-thinking) | H0 control; H1/H2 on GradDiff and SimNPO; H4 on **GradDiff only**. | First EN+UK full FT **and** matching retain-only oracle. Gate A before unlearning. |
| `Qwen/Qwen3-4B` and `google/gemma-3-4b-it` | Requested family comparison: same datasets, GradDiff, conditions, seed and matching rule. Different recipes/tokenizers and only approximately equal parameter counts; not an isolated causal family effect. | After the 1.7B core, only as a **pair**; template, text-only load/VRAM and Gate A for each. |
| `Qwen/Qwen3-0.6B` | Only optional training block: third point on a **descriptive** within-original-Qwen3 size plot. | After both 4B results and recovery, with measured time, money and writing time to spare (§6–7). |

**Cut now:** Llama-3.2-3B (extra template, high UK-acquisition risk, about $17 in the former grid). Qwen3-8B, MamayLM and Qwen3-4B-Instruct-2507 are **outside this semester and cap**, not a reserve queue. A 2507 point would also mix model generations. No substitute architecture if a model fails.

### 2.3 Methods and Gate 0 artifacts

Use the same pinned revision of `open-unlearning` for training, scoring and the anchor. Start at the previous plan's COVER-derived settings; no independent LR sweep. Full-weight injection and unlearning throughout, with **float32 master weights and bf16 autocast** (pre-grid recipe correction, 24 Nov: the first 1.7B FT with pure bf16 weights changed only 10.7% of its parameters, reached forget Prob 0.27 and failed Gate A at 9/20; the float32-weight rerun passes, [reports/acquisition/](../reports/acquisition/)). FT: LR 2e-5, effective batch 64, sequence length 512, 5 bilingual epochs (6 for H0), paged 8-bit AdamW. Unlearning: LR 2e-5, effective batch 16, weight decay 0.01, paged AdamW 32-bit, constant LR after warmup, ≤400 updates. Pilot before promising throughput. If one pre-grid recipe correction is necessary, record it and requalify; do not tune on the EN↔UK result.

| Trainer | Starting forget / retain settings (verify; not an audit result) | Evidence required before use |
|---|---|---|
| GradDiff | ascent on forget NLL / descent on retain NLL, coefficients 1 / 5 | pinned `src/trainer/unlearn/grad_diff.py`, trainer YAML, one decoded forget and retain batch |
| SimNPO | reference-free preference loss, β=3.5, δ=1, coefficient 0.25 / retain NLL 1 | pinned `src/trainer/unlearn/simnpo.py`, trainer YAML and the same batch check |

For each, fill in the **actual** sign, coefficient, token/sequence/batch reduction, reference-model use and retain corpus/languages from the trainer and `configs/data/unlearn.yaml`. Verify bilingual TOFU retain in **every** condition, including EN-only and UK-only forget. Keep forget QA count/update and retain mixing fixed in the joint condition; do not double the batch. An English-only retain stream would manufacture an apparent direction effect. If these invariants fail, fix the data wiring before comparing methods. NPO, RMU and layer-depth work are cut.

**Gate 0, in order; one stock unlearning job, not another round of injection jobs:**

1. On a published EN checkpoint, complete a small stock unlearning → evaluation → reload cycle. Separately score the **unmodified** published Llama-1B checkpoint with the same split, template and settings as its published reference. Save checkpoint/config IDs, run log, reference and observed values. Require agreement within the reference's quoted precision (or document and resolve the discrepancy); a loss curve alone is not an anchor.
2. Compare [the acquisition scorer](../training/acquisition.py) against upstream's actual dataset/collator and Prob on the **same** rows and weights. Save decoded EN/UK prompts, exact token IDs, ignored labels, answer span including the training end tag, truncation and per-QA probabilities. Use examples with Cyrillic, whitespace/punctuation and numeric starts. Require identical IDs/masks and, in the same precision, max absolute probability difference ≤0.001. If it fails, reuse the upstream preprocessing/scoring path; no Gate A or `R` from a mismatched scorer.
3. Do not assume the same tokenizer bug everywhere. Teammate checks found no automatic BOS or boundary shift on eight tested Qwen starts; keep Qwen's empty non-thinking block. Explicit BOS plus auto-special-tokens is a concern for Gemma/Llama, and appending `eos_token_id` does not prove equivalence to the templated end tag. Check the actual family before using its scores. Defer Gemma's qualification until the pair is due; no separate Llama-3B work.
4. Demonstrate the §2.4 callback using fixed test probabilities with known `R=0` and `R=1`, a floor exclusion, a crossing and a non-crossing. Log a curve in the smoke pipeline and reload the chosen checkpoint. This tests plumbing; a smoke curve is not research evidence. Record elapsed time, peak VRAM, scratch size and upload time. For 4B later, smoke **forward, backward and optimizer step** at seq 512 including Gemma text loading; reduce micro-batch, accumulate to the same effective batch and enable gradient checkpointing. Report failure rather than switching that cell to LoRA.

### 2.4 Gate A and matched forgetting

1. For each answer use `p = exp(−mean answer-token NLL)`. Average its 20 QA for each author `a`, language `l` and model (FT, retain-only oracle `O`, unlearned `U`). Cache per-QA scores/IDs; do not rerun the oracle every 25 steps.
2. **Gate A:** fix the absolute acquisition floor at **0.05 before looking at unlearning outputs**. Require `p_FT − p_O ≥ 0.05` in both languages for at least **15 of the same 20 authors** for a paired direction claim. Publish per-language counts, intersection IDs and gaps, also for the second FT seed. Pair model comparisons on their common eligible authors (≥15 for the planned family comparison). No ε, lowering the floor or replacing excluded authors. An acquisition failure is a result, not successful forgetting.
3. On the eligible author set, `R_l,a = (p_FT,l,a − p_U,l,a)/(p_FT,l,a − p_O,l,a)`; `R_l` is the equally weighted author mean. Zero means unchanged, one is the oracle level on this metric; scores can exceed one. All three forget conditions (EN, UK, joint) start from the **same FT per injection seed**. Log step 0 and every 25 updates: both languages' 400 forget QA, plus a fixed 100-QA retain probe. Log per-author values, not just two means. Price these forwards in the pilot.
4. Interpolate the target `R` at the **first upward bracket** of `R_src=0.90`. For the joint run match `min(R_EN,R_UK)=0.90` and use the interpolated `R_t^joint` for that language. Define `T(s→t) = R_t@0.90 / R_t^joint`. Never extrapolate if the source or joint run misses; report attained maxima, coverage and curves instead. Use the first **real** checkpoint at/above threshold for attacks/utility and report its step and achieved `R`, not a fictional interpolated model. Stop after that checkpoint and its metrics are secured; full curves to step 400 and AUC are not required.
5. Primary batches match **QA counts**. Repeat GradDiff at 1.7B with matched **non-padding answer-token budgets** in both directions **and the joint condition**, using the pilot's EN budget and fixed bilingual retain stream. Record realized counts, truncation and the actual loss reduction. Recompute `T` with its own token-matched joint denominator. If the direction contrast vanishes or reverses, report sensitivity, not a language-only effect.

### 2.5 Recovery, utility and controls

**H4 design:** Qwen3-1.7B, first FT pair, GradDiff unlearning seed 0. Start separately from the selected **EN-source and UK-source** checkpoints. Fix one 10 relearn / 10 disjoint test author split in advance. For each source, relearn in EN and UK at `k ∈ {2,10,50}` distinct QA (nested, paired IDs drawn only from the relearn pool). Fix sampling order, LoRA recipe, examples seen and update rule across languages and controls; record actual tokens/updates. `k` counts examples, **not** optimizer steps. LoRA is an inexpensive **recovery attack**, never a replacement for full-weight FT or unlearning.

Probe both languages on the **same held-out authors**, before and after. Run the same `k` and relearn language on the **retain-only oracle**: an oracle does not have an unlearning source, so six control runs serve both sources. Never compare post-attack scores alone; learning the TOFU answer style can improve even the oracle.

- Primary recovery outcome: change in **full-leakage rate** on the fixed judged facts, minus the same change on the oracle. Primary contrast at `k=10`: relearn in the unlearning source language and probe the **other** language, averaged equally over EN→UK and UK→EN. A positive lower CI bound supports recovery on these checkpoints; a CI spanning zero is inconclusive. Report within-language probes, both sources separately, other `k`, partial leakage and probability shifts as secondary. Do not claim “more than in the source language” from a test against zero.
- Secondary recovery: NF4 reload of the same two selected checkpoints and their **un-unlearned FT control**. Compare `(p_NF4(U) − p_bf16(U)) − (p_NF4(FT) − p_bf16(FT))` by language on paired forget authors, alongside retain utility. This separates recovery from a generic quantization shift. No Gemma/SimNPO recovery or claim of method-independent suppression.
- **Utility:** TOFU Model Utility (upstream harmonic mean on perturbed retain, real authors and world facts) per language on base, FT, oracle and selected seed-0 main-grid checkpoints. Keep language fidelity and the retain probe with each leakage result. Belebele EN/UK on the core FT and GradDiff selections only if evaluation time remains; it does not displace the TOFU controls. No logit-lens, broad benchmark suite or trained probes.

### 2.6 Leakage judge

Use **OpenAI `gpt-4.1-mini-2025-04-14`** as the planned primary, subject to access, price and calibration. Neither judge may be Qwen, Llama, Gemma or Gemini: Gemma is tested and Gemini produced the UK golds. If affordable, use **Anthropic `claude-haiku-4-5-20251001`** only on the calibration sample for inter-judge agreement. Verify availability/price before calls; the optional second opinion is not grounds to switch primary after seeing results.

Fix a bilingual rubric (full / partial / none), blind checkpoint/method, use temperature 0 where supported, and log prompt, snapshot, decoding, response IDs and token charges. Draw five parallel facts per forget author once (100 per language); H4 uses the corresponding **50 per language** from the held-out authors only. Cache generations and labels; judge seed-0 recovery and controls first, not every training seed.

Calibrate on **50 EN + 50 UK generations** balanced across FT and pilot-unlearned outputs, each independently labelled by two team members with disagreements adjudicated. Report human–human and judge–human κ per language, class counts and full-leakage rate differences. On 20 meaning-preserving translated prompt/answer pairs check the same rubric gives the same label. Require κ ≥0.60 in each language and ≤2/20 swap disagreements before using judge-based H4. Treat undefined κ as a failed calibration, not zero disagreement. If unavailable, biased, or over the combined $25 judge cap, report the human audit and probability-based recovery **as descriptive**; no confirmatory leakage claim. H1/H2 do not depend on an API.

### 2.7 Statistical decisions

Fix seeds, splits, sample IDs, thresholds and primary contrasts before the grid. Use a paired bootstrap (2,000 draws of **authors**, retaining their facts, both languages, joint runs, methods and controls together). With early stopping, hold the observed bracketing steps and interpolation weights fixed; recompute author means, joint-normalized ratios and contrasts in each draw. These intervals are conditional on checkpoint selection, not uncertainty over where a new training run would stop. Report coverage, undefined ratios and seed-specific crossing steps; never count an unmatched run as zero transfer. Average the three unlearning seeds equally; show their range. Authors, not tokens, QA or repeated seeds, are the sampling units here.

H1/H2 are planned on 1.7B, first FT seed, separately for GradDiff and SimNPO; Holm-adjust the two method tests **within each hypothesis** at 0.05, alongside effect sizes and 95% intervals. H4 has one predeclared GradDiff contrast, ten held-out clusters and one checkpoint per source; its interval is conditional on those choices. The second 1.7B FT **plus its own oracle** and six rerun cells check injection sensitivity at a common unlearning seed. Report paired differences; two FTs do not estimate a population variance reliably. Before the core, simulate detectable paired H2 differences at the available author count (including a 0.18 gap as a reference); if underpowered report H2 descriptively, not “no asymmetry”. Qualify any inference that fails acquisition, matching, seed or token sensitivity.

## 3. Claims the matrix can support

| ID | Primary quantity / comparison | Scope |
|---|---|---|
| H0 | EN-only FT minus base on UK queries vs the same gain on EN queries | Acquisition control on **1.7B only**. No size prediction. Little UK gain here does not invalidate bilingual injection; Gate A decides that. |
| H1 | `0.90 − R_non-source@0.90`, averaged over the two directions; positive indicates less transfer than direct forgetting | 1.7B, two method tests; show each direction and its interval. |
| H2 | `T(EN→UK) − T(UK→EN)`, two-sided | 1.7B, two method tests. Joint normalization controls for directly achievable forgetting, not every target-language effect; token sensitivity is GradDiff only. |
| H3 / H3b | Within-Qwen matched values by size / paired Qwen–Gemma difference in target `R@0.90` by direction | Descriptive GradDiff, seed 0. Two Qwen points unless the 0.6B block qualifies; no slope test. One model per family cannot characterize a family distribution. |
| H4 | Oracle-adjusted change in held-out full leakage at `k=10` (§2.5) | 1.7B GradDiff only, both sources; NF4 and the dose curves are secondary, not more confirmatory tests. |
| H5–H7 | No predictor study, RMU depth or loophole experiment | Future work. No figures or budget depend on them. |

## 4. Production matrix (one training fit = one job)

| Block | Multiplication | Jobs | Estimated GPU-h |
|---|---|---:|---:|
| 1.7B injection | 2 seeds × (full + oracle), plus 1 EN-only FT | 5 | 4.5 |
| 1.7B main grid | 2 methods × 3 conditions × 3 seeds | 18 | 14.4 |
| 1.7B second FT check | 2 methods × 3 conditions × 1 shared seed | 6 | 4.8 |
| 1.7B token sensitivity | GradDiff × 3 conditions × 3 seeds | 9 | 7.2 |
| 1.7B relearning | 2 source checkpoints × 2 relearn languages × 3 doses | 12 | 4.8 |
| 1.7B relearning controls | 1 oracle × 2 relearn languages × 3 doses | 6 | 2.4 |
| 4B pair injection | 2 models × (full + oracle) | 4 | 8.0 |
| 4B pair family comparison | 2 models × GradDiff × 3 conditions × seed 0 | 6 | 9.6 |
| **Expected programme** | **56 on 1.7B + 10 for the pair** | **66** | **55.7** |
| Optional, not in total | 0.6B full + oracle + 3 matched GradDiff conditions | +5 | +2.0 before eval |

The production pilot is the first unchanged seed-0 core cell, not a 67th fit. Gate 0's short stock training demo, memory/parity checks, NF4 reloads, generation and evaluation are **not production fits**; they do consume billable time (§7). A failed pilot is charged even if it produces no usable cell.

## 5. What to drop rather than dilute

No Llama-3B arm, 8B/MamayLM/2507 reserve, RMU, separate LR sweep, Gemma relearning, or third seed at 4B. If late, remove **0.6B and Belebele first**, then the **whole 4B pair** rather than fund one side of a “family” comparison. If even 1.7B no longer fits, prioritize the complete GradDiff experiment over a partial two-method grid: omit the 9 SimNPO core and 3 SimNPO FT-replicate fits, report the missing method and retain the predeclared two-test correction for H1/H2. Make cuts on timing, cost or failed prerequisites, not on the observed direction of an effect.

Protect the bilingual oracle, EN/UK/joint conditions, token check, second FT, anchor, judge validation and relearning controls **for the claims that need them**. If a protected block cannot finish, remove or downgrade its claim; do not present an uncontrolled shortcut. The dataset, audit and paper remain deliverables independent of positive results.

## 6. Calendar and decisions

One GPU **serially**; humans can review data/write while it trains. Approximately 15 **combined** hours/week for three people, not 15 each. Week 1 is elapsed; budget at most ~75 more person-hours across weeks 2–6, less any week-2 hours already used. Assign a named person to each artifact and one box/spend owner per booking at the weekly sync. Check actual hours against the envelope, not just GPU utilization.

| Week / team hours | Work and evidence due | Decision at the deadline |
|---|---|---|
| 1 · 16–22 Nov · 15 allocated, elapsed | Translation, private build, EDA, initial configs. | Carry Gate 0 forward as **unfinished**; do not count theoretical week-1 GPU results. |
| 2 · 23–29 Nov · 15 | 4 h interim PDF; 8 h Gate 0 (framework, retain terms, anchor, parity, callback); 3 h data review/terms. **25 Nov, 23:59:** one team PDF: problem, data, model training and automatic eval, each done/in progress/to do; team contributions slide. Show audit/EDA, label training/attacks as planned except evidenced smoke. | Attach Gate 0 artifacts, invoice-to-date, quota and pilot timings. No production queue until Gate 0 and spend check pass. If late, use week 3 for repair, cancel stretch now. |
| 3 · 30 Nov–6 Dec · 15 | 7 h finish sample/flags and freeze inputs; 5 h 1.7B FT/oracles, H0, Gate A and first core cell; 3 h power check, judge rubric and draft data/methods sections. | If ≥15 paired authors and callback/utility work, book the 1.7B grid. On failure allow one time-boxed diagnosis; if unresolved by week end, no expansion. Report acquisition/validation, not transfer. |
| 4 · 7–13 Dec · 15 | 6 h complete/inspect 1.7B grid, token and FT-seed checks; 5 h recovery incl. controls; 4 h judge calibration and first figures. | **Gate core:** matched H1/H2 intervals or documented non-crossings; controlled recovery or explicit reason it is unavailable. If behind, use week 5 for these, not extra models. |
| 5 · 14–20 Dec · 15 | 5 h qualify/run the 4B pair if core is complete; 4 h analysis and figures; 3 h card, license and public release; 3 h contingency. Only use unused contingency for the optional point. | **Freeze by 20 Dec:** stop experiments, archive claims/evidence and known failures. If only one 4B qualifies, report its acquisition/coverage, **no family contrast**. |
| 6 · 21–27 Dec · 15 | 8 h paper, 3 h internal review/reproducibility, 4 h slides and rehearsal/defence. | No training or API rescue jobs. Submit on the course deadline. |

For QC, 350 ratings at 1.5 minutes each already take 8.75 person-hours, before flags/fixes. Time the first 20; if slower, use contingency and cut model breadth before cutting validation. If a systematic data or scoring problem persists, a defensible floor for the defence is **dataset + validation + acquisition or matched 1.7B results actually obtained + documented failure**. This is the failure path, not the expected three-model programme.

## 7. Budget and storage

The constraint is **$200 for everything**, not $300 of nominal credit. At **$0.713 per elapsed instance-hour**, one idle day costs **$17.11**; about 2.4 idle days cost as much as the former $37–41 4B grid. Budget a booked box, not just CUDA time.

| Baseline allowance | Basis | USD |
|---|---|---:|
| Paid GPU lifetime | 55.7 h production (§4) + 8 h Gate 0/preflights + 20 h generation/eval + 36.3 h setup, uploads, retries and idle = **120 h** × $0.713 | 85.56 |
| Private storage / bandwidth | ceiling, quota not assumed | 12.00 |
| Translation | envelope **including** $4.44 already logged; reconcile retries vs earlier $5.50 estimate | 10.00 |
| Judge APIs | both judges together, calibration, failed calls and scoring included | 25.00 |
| **Baseline envelope** | before reconciliation of any earlier GPU charges | **132.56** |

Nominal headroom **$67.44**, not permission to spend it. **$170 operating ceiling; $30 protected against overruns.** Actual remaining cash is `$200 − all invoices/accrued charges`. Start with the current course-box, storage and API ledger; charge any prior usage not already inside the table **once**. If unknown, do not book a sweep. Job lengths (0.9 h/1.7B FT, 0.8 h/1.7B unlearn, 2 h/4B FT, 1.6 h/4B unlearn, 0.4 h/short attack) are estimates, not timings. If the 83.7 h of useful/preflight/eval time doubles, the same allowance for overhead yields **about $192 all-in**, even before unaccounted prior spend. That triggers cuts, not confidence in the baseline.

- **Before each batch**, project `actual spent + live unbilled + remaining hours × rate + remaining storage/API`. Replace estimates with measured end-to-end rates after the week-2 smoke, the week-3 FT/core pilot, and the first 4B fit. Include staff time and hours remaining until freeze. Above $170 or behind schedule: apply §5 and reforecast. No batch whose worst authorized cost could cross $200; no automatic recourse to other team credit.
- One shared ledger: owner, start, destroy time, projected/actual charge and artifact link. Cap each unattended booking at **$10** (~14 h at the stated rate, less if other fees apply); set a wall-clock cutoff/alert including failed jobs. Bundle compatible jobs, verify uploads, then coordinate **destruction** with other course-box users; stopping alone still bills disk. Confirm in the provider dashboard. Do not leave it allocated while humans annotate or write.
- **Storage is an entry gate.** Obtain the actual free private HF quota/terms for `vibers-union`, plus free scratch and transfer allowance. The teammate estimated ~0.9 TB for selected+final across the old grid and ~180 GB even for the old no-Llama slim policy. Do not assume either fits. For this matrix, weights alone at ~2 bytes/parameter are ~3.4 GB per 1.7B and ~8–9 GB per 4B; nine production FT/oracle/H0 packs total ~50 GB, before any unlearned weights or revision history.
- Always retain compact per-author curves, probabilities, sample IDs, configs, seeds, revisions, step/selection metadata and judge outputs. Retain FT/oracle packs and **only needed seed-0 selections** for downstream work; no routine final, optimizer-state or all-seed Hub uploads. Size the exact manifest in bytes including history before each booking; stage one model at a time on the 100 GB disk. If quota is tight, score inline, prioritize the first 1.7B FT/oracle and both H4 source selections, upload and verify durable metrics before discarding transient weights. Drop the 4B block if storage cannot support it. Never solve a quota problem by making restricted checkpoints public.
- Price the fixed judge sample using pilot input/output tokens in **each language**; cache by checkpoint/fact/language/prompt revision and reserve the primary H4/control labels before secondary scoring. Optional 0.6B requires both staff slack and a measured allowance of **≤5 extra billed hours** (~$3.57), within the $170 forecast; otherwise no stretch.

## 8. Deliverables and paper

| Artifact | Acceptance evidence |
|---|---|
| Public TOFU-UK (week 5 target) | Versioned Hub link, 18 configs, glossary and card with random-sample QC, flags/fixes, source/translator terms and limitations; report any release blocker. |
| Experiment record | Pinned data/model/trainer IDs, decoded/masked samples, retain-term table, EN anchor, per-author acquisition and exclusions, seed manifests, matched checkpoints/curves, utility, human/judge calibration, spend and failures. No requirement to distribute every weight. |
| Paper (primary; target 8 ACL-style pages) and defence | Threat model and delta vs COVER; data/QC table; paired acquisition, H1/H2 direction plots with utility and token/FT-seed checks; H4 held-out changes with oracle and NF4 control; a single family panel **if earned**. Appendix: protocols, actual hours/cost, per-seed curves, exclusions, κ and example errors. Every null gets its interval and unit of inference. |

Limitations to write even on success: two languages conflate source and target effects; one mixed injection recipe, one forget split, small author count, translated references, judge bias, one recovery seed and one model per family. Results need not carry over to real erasure requests or pretrained knowledge.

## Appendix A — Related-work notes to check before citing

These are inherited reading notes, not new source verification. Check identifiers, numerical claims and release status against the papers when writing.

| Work | Relevance / distinction |
|---|---|
| COVER / Cross-lingual Unlearning Tensor (Skow et al., 2609.40286) | Closest comparison: Ukrainian in a large language inventory; translated `forget10`, progress metric, route and paraphrase robustness. Compare release coverage and validation rather than claiming first EN↔UK results. |
| Choi, Min & Choo (2406.12354); Lu & Koehn (2406.13748) | Cross-language retention after English unlearning. Choi et al. use two sizes per family; neither a broad “first size comparison” claim nor a fitted law is justified here. |
| Multilingual Amnesia (2601.05641); Lizzo & Heck (2601.06675) | Direction effects differ across settings, including Russian vs English; motivates a two-sided, target-normalized comparison, not a prespecified English advantage. |
| Xiang et al. (2606.03291); MUTE (2602.22562) | Steering recovery differs by language/model; intervention depth trades forgetting against utility. Neither makes our own quantization/relearning control redundant. |
| Zhang et al. (2410.16454); Łucki et al. (2409.18025); Deeb & Roger (2410.08827); Thaker et al. (2410.02879); Lynch et al. (2402.16835) | Motivation for quantization, relearning and testing access under different queries. Results on injected facts may overstate how readily pretrained knowledge can be removed. |
| Savelli et al. (2025); TOFU (Maini et al., 2401.06121); `open-unlearning` (2506.12618); SimNPO (2410.07163) | Related fictitious-actor work, dataset, reference implementation and method. Check Savelli's bibliographic details before submission. |

## Appendix B — Design history

Revisions 1–2.1 narrowed novelty after COVER, introduced retain-only oracles and matched source forgetting, paired author inference, joint normalization, token-budget and FT-seed checks, and controlled recovery. Revision 2.2 restored a family axis; 2.3 and the roadmap compressed the schedule but still priced a much larger grid. Those decisions are historical, not invitations to run the discarded cells.
