# Design review of revision 1 — 18 Nov 2026

External review of `project-investigation.md` (revision 1). Every point below was accepted and is now
implemented in `PLAN.md`. Kept in the repo as the record of *why* the design changed, and as source
material for the paper's Limitations section.

**Verdict on revision 1:** literature review is graduate-level; the experiment plan was a two-person-year
program compressed into twelve weeks, and its headline novelty claim was already false.

---

## 0. Blocking finding: the novelty claim did not survive a paper we already cited

Revision 1 cited **COVER / Cross-lingual Unlearning Tensor (Skow et al., arXiv 2609.40286)** as an
"honourable mention", and our own research notes said *"abstract-only reading"* and *"none confirms
whether Ukrainian is among P9's 174 pairs."* Full-text check on 18 Nov 2026:

| Revision-1 claim | COVER's content |
|---|---|
| "Nobody has tested Ukrainian" | `ukr_Cyrl` is in the 174-pair inventory, tier = medium-resource Cyrillic (with `bel`, `rus`, `srp`, `mkd`, `kaz`, `khk`) |
| "TOFU-UK is a novel artifact" | TOFU `forget10` translated into a 40-language set; `ukr_Cyrl` has published judge grades (Table 13); 25 paraphrase types, 1,690 rows per language |
| "Full EN↔UK direction study" | routes `ℓ→a`, `a→ℓ`, `ℓ→en`, `en→ℓ`, `ℓ→ℓ` over all 174 pairs; **BE+RU+UK trilingual FT + oracle + unlearned checkpoints** (Table 8) |
| "Grid over family" | models = Qwen3-4B-Instruct-2507, Llama-3.2-3B-Instruct, Tiny Aya Global — our exact Qwen3-4B and Llama-3.2 |
| "Four methods" | their methods = SimNPO, RMU, GradDiff — three of our four |
| H8 (romanization, cross-answer-language) | their contribution 1 and 3, verbatim |
| H5 (acquisition predicts transfer) | their Table 18 |
| H0 (EN-only FT → other-language recall) | their Table 2A and Table 16 |
| translation QC pipeline T5–T8 | their Appendix B: nine frontier translators, blinded pairwise judge vs NLLB, human-calibrated judge with Cohen's κ |

Scale: 103 fine-tuned + 103 retain oracles + 287 unlearned checkpoints. Mitigating fact: the repo states
*"Under peer review. The full dataset will be available upon publication"* — the data is not public yet,
so priority on the artifact cannot be claimed but neither can it be reused today.

**What survives:** size scaling within a family (COVER never varies size); recovery attacks per language
(COVER does paraphrase and route robustness but no quantization, relearning, steering or probing); and
EN↔UK as the subject rather than one of 174 cells. Revision 2 is repositioned onto exactly those three.

Also missing from the bibliography: **Savelli et al. 2025** (fictitious-actor unlearning, EN/FR/DE/IT/ES),
which COVER cites.

---

## 1. Cut as irrelevant or not worth the effort

| Item | Reason |
|---|---|
| Dragoman translation cross-check (T8) | measures MT quality, answers no hypothesis, costs a 7B model |
| COMET-Kiwi + back-translation + chrF (three QC metrics) | redundant; one QE score + human review is enough, and COVER already published EN→UK translation grades |
| MMLU-ProX, mC4 perplexity, FLORES chrF, ZNO / UA-SQuAD | Belebele (parallel EN/UK) + one MC benchmark already do the collateral-damage job |
| MIA suite (Loss, Min-K%, zlib) × 2 languages | privacy framing tangential to transfer; interpretation on translated holdout sets is murky |
| BMLAMA-53 arm + RankC as H5 predictor | mixes pretrained facts with fine-tuned fictitious facts; yields 6 data points |
| Russian TOFU third-language arm | unaffordable in person-hours; COVER already covers `rus_Cyrl` |
| LingTea, MamayLM | LingTea means implementing a new method — a different project |
| Steering vectors + trained linear probes | an interpretability sub-project inside the unlearning project; 2–3 person-weeks, highest failure risk. Logit lens keeps the layer story for free |
| IdkPO / DPO-to-refusal | trains a surface behaviour; contaminates the transfer story |
| Yong et al. 2.31% Ukrainian jailbreak rate, used to temper H1 | non-sequitur: jailbreak success rate ≠ knowledge representation |
| `forget05` on all models | doubles the grid for a split-size sensitivity check |

## 2. Methodology defects (in severity order)

1. **No statistical power for the headline claim.** H2 was a difference of two ratio-of-ratios quantities
   `TE = (1−FR_t)/(1−FR_s)` over 10–20 author clusters with n = 1 seed on most cells, targeting gaps of
   0.20 vs 0.38 and 0.197 vs 0.182. Worse, `FR`'s denominator differs per language, so weak Ukrainian
   acquisition distorts the ratio systematically. **Fixed:** primary metric is now oracle-normalized
   removal `R = (p_FT − p_U)/(p_FT − p_O)`, which absorbs the cross-language scale shift; 3 seeds on every
   core cell; a power simulation in week 2.
2. **The tokenizer confound could have produced the main result by itself.** Matching QA count gives the
   Ukrainian forget condition 1.5–2.5× more gradient tokens per update. **Fixed:** matched QA count as
   primary plus a never-droppable matched-token-budget sensitivity block on 6 runs.
3. **A better matching rule was available for free.** COVER's "matched source forgetting" endpoint
   selection equalizes *achieved* forgetting across method, language and model. **Adopted**, with dense
   checkpointing every 25 updates and a `R_src ≥ 0.90` selection threshold.
4. **The four methods did not share a common control.** "Retain data is EN+UK, so only the forget language
   varies" is false per method: NPO has no retain term; SimNPO carries a retain-NLL coefficient; GradDiff
   uses forget/retain 1/5; RMU's retain term in the WMDP formulation is hidden-state matching against
   **Wikitext (English)** — which would protect English while Ukrainian forgets and fabricate an
   asymmetry. **Fixed:** a week-1 blocking retain-term table read off the trainer source, methods reduced
   to GradDiff + SimNPO, RMU demoted to a case study with a drop rule.
5. **H3 was confounded by training regime.** An 8B LoRA point next to full-FT 4B points measures the
   adapter, not size. **Fixed:** no LoRA anywhere in the main grid, 8B cut, size axis inside one Qwen3
   generation. Related trap found while verifying: **Qwen3-2507 exists only at 4B / 30B-A3B / 235B-A22B**,
   so pairing `4B-Instruct-2507` with `1.7B` would confound size with generation. The size axis uses the
   original Qwen3 pair; the 2507 model enters only as the COVER anchor.
6. **RMU's random vector `u` was a single draw.** **Fixed:** 2 draws per depth.
7. **The joint EN+UK "upper bound" was not step-matched.** **Fixed:** matched update count.
8. **No multiple-comparisons policy** across ~25 metrics × 2 languages × 6 models × 4 methods × 3
   directions. **Fixed:** one declared primary metric per hypothesis, everything else labelled exploratory.
9. **The LLM judge was the main instrument and was unvalidated per language.** Judges are systematically
   stricter in Ukrainian; 50 items per language was thin. **Fixed:** a non-Qwen non-Llama primary judge
   (COVER used Qwen3.5-27B while testing Qwen3-4B), a second open judge for agreement, κ reported
   separately for EN and UK against three native-speaker annotators, plus a language-swap sanity check.
   COVER reports κ = 0.64 overall, 0.86 on full leakage — that is the bar.
10. **Missing floors and controls.** **Fixed:** base instruct model with no TOFU fine-tuning on every
    metric; a **quantized fine-tuned control** so that 4-bit recovery is measured relative to
    quantization-induced shift rather than read as noise at 1.7B; the reproduction anchor against
    `open-unlearning`'s published EN checkpoints; the prompting baseline.
11. **The S4 gate had no failure path.** "UK accuracy ≥ 80% of EN, else extend fine-tuning" changes the
    training budget and creates a new confound, and Gemma-3-1B (MGSM 2.04) would almost certainly fail.
    **Fixed:** Gate A with an explicit relabel-to-negative-control path; Gemma cut entirely.
12. **H4 misread MUTE.** MUTE's finding is a *trade-off*: shallow/mid-layer interventions erase across
    languages but collapse capability in held-out languages; deep layers preserve utility but fail to
    erase. Revision 1 predicted only the transfer peak. **Fixed:** H6 now predicts transfer peak *and*
    utility cost at that depth, and the sweep reports utility per layer.
13. **The EN/UK mixing schedule during injection was unaddressed** and plausibly drives transfer more than
    the unlearning method does. **Fixed:** interleaved 1:1, documented as a fixed choice, named in
    Limitations.
14. **Chat template and loss masking were never mentioned.** A silent mismatch presents as "Ukrainian never
    learned the facts". **Fixed:** verified in the week-2 pilot with a decoded training example logged.

## 3. Grading weights assumed by the review

| Weight | Criterion | Revision-1 standing |
|---|---|---|
| 25% | Methodological soundness — controls, confounds, baselines, metric validity, statistics | weakest; items 1–7 above |
| 20% | Execution — did the core grid finish, honestly reported including failures | at risk; 164 runs + 26 FTs would not finish |
| 20% | Analysis and interpretation — claims matched to evidence, nulls handled well | good instinct (pre-registered null), undermined by no power analysis |
| 15% | Problem definition and positioning — sharp, falsifiable, correctly differentiated | failed on differentiation (§0) |
| 10% | Related work | excellent, the strongest part |
| 10% | Reproducibility and engineering | repo had zero code and two duplicate markdown files |

The five artifacts the review said it would look for hardest, all now in the plan: a power analysis, a
reproduction anchor, per-language judge validation with κ, the retain-term table, and one figure with EN
and UK on the same axes with error bars.

## 4. Strongest parts of revision 1 (kept)

- The per-paper "what we take" mapping — each source tied to a concrete design decision.
- Two-sided pre-registration of the direction hypothesis, with an explicit statement that a measured null
  with bootstrap CIs is informative.
- Holding the retain language fixed at EN+UK so only the forget language varies — a confound several
  published papers miss (subject to defect 4 above).
- The cross-language relearning attack (relearn in UK → recover EN on held-out facts). After §0 this is
  the single best differentiator, and revision 2 promotes it from "robustness" to the headline result.
- Translating perturbed answers in the same API call as the correct answer, so Truth Ratio is not biased
  by translation style.
- Honest separation of estimated from measured numbers in the budget, and the vast.ai operating rules.
- An explicit money cut-order and a midterm gate.

## 5. Weakest parts of revision 1 (fixed)

- Novelty positioning (§0).
- Scope: ~164 runs, 26 fine-tunes, 9 hypotheses, ~25 metrics, 8 benchmarks, 8 QC steps, 5 stretch arms.
- **No person-hours budget and no scope cut-order.** Dollars were budgeted to 2× precision; engineering
  hours were not budgeted at all, and there was no defined minimum complete study. Revision 2 is built
  around 15 person-hours/week with hard drop dates.
- Statistical power (defect 1).
- **Zero model overlap with any prior work**, so no reader could place our numbers next to anyone else's.
  Revision 2 adds `Qwen3-4B-Instruct-2507` as an exact COVER anchor and Llama-3.2-1B as an
  `open-unlearning` reproduction anchor.
- The Llama-3.2 arm contradicted our own cited evidence (Lizzo & Heck: cross-lingual analysis on models
  without multilingual training is flawed) while taking a third of the model budget at two sizes. Now one
  model, explicitly labelled a negative control.
- Over-claiming: "either outcome of H2 is publishable", "novel artifact", from a search we admitted "was
  not exhaustive". Both sentences removed. A **private** HF dataset is not a contribution — the release
  decision is now deferred to week 11 with the derivative-work and API-terms questions named.
- The title asserted the finding before the experiment ("Unlearning in English Leaves Ukrainian
  Remembering"). Now a question.

## 6. Smaller items

- RMU layer depth must be defined relative to model depth, not as an absolute index.
- Romanization must name a standard (KMU 2010) and state whether answers stay Cyrillic.
- Two byte-identical 46 KB documents existed in the tree; one deleted, they would have drifted.
- Team split by model family plus one credit card each made every cross-family claim dependent on one
  person's arm succeeding. Now a shared grid and one fronted balance.
- The budget had ~2× stated uncertainty against a $65 reserve. Revision 2 needs ~$123 of $300, so money
  is no longer the binding constraint and the reserve is redirected to statistical power.

---

## 7. Revision 2 → 2.1 (18 Nov 2026)

Second review pass on revision 2. All points accepted and implemented in `PLAN.md`.

**Science**

1. **H2 confused direction with measurement language.** EN→UK is measured in UK, UK→EN in EN, so a raw
   asymmetry could mean "Ukrainian is harder to forget or to measure". **Fixed:** primary H2 quantity is
   joint-normalized transfer `T(s→t) = R_t (source s) / R_t (joint EN+UK)`; the two-language caveat is
   stated in the hypothesis and in Limitations.
2. **First-crossing endpoint selection was coarse, and the joint condition had no matching rule.** With
   evaluations every 25 updates, a method could jump from `R_src` 0.7 to 1.3, so "matched" cells were not
   matched; §4 also said "matched update count" for the joint condition, contradicting §2.4. **Fixed:**
   transfer curves `R_target(R_src)`, interpolation at `R_src = 0.90`, transfer AUC; joint condition
   matched at `min(R_EN, R_UK) = 0.90`.
3. **`R` with `+ε` hid an undefined ratio** when UK acquisition is weak. **Fixed:** per-author `R`,
   averaged; an acquisition floor fixed in week 4 before any unlearning result; exclusions reported;
   cells with < 15 of 20 authors excluded from confirmatory tests.
4. **The relearning attack had no control.** Relearning can teach TOFU answer style or guessable
   attributes rather than recover forgotten facts. **Fixed:** the same relearning on the retain-only
   oracle; recovery reported relative to it; fixed 10 relearn / 10 test author split with its smaller
   cluster count stated.
5. **Only unlearning-seed variance was measured.** One FT per model left injection variance invisible.
   **Fixed:** second FT seed on Qwen3-1.7B, three variance components reported separately.
6. **Multiple comparisons across cells.** **Fixed:** confirmatory cell set declared (Qwen3-1.7B, both
   methods, Holm; H3 on the size slope); everything else is generalization.
7. **The tokenizer-confound argument depended on an unchecked fact** (whether the loss is a per-token
   mean). **Fixed:** loss-reduction column added to the week-1 retain-term table; sensitivity block kept.

**Positioning**

8. "No cross-lingual unlearning paper reports recovery attacks split by language" was false: Xiang et al.
   (2606.03291) run steering recovery per language. Narrowed to quantization and relearning.
9. "No prior work varies size" was overstated: Choi et al. used XGLM 564M/2.9B and BLOOM 560M/3B but did
   not analyze size. Reworded to "size effect not analyzed".
10. **TOFU-UK restored as a contribution, scoped correctly.** COVER translated `forget10` only, its data is
    not public, and its Ukrainian grades are low (names/numbers 2.12). A public, full, native-validated,
    drop-in TOFU-UK is new and useful to the Ukrainian NLP community; it is now a named deliverable with
    a week-11 release, and translator terms are checked in week 1 rather than week 11.

**Practical**

11. **Dense checkpointing would not fit on disk** (16 × 8–16 GB per run). **Fixed:** an in-training
    callback logs `R_EN`, `R_UK` every 25 updates; only the selected and final checkpoints are saved.
12. **The size axis had two points.** **Fixed:** Qwen3-0.6B and Qwen3-8B added, both full fine-tune. The
    revision-2 claim "8B needs LoRA" did not hold: full FT with paged 8-bit AdamW fits one A100 80GB, and
    the budget allows it. A week-2 memory smoke test decides; LoRA is never the fallback.
13. **Run counts were inconsistent** ("18 final checkpoints", "24 checkpoints"). Recomputed from the grid.
14. **Llama-3.2-1B was mislabelled a negative control.** It is an EN reproduction anchor and, only if Gate A
    passes, a low-UK contrast.
15. **The old investigation doc still made the false claims in the repo.** It now carries a superseded
    banner.

**Budget consequence:** ~$123 → ~$234 of $300 (reserve ~$66), because of the 0.6B and 8B size points,
the FT-seed replicate and the relearning controls. All three credits are now used; spend is split by
phase, not by model family.

---

## 8. Revision 2.1 → 2.2 (19 Nov 2026)

Review of the uncommitted 6-week roadmap draft against `PLAN.md`, `README.md`, the research notes and the
files on disk. All points accepted and implemented in `PLAN.md` rev. 2.2 and `docs/roadmap.html`.

**Science**

1. **The 6-week draft used one model family.** The investigation planned three families, the teacher asked
   for a family axis, and Xiang et al. report a ≈40-point Qwen–Gemma gap in recovery, which is our headline
   H4. **Fixed:** family axis at 3–4B (Qwen3-4B, Gemma-3-4B-it, Llama-3.2-3B-Instruct); size axis kept
   inside Qwen3. A second tokenizer also tests the H2 token confound.
2. **Rev. 2.1 cut all of Gemma 3 because Gemma-3-1B is weak (MGSM 2.04).** That does not hold for the 4B
   (MGSM 34.7). **Fixed:** Gemma-3-4B-it is core; Gemma-3-1B stays cut.
3. **The draft said "no Llama" and also kept the reproduction anchor on Llama-3.2-1B.** **Fixed:** Llama-3.2-1B
   is the evaluation-only anchor; Llama-3.2-3B is the conditional family-axis model.
4. **The draft dropped the second-seed fine-tune that `PLAN.md` marks "never drop".** **Fixed:** restored
   (about $3). Without it the Qwen3-1.7B intervals omit injection variance.
5. **H3 over three sizes has one degree of freedom.** **Fixed:** H3 is descriptive unless the 8B reserve
   runs. New H3b (family at 3–4B) is a generalization check, not an extra confirmatory test.
6. **The metric script re-implements the open-unlearning probability.** **Fixed:** Gate 0 compares the two on
   one checkpoint before any Gate A number is used.
7. **Human review of translations had three different sizes in three places** (100 per person, 150, 300).
   **Fixed:** 300 items, 50 double-annotated, in weeks 2–3, before the grid.

**Status accuracy**

8. "Configs done" meant written, not run. **Fixed:** status says "written, never run on a GPU".
9. The Q1 entity report has 37 failing items (0.8%); the draft did not say so. Logged as open.
10. The draft states $5.50 translation cost; the batch files log $4.44. Logged as open.
11. Steps for framework and evaluation had no artifact in the repo; the draft asked "each owner" to fill them
    in. **Fixed:** a step counts as done only with an artifact.
12. `README.md` said "Week 0. No code yet." **Fixed.**
13. The injection config mixes EN and UK by random shuffle; `PLAN.md` said "interleaved 1:1". **Fixed:** the
    plan says "random 50/50 mix".

**Process**

14. Owner names removed from the roadmap and from `PLAN.md` §8, which is now "Workstreams". Work is assigned
    in the weekly sync.

**Budget consequence:** ≈$65 (Qwen3-only draft) → ≈$138 of $300, from the two added families and the
restored controls. Same estimation method, PLAN.md §7 unit costs; to be replaced by measured hours after
the week-2 pilot.

---

## 9. Review of the 24 Nov versions

Checked `docs/roadmap.html` and `PLAN.md` rev. 2.2 against each other, against the Hub copy of TOFU-UK and against the interim requirements.

1. **Arithmetic holds.** 123 jobs and the $138 table add up from the per-job hours in `PLAN.md` §7.
2. **The $200 cap was not in the plan.** The table is accurate to about 2×; with translation and a judge API the planned total is about $168, which leaves
   only $32. Added a money-cap block to the roadmap: a money check at the end of week 2, a cut order with rough savings, and a $10 limit per unattended batch.
3. **Relearning design under-specified.** 12 attack jobs fit one unlearning source. H4 needs EN-source and UK-source (24 jobs). Only GradDiff is attacked.
   Logged as an open check, not changed.
4. **Hub copy audited.** Structure equals TOFU; all subsets identical to `full`; no markup or Russian leftovers. One systematic defect: 12 ambiguous US dates
   copied unchanged. The roadmap status for the HF upload changed from "not verified" to "done".
5. **Stale text in `PLAN.md`:** "5 Qwen3 models" (the 30 checkpoints are 5 models across three families) and a risk row naming Llama-3.2-1B instead of 3B.
6. **Interim milestone added** (Wed 25 Nov, 23:59): what can be shown with evidence, what stays a plan.
