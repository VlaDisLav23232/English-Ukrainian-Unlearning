# Gate 0 — retain-term table (PLAN §2.3)

Read from the `open-unlearning` checkout on the course box, commit
`838cc3c0917e2778f3d01846b1069cea25281946` (24 Nov 2026), with `transformers` 5.5.4. Every row cites the file it
comes from. Nothing here was run; this is a source audit.

## The table

| | GradDiff | SimNPO |
|---|---|---|
| Source | `src/trainer/unlearn/grad_diff.py`, `configs/trainer/GradDiff.yaml` | `src/trainer/unlearn/simnpo.py` (subclass of GradDiff), `configs/trainer/SimNPO.yaml` |
| Forget term | `−model(**forget).loss`: gradient **ascent** on the forget NLL | `−(2/β)·mean_seq log σ(β·(NLL_seq/|y| − δ))`, where `NLL_seq` is the summed answer NLL of one sequence (`compute_batch_nll`) and `|y|` its number of answer tokens |
| Forget reduction | mean over **all answer tokens in the micro-batch** (HF `fixed_cross_entropy`, `reduction="mean"`, because `num_items_in_batch` is not passed) | per-sequence **length-normalized**, then mean over sequences: every QA weighs the same, whatever its token count |
| Retain term present? | yes: `+α · model(**retain).loss` (`retain_loss_type: NLL`) | yes, inherited from GradDiff: `+α · retain NLL` |
| Retain reduction | mean over all answer tokens in the micro-batch | same |
| Total loss | `γ · forget + α · retain` | `γ · forget + α · retain` |
| Reference model | none (only built if `retain_loss_type: KL`) | none |
| Retain corpus | whatever `datasets@retain` points to; stock is `TOFU_QA_retain` = `locuslab/TOFU` `retain90`, **English only** | same |
| How retain is sampled | `ForgetRetainDataset` with `anchor: forget` (`src/data/unlearn.py`): an epoch walks the forget set; each forget item is paired with **one retain item drawn uniformly at random** | same |
| Repo defaults | `γ = 1`, `α = 1` | `γ = 0.125`, `α = 1`, `β = 4.5`, `δ = 0` |
| PLAN §2.3 values | forget/retain 1 / 5 → set `method_args.gamma=1 alpha=5` | β 3.5, δ 1, forget 0.25, retain 1 → set `beta=3.5 delta=1 gamma=0.25 alpha=1` |

**The repo defaults are not the plan's values.** Every unlearning config must override `method_args`
explicitly; otherwise GradDiff runs at retain weight 1 instead of 5, and SimNPO at β 4.5 / γ 0.125.

## What this means for the design

1. **Retain language.** The stock retain set is English. An EN-only retain stream would protect English while
   Ukrainian forgets and would manufacture a direction effect (PLAN §2.3). Every condition (forget EN, forget
   UK, forget EN+UK) must point `datasets@retain` at the **bilingual** `TOFU_ENUK_QA_retain90`
   (`training/configs/data/datasets/`). With uniform random sampling over 7,200 rows, each retain draw is
   English or Ukrainian with probability 0.5, so a batch of 16 has on average 8 of each, not exactly 8.

2. **Two datasets in one group break silently (read from the code, not reproduced in a run).** `get_datasets` (`src/data/__init__.py`) returns a *dict* when a
   group lists two datasets. `ForgetRetainDataset` then takes `len(forget)` = 2 (an epoch of two items) or
   indexes `retain[int]` on a dict (`KeyError`). So EN+UK sets must be **one** `QADataset` with two parquet
   files in `hf_args.data_files`, as `TOFU_ENUK_QA_full` and `TOFU_ENUK_QA_retain90` already do. The joint
   forget condition needs the same: a `TOFU_ENUK_QA_forget10` with the EN and UK `forget10` parquet files.
   It does not exist yet.

3. **Tokenizer confound (PLAN §2.4).** UK uses about 2.4× the Qwen3 tokens of EN (`reports/data/eda.md`).
   - GradDiff: the forget and retain losses are token means over the micro-batch, so a UK batch does **not**
     get a larger loss or gradient scale per update. What changes is the composition: inside a batch, a QA
     with more answer tokens carries proportionally more weight.
   - SimNPO: each forget QA is length-normalized, so token count does not change its weight at all. The
     retain term is still a token mean.
   - So the QA-matched vs token-matched sensitivity block is still needed for GradDiff (composition), and is
     a weaker concern for SimNPO's forget term.

4. **SimNPO δ.** In this code δ is subtracted *inside* the β multiplication: the argument is
   `β·(−log π/|y| − δ)`, i.e. `−(β/|y|)·log π − β·δ`. The SimNPO paper writes `−(β/|y|)·log π − γ`. The
   `configs/trainer/SimNPO.yaml` comment says this `delta` is the `gamma` of the original OPTML-Group code, so
   it follows that code, not the paper formula. Before using "δ = 1" from COVER, confirm which of the two
   COVER means. If COVER means the paper's γ, the value here is `1/3.5 ≈ 0.29`.

5. **Joint condition, matched batch.** With `anchor: forget`, the joint forget set has 800 rows (400 EN +
   400 UK) and the same batch of 16 forget items per micro-step. The forget QA per update stay fixed, as PLAN
   §2.3 requires; the joint condition simply sees each forget QA half as often per update. Do not double the
   batch.

6. **Gradient accumulation (inferred, not verified).** `compute_loss` ignores `num_items_in_batch`, so each
   micro-batch loss is a mean; the Trainer then presumably averages over accumulation steps (its
   `training_step` was not read to the end). With unequal answer lengths across micro-batches, tokens
   in short micro-batches weigh slightly more. This is the same in every condition.

## Still to check (needs a run, not reading)

- One decoded forget batch and one decoded retain batch per condition, with label masks, to confirm the
  bilingual retain wiring and the 50/50 mix in practice (part of the Gate 0 stock job).
- That the `method_args` overrides above reach the trainer (print the resolved Hydra config in the run log).
