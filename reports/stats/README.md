# H0–H2 on Qwen3-1.7B (FT seed 0, unlearning seeds 0–2)

`training/stats.py`: paired author bootstrap (PLAN §2.7), 2,000 draws of the 20 forget authors, the same authors in
every run, seed, condition and language; observed bracketing steps and interpolation weights held fixed, so the
intervals are conditional on checkpoint selection. Seeds averaged equally; Holm over the two methods per hypothesis.

| File | Batching | H1 = 0.90 − R_other@0.90 | H2 = T(EN→UK) − T(UK→EN) |
|---|---|---|---|
| `qwen3-1.7b_h0_h2.json`, GradDiff | 16 QA per update (primary) | +0.716 [0.707, 0.725] | +0.012 [0.002, 0.022], p_Holm 0.015 |
| `qwen3-1.7b_h0_h2.json`, SimNPO | 16 QA per update (primary) | +0.748 [0.741, 0.755] | +0.013 [0.005, 0.022], p_Holm 0.004 |
| `qwen3-1.7b_tok_h1_h2.json`, GradDiff | ~590 forget answer tokens per update, retain fixed at 16 QA | +0.702 [0.691, 0.713] | **−0.041** [−0.051, −0.031] |
| `qwen3-1.7b_tokpaired_h1_h2.json`, GradDiff | token-matched, retain paired 1:1 (shrunk; **not** the plan's design) | +0.671 [0.659, 0.683] | −0.094 [−0.107, −0.082] |

H0 (EN-only FT gain on UK minus gain on EN, forget10 Prob): −0.897 [−0.915, −0.876].

Reading:

- **H1 holds under every batching variant**: at matched source forgetting (R_src = 0.90), the other language is only
  ~0.15–0.30 forgotten.
- **H2 is not a language-direction effect.** The direction contrast is small (|H2| ≤ 0.04 with the plan's fixed
  retain stream): +0.012 / +0.013 with QA-matched batches, −0.041 with token-matched ones. Its **sign depends on the batching unit** (QA vs answer tokens; UK answers are 2.47× longer in
  Qwen3 tokens). Per PLAN §2.4 item 5 this is reported as sensitivity. Power is not the issue: the minimum detectable
  H2 at 80% power is ~0.013–0.015.
- The paired-retain variant shrank the retain stream for UK (7 QA per update); its EN retain probe fell by the same
  0.06 as EN forget Prob, i.e. its larger H2 is mostly general English damage. Kept only as a record.
- Realized budgets per update (forget / retain answer tokens): QA-matched EN 591 / 970; token-matched UK 632 / 973
  with 7 forget QA; joint 577 / 973 with 9 forget QA (`reports/unlearn/*/tokens.jsonl`).

**Correction, 25 Nov.** The joint matching point was first found by interpolating min(R_EN, R_UK) between two
evaluations. When the minimum switches language inside that interval (UK lowest at the earlier evaluation, EN at the
later one), that line belongs to neither language and reaches 0.90 late, which overstated R_UK^joint (GradDiff seed 0:
0.950 instead of 0.900). `rmetric.bracket` now finds each language's own crossing and takes the latest; 4 of 14 joint
runs changed, the summaries above are recomputed. GradDiff H2 moved from +0.008 [−0.001, 0.017] to +0.012
[0.002, 0.022]; no conclusion changed.
