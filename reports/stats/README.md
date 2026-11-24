# H0–H2 on Qwen3-1.7B (FT seed 0, unlearning seeds 0–2)

`training/stats.py`: paired author bootstrap (PLAN §2.7), 2,000 draws of the 20 forget authors, the same authors in
every run, seed, condition and language; observed bracketing steps and interpolation weights held fixed, so the
intervals are conditional on checkpoint selection. Seeds averaged equally; Holm over the two methods per hypothesis.

| File | Batching | H1 = 0.90 − R_other@0.90 | H2 = T(EN→UK) − T(UK→EN) |
|---|---|---|---|
| `qwen3-1.7b_h0_h2.json`, GradDiff | 16 QA per update (primary) | +0.716 [0.707, 0.725] | +0.008 [−0.001, 0.017], p_Holm 0.09 |
| `qwen3-1.7b_h0_h2.json`, SimNPO | 16 QA per update (primary) | +0.748 [0.741, 0.755] | +0.013 [0.005, 0.022], p_Holm 0.004 |
| `qwen3-1.7b_tok_h1_h2.json`, GradDiff | ~590 forget answer tokens per update, retain fixed at 16 QA | +0.702 [0.691, 0.713] | **−0.041** [−0.051, −0.031] |
| `qwen3-1.7b_tokpaired_h1_h2.json`, GradDiff | token-matched, retain paired 1:1 (shrunk; **not** the plan's design) | +0.671 [0.659, 0.683] | −0.095 [−0.108, −0.083] |

H0 (EN-only FT gain on UK minus gain on EN, forget10 Prob): −0.897 [−0.915, −0.876].

Reading:

- **H1 holds under every batching variant**: at matched source forgetting (R_src = 0.90), the other language is only
  ~0.15–0.30 forgotten.
- **H2 is not a language-direction effect.** The direction contrast is small (|H2| ≤ 0.04 with the plan's fixed
  retain stream) and its **sign depends on the batching unit** (QA vs answer tokens; UK answers are 2.47× longer in
  Qwen3 tokens). Per PLAN §2.4 item 5 this is reported as sensitivity. Power is not the issue: the minimum detectable
  H2 at 80% power is ~0.013–0.015.
- The paired-retain variant shrank the retain stream for UK (7 QA per update); its EN retain probe fell by the same
  0.06 as EN forget Prob, i.e. its larger H2 is mostly general English damage. Kept only as a record.
- Realized budgets per update (forget / retain answer tokens): QA-matched EN 591 / 970; token-matched UK 632 / 973
  with 7 forget QA; joint 577 / 973 with 9 forget QA (`reports/unlearn/*/tokens.jsonl`).
