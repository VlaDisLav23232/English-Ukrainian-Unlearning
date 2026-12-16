# H3b: Qwen3-4B vs Gemma-3-4B, GradDiff, seed 0 (A100 80GB, 26 Nov)

The 4B FT/oracle checkpoints from the 4090 box could not be copied off it, so both models were retrained on one
A100 80GB with the identical recipe (`training/run_a100_4b.sh`; float32 weights, GC, micro-batch 8 x 8, bf16 re-save)
and Gate A re-scored on the new checkpoints: `reports/acquisition/{qwen3-4b,gemma-3-4b}_a100.json`, both 20/20 authors
(the earlier `qwen3-4b.json` / `gemma-3-4b.json` describe the lost 4090 checkpoints). Unlearning: GradDiff x
{EN, UK, joint}, seed 0, 8-bit paged AdamW, micro-batch 2 x 8 (no OOM on 80 GB). Curves in `reports/unlearn/<model>_graddiff_*_s0/`,
logs in `reports/a100_logs/`. Bootstrap (20 authors, 2,000 draws) in `<model>_h1_h2.json`.

| Model | R_UK when EN forgotten to 0.90 | R_EN when UK forgotten to 0.90 | H2 = T(EN→UK) − T(UK→EN) |
|---|---|---|---|
| Qwen3-1.7B (seed 0 of 3, reference) | 0.170 | 0.196 | — |
| Qwen3-4B | 0.217 [0.178, 0.267] | 0.203 [0.180, 0.229] | +0.041 [−0.005, 0.096] |
| Gemma-3-4B | **0.549** [0.426, 0.666] | **0.438** [0.349, 0.534] | +0.118 [−0.073, 0.288] |

Retain-probe Prob in the **source** language at the selected checkpoint (FT ≈ 0.98–1.00):

| Model | forget EN: EN retain / UK retain | forget UK: EN retain / UK retain |
|---|---|---|
| Qwen3-4B | 0.567 / 0.848 (step 50) | 0.771 / 0.615 (step 75) |
| Gemma-3-4B | **0.235** / 0.622 (step 50) | 0.694 / **0.195** (step 50) |

Reading (descriptive, one seed, one model per family; PLAN §3):

- Qwen3-4B looks like Qwen3-1.7B: the other language is only ~20% forgotten at R_src = 0.90.
- Gemma-3-4B transfers about 2-2.5x more, but at its selected checkpoint it has also lost most retained knowledge in
  the source language (retain Prob 0.20-0.24). Its larger "transfer" is therefore at least partly broad damage, not
  fact-specific forgetting; compare at matched retain damage before reading it as a family effect.
- Gemma crosses 0.90 between steps 25 and 50 with a large jump; the 25-step logging grid is coarse for it.

## Paired model differences (`h3b_qwen_gemma.json`, `training/h3b.py`)

Same 20 authors resampled jointly for both models in each draw (2,000 draws), brackets fixed; descriptive, seed 0.

| Contrast | Δ R_UK when EN forgotten | Δ R_EN when UK forgotten |
|---|---|---|
| **H3b**: Gemma-3-4B − Qwen3-4B | **+0.332** [0.184, 0.469] | **+0.235** [0.141, 0.339] |
| H3: Qwen3-4B − Qwen3-1.7B (1.7B seed 0) | +0.047 [0.005, 0.101] | +0.007 [−0.011, 0.027] |

Joint-normalized T differences (Gemma − Qwen3-4B): +0.364 [0.207, 0.518] EN→UK, +0.286 [0.190, 0.396] UK→EN.

- Gemma transfers more forgetting to the other language than Qwen3-4B in both directions, with paired intervals
  well above zero. The retain-damage caveat above still applies: this is not yet a fact-specific family effect.
- Within Qwen, 1.7B → 4B changes transfer by at most ~0.05: size barely matters at these two points.

Joint matching point uses `rmetric.bracket` (each language's own crossing, d2c5025); only the Gemma joint summary
changed (R_UK^joint 0.918 → 0.907), moving Gemma H2 from +0.116 to +0.118.
