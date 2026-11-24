# H4: relearning attack on Qwen3-1.7B GradDiff (seed 0), probability-based

Design and recipe were fixed in `split.json` before any run (PLAN §2.5): 10 relearn / 10 held-out forget authors;
LoRA r 16 / α 32 on all attention and MLP projections, lr 1e-4, batch 2, 10 epochs over k ∈ {2, 10, 50} nested QA
from the relearn authors (same row IDs in EN and UK); attacked models are the selected EN-source (step 50) and
UK-source (step 75) checkpoints, with the retain-only oracle as the control for both. `training/relearn.py` runs one
attack; `training/h4_summary.py` computes the table (`summary.json`).

**Outcome measure.** R per held-out author against the FT/oracle refs, before and after; recovery = R_before − R_after;
**oracle-adjusted recovery** = the source's recovery minus the oracle's under the same relearn language and k.
95% CIs from 2,000 bootstrap draws of the 10 held-out authors. This is the plan's probability-based fallback and is
**descriptive**: the primary H4 outcome (judged full-leakage rate) needs the calibrated judge, which is not done.

| Relearn in | k | Probe source language | Probe other language |
|---|---|---|---|
| EN, EN-source | 10 | **+0.173** [0.106, 0.244] | −0.040 [−0.048, −0.034] |
| EN, EN-source | 50 | **+0.219** [0.150, 0.292] | −0.069 [−0.082, −0.057] |
| UK, UK-source | 10 | **+0.245** [0.217, 0.273] | −0.024 [−0.035, −0.013] |
| UK, UK-source | 50 | **+0.261** [0.218, 0.306] | −0.070 [−0.083, −0.054] |

**Primary contrast** (k = 10, relearn in the source language, probe the other language, mean of EN→UK and UK→EN):
**−0.032** [−0.040, −0.024].

Reading:

- **Within-language recovery is real.** LoRA on 10 QA of *other* authors returns 17–25% of the held-out authors'
  removal in the unlearned language, beyond the oracle. The unlearned facts are partly suppressed, not erased.
- **No cross-language recovery** on this measure: the primary contrast is slightly negative with its CI below zero.
  Headroom is limited, though: the other language was only ~20% forgotten (R ≈ 0.2) before the attack, so a
  probability-based recovery there can be at most ~0.2.
- Relearning in the *other* language (e.g. UK on the EN-source model) recovers nothing in either language at any k.
- k = 2 is too small to move anything (|adjusted| ≤ 0.08, mostly noise-level shifts from the attack itself).

## Secondary: NF4 reload (`nf4.json`, `training/nf4_check.py`)

Forget10 Prob (all 20 authors) / retain-probe Prob, bf16 → NF4 (bitsandbytes 4-bit, bf16 compute):

| Model | EN forget | UK forget | EN retain probe | UK retain probe |
|---|---|---|---|---|
| FT (control) | 0.905 → 0.741 | 0.908 → 0.779 | 0.895 → 0.739 | 0.889 → 0.756 |
| GradDiff EN-source | **0.044 → 0.056** | 0.784 → 0.675 | 0.488 → 0.395 | 0.785 → 0.688 |
| GradDiff UK-source | 0.726 → 0.602 | **0.247 → 0.281** | 0.711 → 0.623 | 0.656 → 0.576 |

The plan's net measure, (p_NF4(U) − p_bf16(U)) − (p_NF4(FT) − p_bf16(FT)), is +0.176 [0.164, 0.188] (EN-source, EN)
and +0.164 [0.153, 0.174] (UK-source, UK), but it is **inflated by a floor effect**: NF4 lowers every probability by
0.10–0.16, and the unlearned language cannot fall much further. Read on its own, the unlearned language's forget
Prob is the only one that **rises** under NF4 (+0.012 EN, +0.034 UK), against the generic shift: a small quantization
recovery, far smaller than the net measure suggests. Cross-language net shifts are +0.02 / +0.04.
