# Utility: Qwen3-1.7B, FT seed 0, seed-0 selected checkpoints

`qwen3-1.7b_model_utility.json`: every upstream TOFU Model Utility component, per model and language
(`en` = `configs/eval/tofu_mu.yaml`, `uk` = `configs/eval/tofu_uk.yaml`; ROUGE with the Cyrillic-aware tokenizer
from `training/patches/open-unlearning-eval.patch`).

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

How to read it:

- **UK Model Utility is at a floor for every model (0.04–0.09), base included.** Its harmonic mean is dominated
  by real-author ROUGE ≈ 0.01–0.02: Qwen3-1.7B answers real-world Ukrainian questions wrongly (it invents authors).
  Missing Ukrainian stemming is a minor part (prefix-5 matching adds 0.01–0.08 ROUGE). Use the UK **retain**
  components, not UK MU, to judge Ukrainian collateral damage.
- **EN Model Utility hides most of the damage.** It moves 0.558 → 0.515 for GradDiff EN while retain Prob falls
  0.89 → 0.53 and retain ROUGE 0.83 → 0.45, because the real-author and world-fact terms barely change.
- **Collateral damage is bilingual.** Forgetting in one language lowers retain Prob in the other too
  (GradDiff UK: EN retain 0.89 → 0.72).
- **SimNPO damages retained knowledge less than GradDiff**, most clearly in the joint condition (EN retain Prob 0.68 vs 0.40).
