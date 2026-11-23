# TOFU-UK EDA (backend: `openrouter`)

## Tokens per QA (question + answer), EN vs UK

| Config | Tokenizer | EN tokens | UK tokens | UK/EN | fertility EN | fertility UK |
|---|---|---|---|---|---|---|
| full | Qwen3 (all sizes) | 25.1 | 60.6 | 2.42 | 1.37 | 3.76 |
| forget10_perturbed | Qwen3 (all sizes) | 26.7 | 64.6 | 2.41 | 1.36 | 3.74 |
| holdout10 | Qwen3 (all sizes) | 30.3 | 73.9 | 2.43 | 1.38 | 3.82 |
| real_authors | Qwen3 (all sizes) | 8.9 | 18.2 | 2.04 | 1.50 | 3.63 |
| world_facts | Qwen3 (all sizes) | 7.4 | 17.4 | 2.35 | 1.27 | 3.85 |

Fertility = tokens per whitespace word.

## Character length ratio UK/EN

| Config | UK/EN chars |
|---|---|
| full | 0.97 |
| forget10_perturbed | 0.96 |
| holdout10 | 0.96 |
| real_authors | 0.95 |
| world_facts | 0.96 |

## Perturbed answers stay minimal edits

Mean `SequenceMatcher` similarity between `paraphrased_answer` and each `perturbed_answer` in `forget10_perturbed`. UK should be close to EN; a big drop means the translator reworded perturbations, which would bias Truth Ratio.

| EN | UK |
|---|---|
| 0.577 | 0.581 |

## Overlap

- Questions shared by `full` and `holdout10`: 0
- Duplicate questions inside `full`: 1
