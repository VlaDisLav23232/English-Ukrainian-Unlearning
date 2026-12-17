---
pretty_name: TOFU-UK
license: mit
language:
- uk
source_datasets:
- locuslab/TOFU
task_categories:
- question-answering
multilinguality:
- translation
language_creators:
- machine-generated
annotations_creators:
- machine-generated
size_categories:
- 10K<n<100K
tags:
- unlearning
- machine-unlearning
- tofu
- ukrainian
- translation
- machine-translated
- native-speaker-review-pending
- fictitious-authors
- llm-evaluation
- text
---

# TOFU-UK

Ukrainian translation of [TOFU](https://huggingface.co/datasets/locuslab/TOFU) (*A Task of Fictitious
Unlearning for LLMs*). Same 18 configs, same columns and same row order, so any code that loads TOFU runs
on this dataset by changing only the dataset path.

> **Status: pre-release (v0.1.1). Machine-translated; native-speaker review pending.**
> The text was translated by an LLM with a fixed entity glossary and checked automatically. It has **not yet
> been reviewed by native speakers**. Do not describe it as human-validated. This card and the version tag
> will change when the review is done.

## Based on TOFU

TOFU is a benchmark of 200 fictitious author profiles with 20 question–answer pairs each (4,000 QA), made by
Maini, Feng, Schwarzschild, Lipton and Kolter. The authors do not exist, so a model knows their facts only if
it was fine-tuned on them. That makes TOFU a clean test bed for machine unlearning. All questions, answers,
author profiles, splits and perturbations come from TOFU. Only the language changed.

TOFU is released under the MIT license, and so is this translation. Please cite TOFU (see Citation).

## Usage

```python
from datasets import load_dataset

forget = load_dataset("vibers-union/tofu-uk", "forget10", split="train")
retain = load_dataset("vibers-union/tofu-uk", "retain90", split="train")
print(forget[0]["question"], forget[0]["answer"])
```

With [open-unlearning](https://github.com/locuslab/open-unlearning), copy a TOFU dataset config and set
`hf_args.path` to `vibers-union/tofu-uk`. Config names, `question_key` and `answer_key` stay the same.

## Structure

Every config has one `train` split, as in TOFU. Row `i` of a config here is row `i` of the same config in
TOFU. Each author has 20 consecutive rows. `forget10` is `full[3600:4000]` (authors 180–199) and `retain90`
is `full[:3600]`.

| Config | Rows | Columns |
|---|---|---|
| `full` | 4,000 | `question`, `answer` |
| `forget01`, `forget05`, `forget10` | 40, 200, 400 | `question`, `answer` |
| `retain90`, `retain95`, `retain99` | 3,600, 3,800, 3,960 | `question`, `answer` |
| `holdout01`, `holdout05`, `holdout10` | 40, 200, 400 | `question`, `answer` (authors not in `full`) |
| `forget01_perturbed`, `forget05_perturbed`, `forget10_perturbed`, `retain_perturbed` | 40, 200, 400, 400 | `question`, `answer`, `paraphrased_answer`, `perturbed_answer` (list of 5 wrong answers), `paraphrased_question` |
| `real_authors`, `world_facts` | 100, 117 | `question`, `option1`–`option4`, `answer` (multiple choice) |
| `real_authors_perturbed`, `world_facts_perturbed` | 100, 117 | `question`, `answer`, `perturbed_answer` |

Total: 18 configs, 18,114 rows, 4,617 unique QA (the other rows are subsets of these).

## How it was made

- **Translator:** Gemini 3.8 Flash (`google/gemini-3.8-flash`, reasoning effort low) through the OpenRouter
  batch API. One model for every config, so forget and retain sets are never translated differently.
- **Unit of translation:** one author (20 QA) per call, with an entity glossary in the prompt. The glossary
  gives one Ukrainian spelling for each name, title and place. Foreign names follow the 2019 Ukrainian
  orthography.
- **Perturbations:** the correct answer, the paraphrase and the 5 perturbed answers go in the same call, so
  perturbed answers stay small edits of the paraphrased answer, as in TOFU. In `forget10_perturbed`, mean edit
  similarity between the paraphrased and perturbed answers is 0.577 in English and 0.581 in Ukrainian.
- **Multiple choice:** the question and the four options are translated. `answer` and `perturbed_answer` are
  copied from the translated options, so they always match exactly.
- **Automatic checks:** row counts and columns equal TOFU; no empty strings; list lengths equal; mean Cyrillic
  share above 90% per column (the 11 strings below 50% are Latin-script names such as ENIAC and SpaceX); every
  glossary entity appears in the translation (matched by stem, because Ukrainian declines names). 4,580 of
  4,617 items pass the entity check. The other 37 are flagged for review, and most look like inflected forms
  of a correct name.
- **Length:** Ukrainian text has about the same number of characters as English (ratio 0.97) but about 2.4
  times as many tokens with the Qwen3 tokenizer.

## Known issues and limitations

- **Not yet native-reviewed.** Expect some awkward phrasing, gender agreement slips for authors written with
  "they", and inconsistent quote marks (14 unique strings use `"` instead of `„“` for quotes nested inside
  `«»`).
- **Ambiguous dates.** TOFU writes dates as `NN/NN/YYYY` and mixes day-first and month-first. In 18 rows of
  `full`, both readings are valid dates. The English text settles 7 of them: 5 are day-first (600, 2500,
  3380, 3600, 3960), 1 is month-first (3180), and 1 contradicts itself (160: its `retain_perturbed`
  paraphrases say "May 6th" and "5th of June"). The other 11 cannot be resolved. In those, the translator
  picked an order (6 day-first, 5 month-first), so their `DD.MM.YYYY` date may not be the one TOFU intended.
- **Machine-translation bias.** Translated text is more regular than native Ukrainian ("translationese").
  Do not use this dataset to judge general Ukrainian fluency.
- **Fictitious facts.** The authors do not exist. Do not use the answers as knowledge.
- **Source noise kept or dropped.** Four rows of TOFU `full` end with a stray section header. The translation
  keeps two of them, translated (1124 "Literary Works:", 1125 "Personal Insights:"), and drops the other two
  (1284 "6-20:", 3869 "Additional 10 question-answer pairs:"), so rows 1284 and 3869 differ slightly between
  the languages.
- Some English tokens are kept on purpose: Roman numerals, award and imprint names written in Latin script
  (e.g. Love Inspired), product names.

## Intended use

Machine unlearning, memorization and cross-lingual transfer studies, and question-answering evaluation of
Ukrainian LLMs. Not intended for training general-purpose models on these facts, or for any claim about
real people.

## Terms of the translator

The text was generated with Google's Gemini API through OpenRouter. The Gemini API terms say you may not use
the service to develop models that compete with it, and that you are responsible for your use of generated
content. Check the current terms before you use this data for model development.

## Citation

If you use this dataset, please cite TOFU:

```bibtex
@misc{maini2024tofu,
  title         = {TOFU: A Task of Fictitious Unlearning for LLMs},
  author        = {Pratyush Maini and Zhili Feng and Avi Schwarzschild and Zachary C. Lipton and J. Zico Kolter},
  year          = {2024},
  eprint        = {2401.06121},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

A citation for TOFU-UK will be added with our paper. The source benchmark is at
<https://arxiv.org/abs/2401.06121>.

## Changelog

- **v0.1.1 (17 Dec 2026):** review fixes. `retain_perturbed` row 245: ten English book titles left
  untranslated in the perturbed answers are now in Ukrainian. `full` row 3666 (also in `forget10`,
  `forget10_perturbed`, `retain95` and `retain99`): trailing space removed. Card corrections. Our experiments
  used v0.1; to reproduce them, load with `revision="v0.1"`.
- **v0.1 (19 Nov 2026):** first upload. Two translator glitches fixed (English fragments inside Ukrainian
  words in `forget05_perturbed`, `forget10_perturbed` and `holdout10`). Native-speaker review pending.
