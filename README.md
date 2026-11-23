# **Does English Unlearning Reach Ukrainian?**

*Cross-lingual machine unlearning, EN↔UK — UCU NLP semester project*

<div align="center">
<table>
  <tr>
    <td align="center">
      <a href="https://github.com/Stalex575">
        <img src="https://github.com/Stalex575.png" width="100px;" alt="Oleksandr Stadnik"/><br />
        <sub><b>Oleksandr Stadnik</b></sub>
      </a><br />
      <sub>@Stalex575</sub>
    </td>
    <td align="center">
      <a href="https://github.com/VlaDisLav23232">
        <img src="https://github.com/VlaDisLav23232.png" width="100px;" alt="Vladyslav Shymanovskiy"/><br />
        <sub><b>Vladyslav Shymanovskiy</b></sub>
      </a><br />
      <sub>@VlaDisLav23232</sub>
    </td>
    <td align="center">
      <a href="https://github.com/Oleksii-Lasiichuk">
        <img src="https://github.com/Oleksii-Lasiichuk.png" width="100px;" alt="Oleksii Lasiichuk"/><br />
        <sub><b>Oleksii Lasiichuk</b></sub>
      </a><br />
      <sub>@Oleksii-Lasiichuk</sub>
    </td>
  </tr>
</table>
</div>

## Question

**Does English unlearning reach Ukrainian?** Direction, scale and reversibility of cross-lingual forgetting in EN↔UK language models.

A multilingual model is fine-tuned on a body of personal facts in English and Ukrainian. An erasure
request is honoured in one language only. We measure how much of that knowledge stays reachable in the
other language, whether the answer is asymmetric in direction, whether it depends on model size, and —
when the knowledge looks gone — whether it is gone or only suppressed.

**Why it matters.** GDPR Art. 17 erasure requests are filed in one language, in one jurisdiction, against
a model deployed in many, and unlearning is evaluated in the language of the request. If residual access
survives in a second language, or returns after a routine post-deployment event (requantization for
cheaper serving, a small fine-tune on new user data), the erasure is cosmetic.

**Not a goal.** We do not propose a new unlearning method.

## Design in one paragraph

Translate the full TOFU benchmark into Ukrainian with a fixed entity glossary and a three-step quality
gate, and release it. Fine-tune instruct models on EN+UK, all full fine-tune, no LoRA, with two model
factors that change one at a time: **size** inside Qwen3 (0.6B / 1.7B / 4B; 8B in reserve) and **family** at
3–4B (Qwen3-4B, Gemma-3-4B-it, Llama-3.2-3B-Instruct, the last only if it learns the facts in Ukrainian).
Qwen3-1.7B is the confirmatory model. Llama-3.2-1B is an English reproduction anchor. Unlearn with GradDiff and SimNPO in three conditions (forget EN, forget UK, forget EN+UK),
logging forgetting in both languages every 25 updates and comparing at matched source-language
forgetting, so method, language and size are the only things that vary. Score oracle-normalized removal
in both languages, normalized by the joint condition so direction is not confused with
measurement language, plus judge-validated leakage, TOFU utility and Belebele EN/UK. Then attack the
result: 4-bit requantization and k-step relearning in the same and in the other language (each against
its own control), logit lens, romanized and answer-language-switched queries.

## Deliverables

1. **Paper** — direction, scale and reversibility of EN↔UK unlearning.
2. **TOFU-UK** — the first public, full, native-speaker-validated Ukrainian translation of TOFU: every
   config, drop-in compatible with `locuslab/TOFU` and `open-unlearning`, with an entity glossary and a QC
   report. Released on the Hugging Face Hub in week 5 for the Ukrainian NLP community.
3. **Code** — the translation/QC pipeline and the experiment repo.

## Documents

| File | What it is |
|---|---|
| [`docs/roadmap.html`](docs/roadmap.html) | **6-week roadmap and live status.** Status diagram, models and why, schedule, gates, 123 jobs, open checks. Overrides the timeline, job counts and budget in PLAN.md |
| [`PLAN.md`](PLAN.md) | **Design.** Positioning, protocol, hypotheses, models, experiment matrix, paper outline (rev. 2.2) |
| [`docs/design-review.md`](docs/design-review.md) | Review of revision 1, and what changed because of it; §7 logs the revision 2 → 2.1 changes |
| [`project-investigation.md`](project-investigation.md) | Revision 1, superseded. Literature evidence for Related Work only — its novelty claims are wrong (see banner) |

## Status

End of week 1 of 6. Data pipeline and TOFU-UK (18 configs) are done; the fine-tune configs are written and not yet run on a GPU.
Live status, with evidence for each step, is in [`docs/roadmap.html`](docs/roadmap.html). Next gate: Gate 0 (reproduction anchor,
templates, memory tests), then Gate A (does each model learn the facts in Ukrainian).

## Results

To be filled in from week 3 (first result: partial transfer and direction asymmetry on Qwen3-1.7B).
