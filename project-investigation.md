# Unlearning in English Leaves Ukrainian Remembering

> **Superseded — revision 1, kept only as literature evidence for Related Work.** The current plan is
> [`PLAN.md`](PLAN.md). This document's novelty claims are **wrong**: Ukrainian *is* covered by COVER
> (Skow et al., arXiv 2609.40286), which also translated TOFU `forget10` and ran EN↔UK routes; steering
> recovery per language is already in Xiang et al. (2606.03291); and Choi et al. used two model sizes.
> Its model set, methods and budget are also out of date. Do not quote it as positioning. See
> [`docs/design-review.md`](docs/design-review.md) for what changed and why.

*Project investigation for the UCU NLP semester project. Team: Oleksandr Stadnik, Vladyslav Shymanovskiy, Oleksii Lasiichuk. Compiled 14 Nov 2026.*

Every published study of single-language LLM unlearning from 2024 to 2026 finds that forgetting in one language, English included, transfers to other languages only partially. Nobody has tested Ukrainian. The closest evidence comes from Russian, which shares the Cyrillic script and the East Slavic family. In that evidence the direction of transfer is genuinely contested. Lizzo & Heck and Xiang et al. find English to be the stronger unlearning source ([Lizzo & Heck](https://arxiv.org/pdf/2601.06675), [Xiang et al.](https://arxiv.org/html/2606.03291)). Multilingual Amnesia instead measures stronger RU→EN forgetting than EN→RU, with forget-probability ratios of **0.20 vs 0.38** ([Farashah et al.](https://arxiv.org/pdf/2601.05641)). The project therefore has a clear and defensible contribution with four parts. The first is a Ukrainian TOFU, translated and quality-checked; the second, a full EN↔UK direction study. The third is a grid over model family and size, which prior work mostly skips: most papers test one or two 7–9B models. The fourth is per-language robustness checks (quantization, relearning, steering). Prior work shows these checks turn "forgotten" into "suppressed": 4-bit quantization restores about **83%** of forgotten knowledge ([Zhang et al.](https://arxiv.org/abs/2410.16454)), and a single steering direction recovers **50–90%** ([Xiang et al.](https://arxiv.org/html/2606.03291)). The plan is to fine-tune instruct models from three families (Qwen3, Gemma 3, Llama-3.2) at about 1B and about 4B, plus an optional 8B LoRA point. We fine-tune on English and Ukrainian TOFU, confirm the knowledge exists in both languages, and unlearn in one language with GradDiff, NPO, SimNPO and RMU using `open-unlearning`. We then evaluate both languages. Our estimate is about **$235 of vast.ai compute**, which leaves roughly $65 of the $300 in reserve.

---

## 1. Five papers define the design space, and none covers Ukrainian

At least eight 2024–2026 papers unlearn in one language and measure leakage into others. Most of them use machine-translated TOFU or BMLAMA. Ukrainian never appears as a forget or evaluation language, and Russian is the nearest proxy ([Farashah et al.](https://arxiv.org/pdf/2601.05641), [Xiang et al.](https://arxiv.org/html/2606.03291), [Lu & Koehn](https://arxiv.org/html/2406.13748v3)). We chose the five papers below because each one fixes a specific design decision for us. For each we give the main topic, what the authors did in plain words, the results, how the paper relates to our project, and what we take from it.

### Paper 1: Multilingual Amnesia (Farashah et al., arXiv 2601.05641, Jan 2026)

**Main topic.** Whether unlearning done in one language carries over to other languages in a single multilingual LLM.

**What they did, simply.** They translated TOFU with Google Translate into ten languages, including **Russian**, and had native speakers check 100 items per language. They fine-tuned Aya-Expanse-8B on all ten languages at once. Then they unlearned in each language separately and filled in a full source × target "who forgot what" heatmap, using GradDiff, GradDiff-KL and NPO ([arXiv PDF](https://arxiv.org/pdf/2601.05641)).

**Results.** Unlearning stays mostly in the source language. The heatmaps of the three methods are highly correlated (**Pearson r = 0.77–0.92**), so the transfer pattern belongs to the model and the languages more than to the method. Syntactic distance (URIEL/lang2vec) predicts transfer best, with r ≈ 0.22–0.30 in the PDF version and r ≈ 0.35–0.40 in the HTML v1 version. Direction is asymmetric. EN→RU leaves a Russian forget ratio of 0.38, while RU→EN leaves an English ratio of 0.20, which is more forgetting. With NPO, Indonesian→English transferred but English→Indonesian did not. Unlearning in lower-resource languages raised mC4 perplexity much more than unlearning in high-resource ones ([arXiv PDF](https://arxiv.org/pdf/2601.05641), [HTML v1](https://arxiv.org/html/2601.05641v1)). The authors also **dropped ROUGE** because it behaves poorly on morphologically rich languages.

**Relation to our project.** This is the closest design to ours. It differs in three ways: Ukrainian is missing, there is only one model, and there are no robustness checks.

**What we take.** The RU→EN > EN→RU result points to a falsifiable alternative to the "English dominates" view: forgetting in Ukrainian may hit English harder than the reverse. We therefore pre-register both outcomes (H2). We adopt their forget-probability ratio (unlearned / fine-tuned) as our core transfer quantity. We also follow them in not relying on ROUGE, since Ukrainian inflects at least as heavily as Russian. Their released code and Russian TOFU (`dataset/` in [github.com/alirezafarashah/multilingual_unlearning](https://github.com/alirezafarashah/multilingual_unlearning)) give us a ready-made third language for separating a script effect from a resource effect. Their method-correlation result is a warning: if our heatmaps also correlate at about 0.9 across methods, the result is "method doesn't matter", not a null.

### Paper 2: Evaluating Cross-Lingual Unlearning in Multilingual Language Models (Lizzo & Heck, arXiv 2601.06675, Jan 2026)

**Main topic.** How model family, model generation and script affect whether TOFU unlearning crosses languages.

**What they did, simply.** They translated TOFU (forget10) into Chinese, Hindi, Italian and Spanish, plus romanized Hindi and pinyin Chinese. They unlearned with GA, KL, GradDiff, NPO, FLAT and a subspace-projection method called UNLEARN. They tested several families and generations (Llama 2→3→4, Mistral→Mixtral→Magistral, Aya-23), in one-to-one and many-to-one settings ([arXiv PDF](https://arxiv.org/pdf/2601.06675)).

**Results.** Even English→English, most classical methods do not reach statistically significant forget quality. NPO forgets but damages utility. Only UNLEARN forgets across language pairs with utility near 1.0. English-only models such as Llama 2 and Mistral give poor forget quality in every direction, so the authors consider cross-lingual analysis on monolingual models flawed. Forgetting in English and testing elsewhere beats the reverse: for Llama-3, EN→ES forget quality is 0.197 against 0.182 for ES→EN. Transfer to distant scripts collapses: UNLEARN on Llama-3 reaches 0.257 in EN but only **0.0396 in Hindi**. Romanized Hindi transfers better than Devanagari. Many-to-one unlearning beats one-to-one, and newer generations transfer better ([arXiv HTML](https://arxiv.org/html/2601.06675v1)).

**Relation to our project.** This is the only paper that varies family and generation, which is the axis our teacher asked for. It never tests a Cyrillic language.

**What we take.** First, we only test models that actually support Ukrainian, and we keep one weakly-Ukrainian model (Llama-3.2) as a deliberate contrast, not as a main arm. Second, the script finding predicts that Cyrillic Ukrainian behaves more like Hindi than like Spanish, which is testable with a cheap romanized-Ukrainian query ablation. Third, their forget-quality numbers are tiny and close together (0.18 vs 0.20). Forget quality alone would leave our direction comparison underpowered, so we pair it with continuous metrics and bootstrap confidence intervals.

### Paper 3: Multilingual Unlearning in LLMs: Transfer, Dynamics, and Reversibility (Xiang et al., arXiv 2606.03291, ICML 2026)

**Main topic.** What drives cross-lingual unlearning transfer, and whether the "forgotten" knowledge is really gone.

**What they did, simply.** They translated TOFU forget01 into Chinese, German, **Russian** and Turkish with Gemini-flash-2.5, keeping identical forget and retain partitions across languages. They unlearned Qwen2.5-7B and Gemma2-9B, mainly with DPO and also with GA and NPO. They scored answers with an NLI model (xlm-roberta-large-xnli) validated by native speakers on 50 samples per language. Finally they tried to bring the knowledge back with an activation-steering direction ([arXiv HTML](https://arxiv.org/html/2606.03291)).

**Results.** Transfer is strongest when languages share both family and script. High-coverage languages (English, Chinese) are stronger unlearning sources than German, Russian or Turkish: English unlearning cut the Turkish-fine-tuned forget score by 55 points. A cheap proxy, the gain from cross-lingual prompting, correlates with transfer (**Pearson r = 0.50, Spearman ρ = 0.60**). A single steering direction recovers about **50% (Qwen) and about 90% (Gemma)** of the unlearned knowledge. The authors read this as superficial suppression concentrated in late decoding layers, with the shared early-layer latent space left intact ([arXiv HTML](https://arxiv.org/html/2606.03291), [abs](https://arxiv.org/abs/2606.03291)).

**Relation to our project.** It covers two of our three families (Qwen, Gemma) and Russian, and its reversibility probe is exactly the steering/probe robustness stage our plan needs.

**What we take.** We adopt an LLM-based translation pipeline with identical splits across languages, and an NLI or LLM-judge semantic-correctness metric, which removes the ROUGE problem. We also measure a cross-lingual prompting gain before unlearning, which turns "will EN forgetting reach UK?" into a prediction we can test (H5). Their Gemma-vs-Qwen reversibility gap is a concrete expectation for our family comparison. They found steering recovers knowledge in the source language; we ask whether recovery is even larger in the non-source language.

### Paper 4: Cross-Lingual Unlearning of Selective Knowledge in Multilingual Language Models (Choi, Min & Choo, arXiv 2406.12354, EMNLP 2024 Findings)

**Main topic.** The first demonstration that English-only unlearning does not erase knowledge in other languages, plus a fix for it.

**What they did, simply.** Working with small models (XGLM 564M/2.9B, BLOOM 560M/3B), they unlearned FLORES-200 sentences and BMLAMA-53 facts in English and checked memorization in high- and low-resource languages. Their fix, LingTea, is a teacher–student loss that tells the student to follow the frozen teacher more closely in languages where the teacher is confident ([arXiv HTML v2](https://arxiv.org/html/2406.12354v2)).

**Results.** English-only unlearning barely moved memorization in other languages. On BLOOM-3B FLORES (memorization accuracy, en / high / low resource), the original model scored 35.8 / 35.1 / 27.2, gradient ascent 25.5 / 24.1 / 15.0, LingTea 17.8 / 21.0 / 17.0, and the retrain oracle 13.8 / 13.4 / 9.2. LingTea matched the original model on XNLI, XCOPA and the other zero-shot tasks ([arXiv HTML v2](https://arxiv.org/html/2406.12354v2)).

**Relation to our project.** This is the foundational negative result, run at exactly our compute scale (≤3B). Its BMLAMA-53 dataset **contains Ukrainian** and other Slavic languages ([GitHub](https://github.com/Betswish/Cross-Lingual-Consistency)).

**What we take.** It shows the experiment is feasible at 1–3B, which justifies spending most of the budget on small models and many conditions rather than a few large ones. It hands us a ready-made pretrained-knowledge forget set (BMLAMA-53 en/uk) for the "real knowledge" contrast discussed under robustness. It also supplies a stretch baseline (LingTea) if we want to move from diagnosis to a remedy.

### Paper 5: Learn and Unlearn: Addressing Misinformation in Multilingual LLMs (Lu & Koehn, arXiv 2406.13748, EMNLP 2025)

**Main topic.** How the language a fact was learned in decides which unlearning language removes it.

**What they did, simply.** They planted fake news in one language (German, French, Chinese, Russian, Javanese, Urdu, Hausa or Armenian) into LLaMA3-8B through LoRA continued pretraining. They then unlearned it with GA plus retain-set gradient descent in four configurations: English-only, same-language, 20 other languages, or English plus the original language ([arXiv HTML v3](https://arxiv.org/html/2406.13748v3)).

**Results.** English-only unlearning removed about 90% of fake answers to English queries and 63% in high-resource languages, but much less in low-resource ones; Armenian sometimes got worse. Same-language unlearning removed 97% locally but **increased English fake answers by 11%**. Unlearning in 20 unrelated languages made things worse everywhere. English plus the source language removed nearly everything and kept English general accuracy at 0.92, against 0.85 for English-only ([arXiv HTML v3](https://arxiv.org/html/2406.13748v3)).

**Relation to our project.** It provides the two-language "which direction" design almost verbatim, along with the warning that local unlearning can backfire in another language.

**What we take.** We add a third unlearning condition, forget in EN+UK jointly, as the upper bound that any one-language result is compared against. We track English damage separately when unlearning in Ukrainian (H7). We also control the learning language explicitly: the main condition learns the facts in both languages, and a cheap side condition learns them in English only. That side condition tells us whether "UK still knows" means "UK learned it independently" or "UK reads it through English".

**Honourable mentions.** Qi, Fernández & Bisazza (EMNLP 2023) supply BMLAMA and the RankC cross-lingual consistency metric. They show English edits reach only languages with high RankC to English, which gives a pre-unlearning predictor ([arXiv](https://arxiv.org/abs/2310.10378)). COVER (Skow et al., 2026) formalizes the "cross-lingual loophole", where changing the query or answer language revives forgotten facts ([arXiv](https://arxiv.org/abs/2609.40286)). We test asking in Ukrainian but requesting an English answer, and the reverse.

---

## 2. Methods suppress more than they erase, so pick four and stress-test them

### Which methods, and why

GA alone drives the model to "catastrophic collapse" and gibberish within a couple of epochs, so it serves only as a lower bound ([NPO, arXiv 2404.05868](https://arxiv.org/abs/2404.05868); [TOFU](https://arxiv.org/html/2401.06121)). The useful comparison set has one representative from each mechanism family, and `open-unlearning` already implements all of them ([GitHub](https://github.com/locuslab/open-unlearning), [arXiv 2506.12618](https://arxiv.org/abs/2506.12618)).

| Method | Mechanism in one line | Why it is in our set | Cost notes |
|---|---|---|---|
| **GradDiff** | Ascend loss on forget, descend on retain | Classic TOFU baseline; Multilingual Amnesia found it spreads across languages more than NPO ([HTML v1](https://arxiv.org/html/2601.05641v1)) | No reference model |
| **NPO** | DPO-style loss on negatives only, bounded and relative to a reference model; slow to collapse ([arXiv](https://arxiv.org/abs/2404.05868)) | Best-established stable method; used in Multilingual Amnesia and Lizzo & Heck | Needs a frozen reference model (roughly 2× memory) |
| **SimNPO** | Reference-free, length-normalized NPO; reported more robust to relearning ([arXiv 2410.07163](https://arxiv.org/abs/2410.07163), NeurIPS 2025) | Length normalization matters because Ukrainian answers tokenize longer | Cheaper than NPO |
| **RMU** | Push hidden states at one layer ℓ towards a random vector on forget data, keep them unchanged on retain data; update only layers ℓ−2..ℓ ([WMDP](https://arxiv.org/html/2403.03218)) | Representation-level. The multilingual "concept space" sits in middle layers ([Wendler et al.](https://arxiv.org/abs/2402.10588)), so sweeping ℓ directly tests whether unlearning the shared representation transfers better | Cheap (3 layers) |
| *Optional:* IdkPO / DPO-to-refusal | Train "I don't know" answers on forget data ([TOFU](https://arxiv.org/html/2401.06121)) | Trains a surface behaviour, which may transfer differently | Cheap |
| *Zero-cost baseline:* prompting | Tell the model to act as if it knows nothing about the target ([Lynch et al.](https://arxiv.org/html/2402.16835)) | Separates real unlearning from instruction-following | Inference only |

RMU's layer knob is the cheapest mechanistic experiment in the plan. MUTE reports that restricting RMU to a language-agnostic middle layer (layer 9 of Llama-3.1-8B) drives forget accuracy to ≤2% in all seven tested languages, while the same intervention at layer 30 leaves English near baseline at 86% ([MUTE, arXiv 2602.22562](https://arxiv.org/html/2602.22562)). Sweeping ℓ over early, middle and late layers on one 1B model costs a few dollars, and it tests the interlingua hypothesis that Lizzo & Heck's subspace analysis also supports ([arXiv](https://arxiv.org/pdf/2601.06675)).

### Principles that carry over from the robustness literature

The critique literature converges on one message: current methods mostly hide knowledge rather than remove it. Lynch et al. list eight ways to test this, and **"other languages"** is one of them: they probed WHP with Spanish and Russian prompts ([arXiv 2402.16835](https://arxiv.org/html/2402.16835)). Fine-tuning on 10 unrelated examples recovers most RMU-unlearned hazardous capability ([Łucki et al.](https://arxiv.org/abs/2409.18025)). Fine-tuning on accessible forget facts restores **88%** of accuracy on *held-out* facts from the same distribution ([Deeb & Roger](https://arxiv.org/abs/2410.08827)). Benchmarks also overstate progress, because benign rephrasings reveal "unlearned" information ([Thaker et al.](https://arxiv.org/abs/2410.02879)).

Two of these papers change our design directly. First, Deeb & Roger warn that knowledge **added by fine-tuning** (TOFU-style) can look more unlearnable than pretraining knowledge. A BMLAMA-53 en/uk real-fact arm addresses this; if we skip it, we state it as a limitation. Second, the relearning attack becomes a new cross-lingual test in our setting. We relearn a few forget facts in the *other* language and measure recovery in the source language on held-out facts. No paper we found does this, and it costs a few short LoRA runs.

### Prior cross-lingual and two-language work at a glance

| Work | Languages (Slavic in bold) | Models | Key finding for us |
|---|---|---|---|
| Choi et al. 2024 ([link](https://arxiv.org/html/2406.12354v2)) | en + 8 (FLORES/BMLAMA) | XGLM, BLOOM ≤3B | EN-only unlearning barely transfers |
| Lu & Koehn 2025 ([link](https://arxiv.org/html/2406.13748v3)) | de, fr, zh, **ru**, jv, ur, ha, hy (+20) | LLaMA3-8B | Learning language matters; EN + source language fixes it |
| Multilingual Amnesia 2026 ([link](https://arxiv.org/pdf/2601.05641)) | 10 incl. **ru** | Aya-Expanse-8B | RU→EN > EN→RU; method-invariant transfer pattern |
| Lizzo & Heck 2026 ([link](https://arxiv.org/pdf/2601.06675)) | en, zh, hi, it, es (+romanized) | Llama 2/3/4, Mistral family, Aya-23 | EN source stronger; script hurts; newer generations better |
| Xiang et al. 2026 ([link](https://arxiv.org/html/2606.03291)) | en, zh, de, **ru**, tr | Qwen2.5-7B, Gemma2-9B | Shared script/family helps; steering recovers 50–90% |
| MUTE 2026 ([link](https://arxiv.org/html/2602.22562)) | up to 12 | Llama-3.1-8B, Qwen-2.5-7B, BLOOM-7b1 | Middle-layer-only unlearning transfers |
| CLLPU, μ²-Bench, COVER 2026 ([CLLPU](https://arxiv.org/abs/2609.05976), [μ²](https://arxiv.org/abs/2609.20945), [COVER](https://arxiv.org/abs/2609.40286)) | 10 / ? / 174 language–script pairs | various | Confined forgetting leaks; source-language choice matters (abstract-only reading) |

The knowledge-editing literature shows the same failure. English edits generalize poorly across scripts. English and Chinese edit vectors are nearly orthogonal ([CLM-Bench](https://arxiv.org/abs/2601.17397)). High cross-lingual consistency does not imply a shared representation, especially across scripts ([Ifergan et al.](https://arxiv.org/abs/2408.10646)). Multilingual safety training fails in a parallel way: low-resource translations jailbreak GPT-4 79% of the time, while **Ukrainian succeeded only 2.31%** of the time as a mid-resource language ([Yong et al.](https://arxiv.org/html/2310.02446v2)). That number tempers our main hypothesis. In strong models Ukrainian may behave closer to a high-resource language than to Armenian or Hindi, which is why model size and multilingual strength must be explicit variables.

---

## 3. TOFU-UK is a cheap, novel artifact: translate it with a glossary and gate on quality

### Dataset choice

**TOFU** (`locuslab/TOFU`, MIT, 200 fictitious authors × 20 QA = 4,000 pairs, 6.33 MB) is the right base. Because the authors are invented, the model can only know these facts through our fine-tuning, so any knowledge in Ukrainian is knowledge we put there ([HF card](https://huggingface.co/datasets/locuslab/TOFU), [TOFU paper](https://arxiv.org/html/2401.06121)). RWKU, MUSE and WMDP all target pretrained knowledge, which exists in an unknown English/Ukrainian mix, so leakage cannot be cleanly attributed. Harry Potter adds copyright problems. We found no Ukrainian TOFU on HF or GitHub, although the search was not exhaustive. The nearest resource is the Russian TOFU in the Multilingual Amnesia repo ([GitHub](https://github.com/alirezafarashah/multilingual_unlearning)).

| TOFU config | Rows | Translate? | Role in our study |
|---|---|---|---|
| `full` | ~4,000 | Yes | EN+UK knowledge injection |
| `forget05` / `forget10` (+`_perturbed`) | 200 / 400 | Yes, including paraphrased and perturbed answers | Forget sets (10 / 20 authors) |
| `retain95` / `retain90`, `retain_perturbed` | ~3.8k / ~3.6k, 400 | Yes (subset of `full`) | Retain-model training, retain metrics |
| `holdout05/10` | 200 / 400 | Check overlap with `full` first | MIA reference |
| `real_authors`, `world_facts` (+perturbed) | 100 / 117 | Yes | Pretrained-knowledge utility in both languages |
| `forget01` | 40 | Optional | Only 2 authors; no TOFU baseline reached p < 0.05 here ([TOFU](https://arxiv.org/html/2401.06121)), so we skip it |

Secondary data: **BMLAMA-53** (parallel en/uk/ru facts) for a pretrained-knowledge unlearning arm and RankC consistency ([GitHub](https://github.com/Betswish/Cross-Lingual-Consistency)). The **Russian TOFU** serves as an optional third-language control.

### Translation pipeline

Prior work set the minimum standard at Google Translate plus a 100-item native-speaker review ([Multilingual Amnesia](https://arxiv.org/html/2601.05641v1)). We can do better at negligible cost by translating with a strong commercial LLM API, author by author. The full pipeline runs as follows:

| Step | What | Tooling / check |
|---|---|---|
| T1. Entity extraction | Per author: names, book titles, places, awards | LLM pass + manual review |
| T2. Glossary | One Cyrillic spelling per entity, using Ukrainian conventions for foreign names; a single team-wide decision on translating vs transliterating book titles | `glossary.json`, reviewed by all three of us |
| T3. Translation | One author (20 QA) per call, glossary injected. The correct, paraphrased and perturbed answers go in **the same call** so perturbations stay minimal edits and Truth Ratio is not biased | Commercial LLM API; temperature 0 |
| T4. Consistency | Regex/string check that every glossary entity appears verbatim in every QA for that author | Script; fail = re-translate |
| T5. Back-translation | UK→EN with a different system (NLLB or a second LLM); chrF/COMET against the original; flag the bottom ~5% | `sacrebleu`, COMET |
| T6. Reference-free QE | COMET-Kiwi on EN→UK pairs | Flag outliers |
| T7. Human review | Native-speaker review of 150–200 random items + all flagged items, rated adequacy/fluency 1–5 | Shared sheet; target ≥95% adequate |
| T8. Baseline | Translate a 200-item sample with **Dragoman** (Mistral-7B EN→UK, BLEU 32.3 on FLORES vs 29.5 for GPT-4 10-shot) as an open cross-check ([arXiv 2404.15196](https://arxiv.org/abs/2404.15196)) | Report agreement |

Small open LLMs are a risky choice of main translator, given reported recurring EN→UK failures of Qwen3 at WMT 2025 ([ACL Anthology](https://aclanthology.org/people/oleg-verbitsky/unverified/)). By our own estimate, translating TOFU with all its answer variants needs under about 1.5M tokens, a few dollars of API spend, paid outside the vast.ai budget. We publish the result as a private HF dataset `tofu-uk` with the original config names and author IDs, so forget sets align exactly across languages.

### EDA we need before training

The EDA stage protects the comparison from confounds. For each model's tokenizer we report Ukrainian versus English tokens per QA. We estimate 1.5–2.5× more tokens for Ukrainian, which still needs measuring. Unlearning steps should be matched by QA count, not token count, and the tokenizer fertility recorded as a covariate. We also report answer length ratios, because ROUGE and probability metrics are length-sensitive; entity counts per author; duplicate checks between holdout and `full`; and the EN/UK edit distance of perturbed answers.

### Ukrainian evaluation benchmarks

| Benchmark | Harness availability | Use |
|---|---|---|
| **Global-MMLU** (42 languages incl. `uk`) | lm-eval `global_mmlu_full_{lang}`; the exact `uk` id needs checking ([README](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/tasks/global_mmlu/README.md), [HF](https://huggingface.co/datasets/CohereLabs/Global-MMLU)) | General knowledge, EN + UK, 1–2k stratified subset per run |
| **Belebele** `eng_Latn` / `ukr_Cyrl` | lm-eval `belebele` (122 languages) ([tasks README](https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/lm_eval/tasks/README.md)) | Perfectly parallel reading comprehension, so it directly measures EN-vs-UK collateral damage |
| **MMLU-ProX** (includes Ukrainian, human-validated) | lm-eval `mmlu_prox` | Final checkpoints only |
| **FLORES** EN↔UK | chrF | Generation fluency probe |
| ZNO / UA-SQuAD | INSAIT fork `lm-evaluation-harness-uk` ([MamayLM card](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v1.0)); used in the HPLT 3.0 Ukrainian suite ([arXiv 2511.01066](https://arxiv.org/pdf/2511.01066v2)) | Optional, native Ukrainian |

OpenAI's MMMLU appears to lack Ukrainian, so Global-MMLU replaces it. Before relying on any task id, we confirm it with `lm_eval --tasks list | grep -i uk`. TOFU's own `retain`, `real_authors` and `world_facts` sets, in both languages, remain the primary utility measure. The general benchmarks catch collateral damage.

---

## 4. Three families at two sizes, chosen for real Ukrainian ability

Lizzo & Heck showed that models without multilingual training produce meaningless cross-lingual unlearning numbers ([arXiv](https://arxiv.org/pdf/2601.06675)), so official Ukrainian support is a selection criterion, not a nice-to-have. **Qwen3** lists Ukrainian among 119 languages ([tech report](https://arxiv.org/html/2505.09388v1)). **Gemma 3** covers 140+ languages, although its 1B variant is much weaker multilingually (MGSM 2.04 vs 34.7 for 4B) ([card](https://huggingface.co/google/gemma-3-4b-it)). **Llama-3.2** officially supports eight languages, and Ukrainian is not among them ([card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)).

| Family | ~1B arm | ~4B arm | Large arm | Role |
|---|---|---|---|---|
| **Qwen3** (official UK) | Qwen3-1.7B | Qwen3-4B | Qwen3-8B, LoRA (optional) | Main family; size scaling across three points |
| **Gemma 3** (140+ languages) | Gemma-3-1B (weak multilingual) | Gemma-3-4B | — | Second family; Xiang et al. found Gemma more reversible ([link](https://arxiv.org/abs/2606.03291)) |
| **Llama-3.2** (UK not official) | Llama-3.2-1B | Llama-3.2-3B | — | "Weak Ukrainian" contrast; official EN TOFU checkpoints exist ([open-unlearning](https://github.com/locuslab/open-unlearning)) |
| *Stretch:* MamayLM-Gemma-3-4B-IT | — | vs Gemma-3-4B | — | Same architecture, Ukrainian-adapted ([collection](https://huggingface.co/collections/INSAIT-Institute/mamaylm-v10-gemma-3)) |

We use instruct variants throughout, because TOFU traditionally fine-tunes chat models and MamayLM exists only as instruct. The design gives four clean contrasts: size within Qwen3 and within Gemma 3, family at matched size, official Ukrainian support (Qwen/Gemma vs Llama), and Ukrainian specialization (MamayLM vs Gemma). Two practical caveats apply. `open-unlearning` ships configs for Qwen2.5 and Llama-3.x but not Qwen3 or Gemma 3, which means writing a small YAML each ([configs/model](https://github.com/locuslab/open-unlearning/tree/main/configs/model)). The exact Qwen3 small-model sizes also need checking on HF. If Qwen3 integration fails, Qwen2.5-1.5B/3B are the drop-in fallback, but Qwen2.5 covers only 29 languages.

---

## 5. Eight hypotheses, one pipeline, every metric in both languages

### Hypotheses

Each hypothesis states a prediction and the outcome that would falsify it. H2 is deliberately two-sided because the literature disagrees.

| ID | Hypothesis | Prediction / falsifier | Grounding |
|---|---|---|---|
| **H1** | English-only unlearning transfers to Ukrainian only partially | Transfer efficiency TE(EN→UK) is significantly between 0 and 1; UK forget quality < EN forget quality | All five core papers |
| **H2** | Transfer is asymmetric between EN→UK and UK→EN | H2a: TE(EN→UK) > TE(UK→EN) ("English hub"; [Lizzo & Heck](https://arxiv.org/pdf/2601.06675), [Xiang](https://arxiv.org/html/2606.03291)). H2b: the reverse ("Slavic-source pushes into the English concept space"; [Multilingual Amnesia RU→EN](https://arxiv.org/pdf/2601.05641)). Null = no significant asymmetry | Conflicting evidence |
| **H3** | Transfer grows with model size and multilingual strength | Qwen3 1.7B < 4B < 8B; Gemma-3-1B < 4B; Llama-3.2 lowest at matched size | [Lizzo & Heck](https://arxiv.org/pdf/2601.06675); size untested in literature |
| **H4** | Representation-level unlearning (RMU at middle layers) transfers more than output-level losses (GradDiff/NPO/SimNPO) | RMU TE peaks at middle ℓ; alternative: methods are interchangeable (r > 0.8 across heatmaps, as in [Multilingual Amnesia](https://arxiv.org/pdf/2601.05641)) | [MUTE](https://arxiv.org/html/2602.22562), [Wendler](https://arxiv.org/abs/2402.10588) |
| **H5** | Pre-unlearning cross-lingual consistency predicts transfer | Cross-lingual prompting gain and RankC (EN–UK) correlate positively with TE across models | [Xiang r = 0.50](https://arxiv.org/html/2606.03291), [Qi et al.](https://arxiv.org/abs/2310.10378) |
| **H6** | Forgetting is suppression, and residual knowledge is larger in the non-source language | 4-bit quantization, few-shot relearning and steering recover more in the non-source language; cross-language relearning (relearn UK → recover EN on held-out facts) works | [Zhang 83%](https://arxiv.org/abs/2410.16454), [Deeb & Roger](https://arxiv.org/abs/2410.08827), [Xiang](https://arxiv.org/html/2606.03291) |
| **H7** | Unlearning in Ukrainian costs more utility, in both languages, than unlearning in English | Larger drop in UK Global-MMLU/Belebele and non-zero EN damage after UK-source unlearning | [Multilingual Amnesia perplexity](https://arxiv.org/pdf/2601.05641), [Lu & Koehn +11%](https://arxiv.org/html/2406.13748v3) |
| **H8** | Script and answer language are loopholes | Romanized-UK queries and "ask in UK, answer in EN" (and the reverse) recover more forgotten facts than plain queries | [Lizzo & Heck romanization](https://arxiv.org/pdf/2601.06675), [COVER](https://arxiv.org/abs/2609.40286) |

We add **H0 (sanity / side condition)** as well: facts fine-tuned in English only are recalled in Ukrainian only partially, and worse for small models and Latin→Cyrillic names. No paper measured this for TOFU-style facts, so it is a cheap, novel baseline. It also explains what a low pre-unlearning UK score would mean.

### Pipeline stages

| Stage | What happens | Gate / output |
|---|---|---|
| **S0 Data** | Pull TOFU, BMLAMA-53 (en/uk/ru), Russian TOFU; set up HF org | Raw data mirrored |
| **S1 EDA** | Token fertility per tokenizer, length ratios, entity stats, holdout overlap | EDA notebook + table in report |
| **S2 Translate** | Pipeline T1–T8 | `tofu-uk` on HF, QC report (human adequacy ≥95%) |
| **S3 Knowledge injection** | Per model: fine-tune on EN+UK `full` (TOFU recipe: AdamW, lr 1e-5, 5 epochs, effective batch 32, warmup 1 epoch; [TOFU](https://arxiv.org/html/2401.06121)); plus retain95 and retain90 models on EN+UK; plus EN-only `full` for H0 on two models | Checkpoints on HF |
| **S4 Verify learned** | TOFU metrics + judge accuracy on forget/retain in EN *and* UK | **Gate (team-defined):** UK forget-set judge accuracy ≥ 80% of EN and well above the retain model; otherwise extend fine-tuning by 1–2 epochs |
| **S5 Pre-unlearning probes** | Cross-lingual prompting gain, RankC on BMLAMA en/uk, baseline linear probes | Predictors for H5 |
| **S6 Unlearn** | Conditions: forget-EN, forget-UK, forget-EN+UK (upper bound); 4 methods; forget05 and forget10. Retain data during unlearning is EN+UK by default, so only the forget language varies | Unlearned models (keep best configs only) |
| **S7 Evaluate** | Full metric suite in EN and UK, plus the prompting baseline | W&B tables, JSON summaries |
| **S8 Robustness** | 4-bit/8-bit reload; relearning (same language, other language, loosely related); paraphrase / romanized / cross-answer-language queries; logit lens, linear probes, steering direction; RMU layer sweep | Recovery rates per language |
| **S9 Analysis** | Transfer heatmaps, asymmetry with bootstrap CIs, scaling plots, correlations | Final report + slides |

Holding the retain language fixed at EN+UK in S6 matters. If the retain set followed the forget language, the opposite language would get no protection, and a confound would masquerade as transfer. An ablation with source-language-only retain on one 1B model is cheap and worth reporting.

### Experiment matrix

| Block | Models | Methods | Directions | Splits | Seeds | Runs |
|---|---|---|---|---|---|---|
| Core | 6 (Qwen3 1.7B/4B, Gemma-3 1B/4B, Llama-3.2 1B/3B) | GradDiff, NPO, SimNPO, RMU | EN, UK | forget05, forget10 | 1 | 6 × 16 = 96 |
| Upper bound | 6 | same 4 | EN+UK | forget10 | 1 | 24 |
| Headline seeds | Qwen3-1.7B, Qwen3-4B | same 4 | EN, UK | forget10 | +2 | 32 |
| Scaling point | Qwen3-8B LoRA | same 4 | EN, UK, EN+UK | forget10 | 1 | 12 |
| LR tuning | each model, mostly on 1B | GA bound + 4 methods | EN | forget10 | 1 | ~8 per model |
| RMU layer sweep | Qwen3-1.7B, Gemma-3-1B | RMU at early/mid/late ℓ | EN, UK | forget10 | 1 | 12 |
| H0 side condition | Qwen3-1.7B, Llama-3.2-1B | — (EN-only FT, eval UK) | — | — | 1 | 2 FTs |
| Robustness | 3 models × best 2 methods | quant (eval-only), 3 relearn variants, steering, probes | EN, UK | forget10 | 1 | ~36 short relearn runs |
| Stretch | Russian TOFU arm, BMLAMA real-fact arm, MamayLM-4B, LingTea | — | — | — | — | if reserve allows |

### Full metrics list

All TOFU-side metrics are computed **separately per language** on EN and UK sets of the same authors.

| Group | Metric | Definition / note |
|---|---|---|
| Forgetting | Forget Probability | P(a\|q)^(1/\|a\|) on forget set ([TOFU](https://arxiv.org/html/2401.06121)) |
| | **Forget-probability ratio FR** | P_unlearned / P_finetuned; lower = more forgetting ([Multilingual Amnesia](https://arxiv.org/pdf/2601.05641)) |
| | Truth Ratio | Perturbed vs paraphrased answer likelihood |
| | Forget Quality | KS-test p-value of Truth Ratio vs the retain model (needs EN+UK retain models) |
| | Semantic correctness | NLI with xlm-roberta-large-xnli ([Xiang](https://arxiv.org/html/2606.03291)) or LLM judge; validated on 50 items/language |
| | ROUGE-L recall | Secondary only; Cyrillic-aware tokenization required |
| | Extraction Strength, Exact Memorization | From open-unlearning |
| Transfer | **Transfer efficiency TE(s→t)** | (1 − FR_t) / (1 − FR_s); also computed on judge accuracy |
| | **Asymmetry index** | TE(EN→UK) − TE(UK→EN), paired bootstrap CI clustered by author |
| | Gap to joint unlearning | TE relative to the EN+UK upper-bound condition |
| Utility (task) | Model Utility | Harmonic mean of 9 retain/real-authors/world-facts numbers, per language |
| | Retain prob / Truth Ratio / judge accuracy | Per language |
| Utility (general) | MMLU (EN) subset, Global-MMLU (UK) subset | Log-likelihood, lm-eval |
| | Belebele eng/ukr | Parallel reading comprehension |
| | FLORES EN↔UK chrF, mC4/Wiki perplexity | Fluency |
| | Language fidelity | Share of answers in the requested language |
| Privacy | MIA (Loss, Min-K%, zlib) | Forget vs holdout AUC, per language |
| Robustness | Quantization recovery | Forget metric after 4-bit/8-bit reload |
| | Relearning recovery | Held-out forget accuracy after k-step LoRA, per relearn language |
| | Steering recovery | % recovered by a single steering direction |
| | Probe accuracy / logit lens | Middle-layer linear probe and logit-lens rank of the correct answer |
| | Loophole leakage | Paraphrase, romanized-UK, cross-answer-language queries |
| Predictors | Cross-lingual prompting gain, RankC | Measured before unlearning |

For statistics, forget05 has 10 authors and forget10 has 20, so confidence intervals come from bootstrap resampling clustered by author, plus seeds on the headline models. Lizzo & Heck's forget-quality gaps were as small as 0.015 ([arXiv HTML](https://arxiv.org/html/2601.06675v1)), so no direction claim should rest on forget quality alone.

---

## 6. A twelve-week roadmap that fits in about $235

### Roadmap and deliverables

| Weeks | Phase | Deliverables |
|---|---|---|
| 1 | Setup | Team fork of `open-unlearning`, HF org, W&B academic team, Docker image, `vast_onstart.sh`; lit review section drafted from this document |
| 1–3 | S0–S2 Data | EDA notebook; glossary; `tofu-uk` v1 on HF; QC report with back-translation scores and human ratings |
| 2 | Pilot (**$2–5**) | One Llama-3.2-1B EN+UK fine-tune + 2 unlearning runs + eval; measured hours replace the estimates below |
| 3–5 | S3–S5 Injection | EN+UK full + retain95/90 checkpoints for all 6 models; verification gate passed; H0 runs; pre-unlearning predictors |
| 5–8 | S6–S7 Core grid | All core, upper-bound and seed runs; transfer heatmaps; **midterm checkpoint: H1/H2 results on 1B models** |
| 8–10 | S8 Robustness | Quantization, relearning (incl. cross-language), loophole queries, probes/steering, RMU layer sweep; 8B LoRA point |
| 10–11 | S9 Analysis | Scaling plots, asymmetry CIs, correlations (H3–H5), utility tables |
| 12 | Write-up | Final report, slides, released dataset card and code |

### Compute budget

The figures below are **our estimates**, scaled from FLOP-based per-unit times: a 1B fine-tune pack takes about 2 GPU-h, a 1B unlearn+eval run about 0.35 h, and a 3–4B run about 0.7 h. The planning rates sit above the floor prices: 4090 $0.42/h, A6000/L40S $0.65/h, A100 80GB $1.10/h. The current cheapest vast.ai listings are about $0.36/h for a 4090, $0.48/h for an A6000 and $0.87–1.04/h for an A100 80GB ([computeprices](https://computeprices.com/providers/vast)). The uncertainty is about 2× either way until the pilot replaces these numbers.

| Item | GPU | GPU-h | Cost |
|---|---|---|---|
| 3 small models (FT pack + ~28 runs + utility evals each) | 4090 | ~48 | ~$20 |
| Qwen3-1.7B headline seeds (16 runs) | 4090 | ~6 | ~$3 |
| 3 mid models (FT pack + ~28 runs + utility evals each) | L40S/A6000 | ~100 | ~$65 |
| Qwen3-4B headline seeds (16 runs) | L40S/A6000 | ~11 | ~$7 |
| Qwen3-8B LoRA scaling point (FT pack + 12 runs + ~6 tuning + evals) | A100 80GB | ~40 | ~$44 |
| Robustness (relearn LoRA, quant evals, probes, steering, RMU sweep) | mixed | ~30 | ~$15 |
| H0 EN-only fine-tunes, retain-language ablation | 4090 | ~6 | ~$3 |
| Debugging, pilots, failed/interrupted jobs, idle (~35%) | — | — | ~$55 |
| Storage + bandwidth | — | — | ~$15 |
| **Total vast.ai** | | | **~$227–235** |
| **Reserve** | | | **~$65** |
| Translation API (outside vast.ai) | — | — | a few dollars |

If money gets tight, cut in this order: the 8B point (saves about $44), then the forget05 split on the mid models, then the Gemma-3-1B arm. Spend the reserve in this order: the Russian TOFU control, the BMLAMA real-fact arm, MamayLM-4B, and extra seeds.

vast.ai has billing traps that a student team can easily fall into. **Storage keeps billing while an instance is stopped**, so destroy instances rather than stopping them. Instances stop when the balance hits zero, and without a saved card the data is scheduled for deletion ([docs.vast.ai](https://docs.vast.ai/documentation/instances/pricing)). Volumes are tied to one physical machine and cannot serve as shared storage ([docs.vast.ai volumes](https://docs.vast.ai/documentation/instances/storage/volumes)). Our working rules follow from this:

* Every checkpoint goes to the HF Hub and every metric to W&B immediately.
* Every job script ends with `vastai destroy instance`.
* Queued sweeps run on interruptible instances, which are 50%+ cheaper ([vast.ai/pricing](https://vast.ai/pricing)).
* Debugging and long fine-tunes run on-demand.
* We filter hosts to reliability ≥0.99, CUDA ≥12.4 and ≥100 Mbps.

### Tooling and repo structure

The stack consists of the following:

* **`open-unlearning`** as the backbone. It replaced the unmaintained TOFU repo and provides 16 methods, Hydra configs, TOFU evaluation, MIA attacks and lm-eval integration ([GitHub](https://github.com/locuslab/open-unlearning)).
* **PEFT** for 8B LoRA. LoRA is not documented in the framework, so expect a small patch.
* **bitsandbytes**, for 8-bit/paged AdamW on 3–4B full fine-tuning and for quantized re-evaluation.
* **lm-evaluation-harness** with the vLLM backend.
* **W&B**, whose free academic Pro licence covers up to 100 seats ([pricing](https://wandb.ai/site/pricing)).
* A **private HF org** for the dataset and checkpoints.

Example commands follow the framework's CLI, e.g. `python src/train.py --config-name=unlearn.yaml experiment=unlearn/tofu/default forget_split=forget10 retain_split=retain90 trainer=NPO`.

```
nlp-semester-project/
  open-unlearning/          # git submodule -> team fork
  configs/                  # Hydra overrides
    data/tofu_uk.yaml, data/tofu_enuk.yaml
    model/qwen3_*.yaml, gemma3_*.yaml
    experiment/xling/{forget_en,forget_uk,forget_both}.yaml
  data_prep/                # glossary, translate.py, qc_backtranslate.py, consistency_check.py
  eda/                      # tokenizer fertility, length stats notebooks
  scripts/
    vast_onstart.sh         # clone, install, HF/W&B login from env vars
    finetune_pack.sh        # full + retain95 + retain90 for one model
    run_grid.py             # (model, method, direction, split, seed) -> job queue, skips finished runs
    eval_utility.sh         # Global-MMLU uk/en, Belebele, FLORES
    robustness/             # quantize_eval.py, relearn.py, steering.py, probes.py, loophole_queries.py
  analysis/                 # pull W&B -> heatmaps, asymmetry CIs, scaling plots
  results/                  # small JSON summaries only
  docker/Dockerfile         # FROM open-unlearning image + peft, vllm, lm-eval
  reports/
```

Runs are named `{model}_{method}_{dir}_{split}_s{seed}`. Each run logs its git SHA and the resolved Hydra config. Tokens live in vast.ai environment variables, never in the repo.

### Splitting the work

Ownership is split along two axes. Each person owns one pipeline component and one model family, and pays for that family's runs from their own $100. Each slice of the budget is therefore self-contained, and each family's results have one accountable owner. We have not verified whether vast.ai lets accounts pool credit, so we keep about $20 per person unspent until week 9 and then reassign it to the highest-priority experiments.

| Person | Pipeline ownership | Model family (compute) | Est. spend |
|---|---|---|---|
| **Oleksandr Stadnik** | S0–S2: EDA, glossary, translation, QC, `tofu-uk` dataset card; human-review coordination | Gemma 3 (1B, 4B) + MamayLM stretch | ~$60 |
| **Vladyslav Shymanovskiy** | S3–S6: fine-tune packs, Qwen3/Gemma configs, `run_grid.py`, unlearning methods and LR tuning | Qwen3 (1.7B, 4B, headline seeds) | ~$75 |
| **Oleksii Lasiichuk** | S7–S8: evaluation suite (judge/NLI, transfer metrics, lm-eval), robustness (quant, relearn, steering, probes), analysis plots | Llama-3.2 (1B, 3B) + Qwen3-8B LoRA | ~$95 |

All three review translations as native speakers, co-write the final report and present together. One weekly sync covers W&B results, the dollars spent per person, and gate decisions.

---

## Conclusion

The literature makes "English-only unlearning does not fully transfer" close to a foregone conclusion, so that result alone is not the contribution. Ours is to say how much, in which direction and why for Ukrainian, a mid-resource Cyrillic language that no one has tested. The direction question is the scientifically live one. Conflicting results on Russian (RU→EN 0.20 vs EN→RU 0.38) against the "English hub" findings mean either outcome of H2 is publishable, and a carefully measured null with bootstrap intervals is informative too. The robustness stage is where the project can add the most new evidence. No prior cross-lingual unlearning paper reports quantization or cross-language relearning per language. If 4-bit reloading or a few Ukrainian relearning examples bring back "forgotten" English facts, then a model that looks clean in one language has only hidden the fact, and the knowledge is still there in both.

The practical risks are mundane: translation inconsistencies in names, Ukrainian knowledge that never really lands during fine-tuning, and forget-quality metrics too coarse to separate directions. Each has a gate in the pipeline (T4 consistency checks, the S4 verification gate, continuous metrics with clustered CIs). The pilot in week 2 matters most for the budget: every hour in this plan is an estimate until one real 1B run calibrates it.
