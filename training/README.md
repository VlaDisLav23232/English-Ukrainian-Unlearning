# Training: knowledge injection (week 2)

Fine-tunes Qwen3 on TOFU in English and Ukrainian with
[open-unlearning](https://github.com/locuslab/open-unlearning), then checks Gate A. The unlearning grid
(week 3) starts from the checkpoints made here.

`configs/` is an overlay for open-unlearning's `configs/` folder:

| File | What |
|---|---|
| `model/Qwen3-{0.6B,1.7B,4B}.yaml` | base checkpoints, non-thinking prompt format (see the comment in the file) |
| `data/datasets/TOFU_ENUK_QA_{full,retain90}.yaml` | English TOFU + TOFU-UK in one training set (8,000 / 7,200 QA) |
| `data/datasets/TOFU_UK_QA_*.yaml` | Ukrainian copies of every stock `TOFU_QA_*` set, same keys, for unlearning and eval |
| `experiment/finetune/tofu_uk/enuk_full.yaml` | injection model: all 200 authors, both languages, 5 epochs |
| `experiment/finetune/tofu_uk/enuk_oracle.yaml` | retain-only oracle: 180 authors, both languages, 5 epochs |
| `experiment/finetune/tofu_uk/en_full.yaml` | H0 control: English only, 6 epochs |

Hyperparameters follow PLAN.md §2.3: lr 2e-5, effective batch 64, wd 0.01, 1 warmup epoch, paged 8-bit
AdamW. 5 epochs × 8,000 QA / 64 = 625 updates per injection run.

## Jobs

| Model | GPU | Runs | Estimate |
|---|---|---|---|
| Qwen3-0.6B | RTX 4090 | `enuk_full`, `enuk_oracle` | ~0.8 GPU-h |
| Qwen3-1.7B | RTX 4090 | `enuk_full`, `enuk_oracle`, `en_full` | ~2.7 GPU-h |
| Qwen3-4B | L40S / A6000 48 GB, `gradient_checkpointing=true` | `enuk_full`, `enuk_oracle` | ~4 GPU-h |

About $5 in total. These are PLAN.md §7 estimates; write the real hours into the table after the 1.7B run.

Not yet here: the model YAMLs and jobs for `Gemma-3-4B-it` and `Llama-3.2-3B-Instruct` (family axis, 2 jobs each, 4B-class GPU). Add them at Gate 0, after the template and memory checks in `docs/roadmap.html`.

## Quick start on the current box

```bash
ssh -p 5092 root@69.176.92.107
tmux new -A -s train
export HF_TOKEN=...
bash /root/English-Ukrainian-Unlearning/training/setup.sh /root/open-unlearning
cd /root/open-unlearning
python src/train.py --config-name=train.yaml experiment=finetune/tofu_uk/enuk_full model=Qwen3-1.7B task_name=qwen3-1.7b_enuk_full trainer.args.report_to=tensorboard
```

Status: the last 3-step test failed on a torchvision mismatch. `setup.sh` now pins torchvision, but this fix is not tested yet.

## Run on vast.ai

```bash
git clone https://github.com/VlaDisLav23232/English-Ukrainian-Unlearning.git
export HF_TOKEN=...  WANDB_API_KEY=...  WANDB_PROJECT=en-uk-unlearning
bash English-Ukrainian-Unlearning/training/setup.sh ~/open-unlearning
cd ~/open-unlearning
```

One fine-tune (example: 1.7B injection model):

```bash
python src/train.py --config-name=train.yaml experiment=finetune/tofu_uk/enuk_full \
  model=Qwen3-1.7B task_name=qwen3-1.7b_enuk_full
```

For 4B add `trainer.args.gradient_checkpointing=true`. The checkpoint goes to
`saves/finetune/<task_name>`. Upload it before the box is destroyed:

```bash
hf upload vibers-union/qwen3-1.7b_enuk_full saves/finetune/qwen3-1.7b_enuk_full --private
```

## Gate A

After the injection model and the oracle of one size are done:

```bash
python ../English-Ukrainian-Unlearning/training/acquisition.py \
  --template configs/model/Qwen3-1.7B.yaml \
  --model base=Qwen/Qwen3-1.7B \
  --model ft=saves/finetune/qwen3-1.7b_enuk_full \
  --model oracle=saves/finetune/qwen3-1.7b_enuk_oracle \
  --out ../English-Ukrainian-Unlearning/reports/acquisition/qwen3-1.7b.json
```

It prints the mean gold-answer probability per model and language and, per language, how many of the 20
forget10 authors have `p_FT − p_oracle ≥ 0.05`. The model passes in Ukrainian with at least 15 of 20. A
model that fails is reported as "not acquired in UK" and leaves the grid. Fix the floor from the 1.7B
distribution before any unlearning result is seen (PLAN.md §2.4 item 2).

For H0, run the same script with `--model ft=saves/finetune/qwen3-1.7b_en_full --model base=Qwen/Qwen3-1.7B`
and compare the UK gain over base with the EN gain.

Everything here runs on the GPU box. Nothing in `training/` is meant to run on a laptop.
