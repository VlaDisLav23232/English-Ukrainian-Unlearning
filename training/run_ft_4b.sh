#!/usr/bin/env bash
# Qwen3-4B injection (PLAN §4 "4B pair injection"): EN+UK full + retain-only oracle, float32 weights,
# gradient checkpointing. Run on the box after setup.sh.
export PATH=/venv/main/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/open-unlearning
for exp in enuk_full enuk_oracle; do
  name=qwen3-4b_${exp}_fp32
  [ -f saves/finetune/$name/model.safetensors.index.json ] || [ -f saves/finetune/$name/model.safetensors ] && continue
  echo "[$(date -u +%FT%TZ)] start $name" >> /root/logs/ft_queue.log
  python src/train.py --config-name=train.yaml experiment=finetune/tofu_uk/$exp model=Qwen3-4B task_name=$name \
    trainer.args.gradient_checkpointing=true trainer.args.report_to=tensorboard > /root/logs/$name.log 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] end $name exit=$rc" >> /root/logs/ft_queue.log
done
echo "[$(date -u +%FT%TZ)] FT4B DONE" >> /root/logs/ft_queue.log
