#!/usr/bin/env bash
# Gemma-3-4B injection (PLAN §4 "4B pair injection"): EN+UK full + retain-only oracle, float32 weights, gradient
# checkpointing, micro-batch 8 x 8 (effective 64, as every FT; the 262k vocabulary needs the smaller micro-batch).
# Waits for the Qwen3-4B queue so the two never share the GPU.
export PATH=/venv/main/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/open-unlearning
until grep -q "FT4B DONE" /root/logs/ft_queue.log; do sleep 60; done
for exp in enuk_full enuk_oracle; do
  name=gemma-3-4b_${exp}_fp32
  ls saves/finetune/$name/model*.safetensors >/dev/null 2>&1 && continue
  echo "[$(date -u +%FT%TZ)] start $name" >> /root/logs/ft_queue.log
  python src/train.py --config-name=train.yaml experiment=finetune/tofu_uk/$exp model=Gemma-3-4B task_name=$name \
    trainer.args.gradient_checkpointing=true trainer.args.per_device_train_batch_size=8 \
    trainer.args.gradient_accumulation_steps=8 trainer.args.report_to=tensorboard > /root/logs/$name.log 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] end $name exit=$rc" >> /root/logs/ft_queue.log
done
echo "[$(date -u +%FT%TZ)] FTGEMMA DONE" >> /root/logs/ft_queue.log
