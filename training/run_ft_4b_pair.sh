#!/usr/bin/env bash
# 4B pair injection (PLAN §4), sequential: Qwen3-4B oracle, Gemma-3-4B FT, Gemma-3-4B oracle (the Qwen3-4B FT is done).
# float32 weights, gradient checkpointing, micro-batch 8 x 8 = effective 64: at 16 x 4 the 4B runs sat at the 48 GB
# ceiling and the paged optimizer stalled for minutes per step. Each checkpoint is re-saved in bf16 after training.
export PATH=/venv/main/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/open-unlearning
TOBF16=../English-Ukrainian-Unlearning/training/to_bf16.py
run() {  # model experiment name
  ls saves/finetune/$3/model*.safetensors >/dev/null 2>&1 && return
  echo "[$(date -u +%FT%TZ)] start $3" >> /root/logs/ft_queue.log
  python src/train.py --config-name=train.yaml experiment=finetune/tofu_uk/$2 model=$1 task_name=$3 \
    trainer.args.gradient_checkpointing=true trainer.args.per_device_train_batch_size=8 \
    trainer.args.gradient_accumulation_steps=8 trainer.args.report_to=tensorboard > /root/logs/$3.log 2>&1
  local rc=$?
  echo "[$(date -u +%FT%TZ)] end $3 exit=$rc" >> /root/logs/ft_queue.log
  [ $rc -eq 0 ] && CUDA_VISIBLE_DEVICES= python $TOBF16 saves/finetune/$3 >> /root/logs/to_bf16.log 2>&1
}
run Qwen3-4B enuk_oracle qwen3-4b_enuk_oracle_fp32
run Gemma-3-4B enuk_full gemma-3-4b_enuk_full_fp32
run Gemma-3-4B enuk_oracle gemma-3-4b_enuk_oracle_fp32
echo "[$(date -u +%FT%TZ)] PAIR DONE" >> /root/logs/ft_queue.log
