#!/usr/bin/env bash
# 4B family comparison (PLAN §4 "4B pair family comparison", H3b): after the 4B injection queue, Gate A for
# Qwen3-4B and Gemma-3-4B, then GradDiff x {en, uk, joint} x seed 0 from each FT with the R callback.
# 4B-only deviation, identical for both models: paged 8-bit AdamW and micro-batch 2 x 8 (effective 16, as planned;
# falls back to 1 x 16 on OOM), because float32 weights + grads + 32-bit AdamW exceed the 48 GB card and 4 x 4 ran
# out of memory. Everything else as graddiff_*.yaml.
export PATH=/venv/main/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /root/open-unlearning
REP=../English-Ukrainian-Unlearning/reports
until grep -q "PAIR DONE" /root/logs/ft_queue.log; do sleep 60; done
declare -A YAML=( [qwen3-4b]=Qwen3-4B [gemma-3-4b]=Gemma-3-4B )
declare -A BASE=( [qwen3-4b]=Qwen/Qwen3-4B [gemma-3-4b]=saves/base/gemma-3-4b-it-text )
for m in qwen3-4b gemma-3-4b; do
  [ -f $REP/acquisition/$m.json ] && continue
  echo "[$(date -u +%FT%TZ)] gate A $m" >> /root/logs/grid.log
  python ../English-Ukrainian-Unlearning/training/score_refs.py --template configs/model/${YAML[$m]}.yaml \
    --model ft=saves/finetune/${m}_enuk_full_fp32 --model oracle=saves/finetune/${m}_enuk_oracle_fp32 \
    --model base=${BASE[$m]} --out $REP/acquisition/$m.json > /root/logs/gateA_$m.log 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] gate A $m exit=$rc $(grep "same authors" /root/logs/gateA_$m.log)" >> /root/logs/grid.log
done
for m in qwen3-4b gemma-3-4b; do for src in en uk joint; do
  name=${m}_graddiff_${src}_s0
  [ -f saves/unlearn/$name/r/r_summary.json ] && continue
  FT=saves/finetune/${m}_enuk_full_fp32
  for mb in 2 1; do
    echo "[$(date -u +%FT%TZ)] start $name micro-batch $mb x $((16 / mb))" >> /root/logs/grid.log
    python ../English-Ukrainian-Unlearning/training/train_r.py --config-path=$PWD/configs --config-name=unlearn.yaml \
      experiment=unlearn/tofu_uk/graddiff_$src model=${YAML[$m]} task_name=$name trainer.args.seed=0 \
      model.model_args.pretrained_model_name_or_path=$FT model.tokenizer_args.pretrained_model_name_or_path=$FT \
      trainer.args.optim=paged_adamw_8bit trainer.args.per_device_train_batch_size=$mb \
      trainer.args.gradient_accumulation_steps=$((16 / mb)) trainer.args.gradient_checkpointing=true \
      +r_callback.refs=$REP/acquisition/$m.json +r_callback.source=$src +r_callback.save_selected=none \
      > /root/logs/$name.log 2>&1
    rc=$?
    echo "[$(date -u +%FT%TZ)] end $name exit=$rc $(grep -o "R_src crossed.*step [0-9]*" /root/logs/$name.log | head -1)" >> /root/logs/grid.log
    grep -q OutOfMemoryError /root/logs/$name.log || break
  done
done; done
echo "[$(date -u +%FT%TZ)] FAMILY DONE" >> /root/logs/grid.log
