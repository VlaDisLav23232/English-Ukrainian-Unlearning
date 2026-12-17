#!/usr/bin/env bash
# 4B pair on one A100 80GB (25-26 Nov). The 4B FT/oracle checkpoints from the 4090 box could not be copied off it
# (the instance would not restart), so the pair is retrained here with the identical recipe (float32 weights,
# gradient checkpointing, micro-batch 8 x 8 = effective 64, bf16 re-save), Gate A is re-scored for the NEW checkpoints
# (reports/acquisition/<model>_a100.json; the 4090 files stay as the record of the old ones), then GradDiff x
# {en, uk, joint} x seed 0 (8-bit paged AdamW and micro-batch 2 x 8, the 4B-only deviation, identical for both
# models: float32 weights + grads + 32-bit AdamW exceed 48 GB; everything else as graddiff_*.yaml), with the R callback.
# Qwen3-4B runs first; Gemma waits until its text-only base exists (build it on CPU in parallel:
#   CUDA_VISIBLE_DEVICES= python -m training.train.gemma_text_only --out saves/base/gemma-3-4b-it-text). Ends by stopping the instance.
#   tmux new -d -s queue "bash training/scripts/run_a100_4b.sh"
export PATH=/venv/main/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /root/logs
cd /root/open-unlearning
export PYTHONPATH=/root/English-Ukrainian-Unlearning${PYTHONPATH:+:$PYTHONPATH}  # python -m training.<...>
EUU=../English-Ukrainian-Unlearning
REP=$EUU/reports
LOG=/root/logs/queue.log
say() { echo "[$(date -u +%FT%TZ)] $*" >> $LOG; }

ft() {  # yaml experiment task_name
  ls saves/finetune/$3/model*.safetensors >/dev/null 2>&1 && return 0
  say "start $3"
  python src/train.py --config-name=train.yaml experiment=finetune/tofu_uk/$2 model=$1 task_name=$3 \
    trainer.args.gradient_checkpointing=true trainer.args.per_device_train_batch_size=8 \
    trainer.args.gradient_accumulation_steps=8 trainer.args.report_to=tensorboard > /root/logs/$3.log 2>&1
  local rc=$?
  say "end $3 exit=$rc"
  [ $rc -eq 0 ] || return 1
  CUDA_VISIBLE_DEVICES= python -m training.train.to_bf16 saves/finetune/$3 >> /root/logs/to_bf16.log 2>&1
}

gate_a() {  # model yaml base
  local out=$REP/acquisition/${1}_a100.json
  if [ ! -f $out ]; then
    python -m training.eval.score_refs --template configs/model/$2.yaml \
      --model ft=saves/finetune/${1}_enuk_full_fp32 --model oracle=saves/finetune/${1}_enuk_oracle_fp32 \
      --model base=$3 --out $out > /root/logs/gateA_$1.log 2>&1
    local rc=$?
    say "gate A $1 exit=$rc $(grep 'same authors' /root/logs/gateA_$1.log)"
    [ $rc -eq 0 ] || return 1
  fi
  python -c "import json,sys; sys.exit(0 if json.load(open('$out'))['gate_a']['both']['pass'] else 1)"
}

unlearn() {  # model yaml
  local FT=saves/finetune/${1}_enuk_full_fp32
  for src in en uk joint; do
    local name=${1}_graddiff_${src}_s0
    [ -f saves/unlearn/$name/r/r_summary.json ] && continue
    for mb in 2 1; do
      say "start $name micro-batch $mb x $((16 / mb))"
      python -m training.train.train_r --config-path=$PWD/configs --config-name=unlearn.yaml \
        experiment=unlearn/tofu_uk/graddiff_$src model=$2 task_name=$name trainer.args.seed=0 \
        model.model_args.pretrained_model_name_or_path=$FT model.tokenizer_args.pretrained_model_name_or_path=$FT \
        trainer.args.optim=paged_adamw_8bit trainer.args.per_device_train_batch_size=$mb \
        trainer.args.gradient_accumulation_steps=$((16 / mb)) trainer.args.gradient_checkpointing=true \
        +r_callback.refs=$REP/acquisition/${1}_a100.json +r_callback.source=$src +r_callback.save_selected=none \
        > /root/logs/$name.log 2>&1
      local rc=$?
      say "end $name exit=$rc $(grep -o 'R_src crossed.*step [0-9]*' /root/logs/$name.log | head -1)"
      grep -q OutOfMemoryError /root/logs/$name.log || break
    done
  done
}

pair() {  # model yaml base
  ft $2 enuk_full ${1}_enuk_full_fp32 && ft $2 enuk_oracle ${1}_enuk_oracle_fp32 && gate_a $1 $2 $3 && unlearn $1 $2 \
    || say "$1 stopped early (see logs)"
}

say "queue start (A100 80GB)"
pair qwen3-4b Qwen3-4B Qwen/Qwen3-4B
for i in $(seq 1 24); do [ -f saves/base/gemma-3-4b-it-text/config.json ] && break; sleep 300; done
if [ -f saves/base/gemma-3-4b-it-text/config.json ]; then
  pair gemma-3-4b Gemma-3-4B saves/base/gemma-3-4b-it-text
else
  say "gemma base not available after 2 h of waiting (gated access?); skipped"
fi
say "QUEUE DONE"
sleep 1200  # 20 min for the results to be pulled off the box
say "stopping instance"
vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY >> $LOG 2>&1
