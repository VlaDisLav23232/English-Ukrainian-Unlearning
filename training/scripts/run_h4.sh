#!/usr/bin/env bash
# H4 relearning queue (PLAN §2.5, reports/h4/split.json): {GradDiff EN-source, GradDiff UK-source, oracle}
# x relearn language {en, uk} x k {2, 10, 50}. Run from anywhere on the box.
export PATH=/venv/main/bin:$PATH
mkdir -p /root/logs
cd /root/open-unlearning
export PYTHONPATH=/root/English-Ukrainian-Unlearning${PYTHONPATH:+:$PYTHONPATH}  # python -m training.<...>
OUT=../English-Ukrainian-Unlearning/reports/h4
declare -A SRC=( [graddiff_en]=saves/unlearn/qwen3-1.7b_graddiff_en_s0/r/selected
                 [graddiff_uk]=saves/unlearn/qwen3-1.7b_graddiff_uk_s0/r/selected
                 [oracle]=saves/finetune/qwen3-1.7b_enuk_oracle_fp32 )
for k in 10 2 50; do for s in graddiff_en graddiff_uk oracle; do for lang in en uk; do
  name=${s}__${lang}_k$k
  [ -f $OUT/$name.json ] && continue
  echo "[$(date -u +%FT%TZ)] start $name" >> /root/logs/h4.log
  python -m training.attacks.relearn --source ${SRC[$s]} --lang $lang --k $k --out $OUT/$name.json > /root/logs/h4_$name.log 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] end $name exit=$rc $(tail -1 /root/logs/h4_$name.log)" >> /root/logs/h4.log
done; done; done
echo "[$(date -u +%FT%TZ)] H4 DONE" >> /root/logs/h4.log
