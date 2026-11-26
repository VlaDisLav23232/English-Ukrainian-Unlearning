#!/usr/bin/env bash
# Wait (up to 8 h) until the HF token can read the gated google/gemma-3-4b-it, then build the text-only base on CPU
# (training/gemma_text_only.py) while the GPU queue trains Qwen3-4B.
export PATH=/venv/main/bin:$PATH
cd /root/open-unlearning
LOG=/root/logs/queue.log
OUT=saves/base/gemma-3-4b-it-text
[ -f $OUT/config.json ] && exit 0
for i in $(seq 1 96); do
  python -c "from huggingface_hub import hf_hub_download; hf_hub_download('google/gemma-3-4b-it', 'config.json')" \
    >/dev/null 2>&1 && break
  [ $i -eq 1 ] && echo "[$(date -u +%FT%TZ)] gemma prep: waiting for gated access" >> $LOG
  sleep 300
done
echo "[$(date -u +%FT%TZ)] gemma prep: converting" >> $LOG
CUDA_VISIBLE_DEVICES= python ../English-Ukrainian-Unlearning/training/gemma_text_only.py --out $OUT \
  > /root/logs/gemma_prep.log 2>&1
echo "[$(date -u +%FT%TZ)] gemma prep exit=$?" >> $LOG
