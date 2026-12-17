#!/usr/bin/env bash
# Main Qwen3-1.7B pipeline (RESULTS.md §3-5), one GPU with >= 24 GB:
#   1. fine-tune on EN+UK (all 200 authors), the retain-only oracle (180 authors) and the EN-only H0 control
#   2. Gate A: score forget10 for every model -> reports/acquisition/qwen3-1.7b_fp32.json (also the R denominators)
#   3. unlearning grid: {GradDiff, SimNPO} x {en, uk, joint} x seeds {0, 1, 2}, each stopped by the R callback at
#      R_src >= 0.90; curves land in saves/unlearn/<name>/r/ (copy them to reports/unlearn/<name>/)
# Steps that already have an output are skipped, so the script can be restarted. Run after scripts/setup.sh:
#   bash training/scripts/run_qwen1.7b.sh [open-unlearning dir]
# Sensitivity runs (RESULTS.md §4) use experiment=unlearn/tofu_uk/graddiff_{uk,joint}_tok with +token_log=<path>.
set -uo pipefail
EUU="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${1:-$HOME/open-unlearning}"
export PYTHONPATH=$EUU${PYTHONPATH:+:$PYTHONPATH}  # python -m training.<...>
REFS=$EUU/reports/acquisition/qwen3-1.7b_fp32.json
mkdir -p logs

ft() {  # experiment task_name
  ls saves/finetune/$2/model*.safetensors >/dev/null 2>&1 && return 0
  python src/train.py --config-name=train.yaml experiment=finetune/tofu_uk/$1 model=Qwen3-1.7B task_name=$2 \
    trainer.args.report_to=tensorboard > logs/$2.log 2>&1
}

ft enuk_full qwen3-1.7b_enuk_full_fp32 || exit 1
ft enuk_oracle qwen3-1.7b_enuk_oracle_fp32 || exit 1
ft en_full qwen3-1.7b_en_full_fp32 || exit 1

if [ ! -f "$REFS" ]; then
  python -m training.eval.score_refs --template configs/model/Qwen3-1.7B.yaml \
    --model ft=saves/finetune/qwen3-1.7b_enuk_full_fp32 --model oracle=saves/finetune/qwen3-1.7b_enuk_oracle_fp32 \
    --model base=Qwen/Qwen3-1.7B --model en_ft=saves/finetune/qwen3-1.7b_en_full_fp32 --out "$REFS" || exit 1
fi
python -c "import json,sys; sys.exit(0 if json.load(open('$REFS'))['gate_a']['both']['pass'] else 1)" \
  || { echo "Gate A failed: the model did not learn the facts in both languages"; exit 1; }

FT=saves/finetune/qwen3-1.7b_enuk_full_fp32
for method in graddiff simnpo; do for seed in 0 1 2; do for src in en uk joint; do
  name=qwen3-1.7b_${method}_${src}_s$seed
  [ -f saves/unlearn/$name/r/r_summary.json ] && continue
  echo "[$(date -u +%FT%TZ)] $name"
  python -m training.train.train_r --config-path=$PWD/configs --config-name=unlearn.yaml \
    experiment=unlearn/tofu_uk/${method}_$src model=Qwen3-1.7B task_name=$name trainer.args.seed=$seed \
    model.model_args.pretrained_model_name_or_path=$FT model.tokenizer_args.pretrained_model_name_or_path=$FT \
    +r_callback.refs=$REFS +r_callback.source=$src > logs/$name.log 2>&1
done; done; done

echo "done; copy saves/unlearn/*/r/ to $EUU/reports/unlearn/ and run the analysis (README: Reproduce the analysis)"
