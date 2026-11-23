#!/usr/bin/env bash
# Set up open-unlearning with the TOFU-UK configs on a fresh GPU box (vast.ai, CUDA image).
# Usage: HF_TOKEN=... WANDB_API_KEY=... bash training/setup.sh [workdir]
set -euo pipefail
OU_COMMIT=838cc3c0917e2778f3d01846b1069cea25281946   # open-unlearning main, 2026-11-11
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$HOME/open-unlearning}"

if [ ! -d "$WORK" ]; then
  git clone https://github.com/locuslab/open-unlearning.git "$WORK"
fi
git -C "$WORK" fetch -q origin && git -C "$WORK" checkout -q "$OU_COMMIT"

cd "$WORK"
pip install -q -e ".[lm-eval]"
pip install -q --no-build-isolation flash-attn || echo "flash-attn did not install: add model.model_args.attn_implementation=sdpa to every run"
pip install -q pyyaml
cp -R "$HERE/configs/." "$WORK/configs/"

python - <<'PY'
import os
from huggingface_hub import whoami
assert os.getenv("HF_TOKEN"), "HF_TOKEN is not set: TOFU-UK is private"
print("HF user:", whoami()["name"])
PY
echo "open-unlearning ready at $WORK (commit ${OU_COMMIT:0:7}) with TOFU-UK configs"
