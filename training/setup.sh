#!/usr/bin/env bash
# Set up open-unlearning with the TOFU-UK configs on a fresh GPU box (vast.ai, CUDA image).
# Usage: HF_TOKEN=... WANDB_API_KEY=... bash training/setup.sh [workdir]
set -euo pipefail
OU_COMMIT=838cc3c0917e2778f3d01846b1069cea25281946   # open-unlearning main, 2026-11-11
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${1:-$HOME/open-unlearning}"

# Vast images keep the login-shell Python in /venv/main; install there, also from non-login shells.
if [ -x /venv/main/bin/python ]; then export PATH=/venv/main/bin:$PATH; fi

if [ ! -d "$WORK" ]; then
  git clone https://github.com/locuslab/open-unlearning.git "$WORK"
fi
git -C "$WORK" fetch -q origin && git -C "$WORK" checkout -q "$OU_COMMIT"

cd "$WORK"
python -m pip install -q -e ".[lm-eval]"
python -m pip install -q pyyaml torchvision==0.24.1  # must match torch 2.9.1
cp -R "$HERE/configs/." "$WORK/configs/"

python - <<'PY'
import os
from huggingface_hub import whoami
if os.getenv("HF_TOKEN"):
    print("HF user:", whoami()["name"])
else:
    print("WARNING: HF_TOKEN is not set. TOFU-UK is private, so export it before training.")
PY
echo "open-unlearning ready at $WORK (commit ${OU_COMMIT:0:7}) with TOFU-UK configs"
