"""Train the two Qwen3-1.7B checkpoints for demo.py on Modal (A100 80 GB) and run the demo there.

Same recipe as the main grid: fine-tune on English + Ukrainian, then GradDiff on English, seed 0.
Only the optimizer mode differs: the paged AdamW variants hang on Modal, so the non-paged ones are used.

  hf download vibers-union/tofu-uk --repo-type dataset --local-dir data/cache/tofu-uk
  modal run training/demo/modal_demo.py::smoke            # 3 fine-tuning steps, checks the setup
  modal run --detach training/demo/modal_demo.py::train   # full run, stops after 75 minutes at the latest
  modal run training/demo/modal_demo.py::show             # only the demo; add --pause 12 for recording
  modal run training/demo/modal_demo.py::check            # gen_check.py: answers to all 400 questions
  modal volume get enuk-demo <folder> <local path>   # download the checkpoints

Weights are kept in the Modal volume "enuk-demo". The GPU is billed only while a function runs.
"""

import os
import subprocess
from pathlib import Path

import modal

PKG = Path(__file__).resolve().parents[1]  # training/
ROOT = PKG.parent  # repository root
OU, REPO, DATA = "/root/open-unlearning", "/root/repo", "/root/tofu-uk"
FT = "saves/finetune/demo_enuk_full"
UNLEARNED = "saves/unlearn/demo_graddiff_en/r/selected"

app = modal.App("enuk-demo")
volume = modal.Volume.from_name("enuk-demo", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").apt_install("git")
if modal.is_local():
    image = (
        image.add_local_file(PKG / "scripts/setup.sh", f"{REPO}/training/scripts/setup.sh", copy=True)
        .add_local_dir(PKG / "patches", f"{REPO}/training/patches", copy=True)
        .add_local_dir(PKG / "configs", f"{REPO}/training/configs", copy=True)
        # the dataset is private, so read the uploaded copy instead of sending a token
        .run_commands(
            f"bash {REPO}/training/scripts/setup.sh {OU}",
            "pip install transformers==5.5.4",
            f"grep -rl vibers-union/tofu-uk {OU}/configs | xargs sed -i "
            f"-e 's#hf://datasets/vibers-union/tofu-uk#{DATA}#' -e 's#vibers-union/tofu-uk#{DATA}#'",
        )
        # open-unlearning imports deepspeed (not used here), which only needs nvcc to report a CUDA version
        .run_commands(
            "mkdir -p /usr/local/cuda/bin",
            "printf '#!/bin/sh\\necho Cuda compilation tools, release 12.8, V12.8.0\\n' > /usr/local/cuda/bin/nvcc",
            "chmod +x /usr/local/cuda/bin/nvcc && /usr/local/cuda/bin/nvcc -V",
        )
        .env({"CUDA_HOME": "/usr/local/cuda"})
        .add_local_dir(PKG, f"{REPO}/training", ignore=["**/__pycache__", "configs", "patches", "scripts"])
        .add_local_file(ROOT / "reports/acquisition/qwen3-1.7b_fp32.json", f"{REPO}/refs.json")
        .add_local_dir(ROOT / "data/cache/tofu-uk", DATA)
    )
gpu_job = dict(image=image, gpu="A100-80GB", cpu=4, memory=32768, volumes={f"{OU}/saves": volume})


def run(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=OU, check=True, env={**os.environ, "OU_ROOT": OU, "TOFU_UK": DATA, "PYTHONPATH": REPO, "PYTHONUNBUFFERED": "1"})


def finetune(name, *extra):
    run("python", "src/train.py", "--config-name=train.yaml", "experiment=finetune/tofu_uk/enuk_full",
        "model=Qwen3-1.7B", f"task_name={name}", "trainer.args.report_to=tensorboard",
        "trainer.args.optim=adamw_bnb_8bit", *extra)


@app.function(**gpu_job, timeout=5 * 60)
def smoke():
    run("python", "-c", "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())")
    finetune("smoke", "+trainer.args.max_steps=3", "trainer.args.logging_steps=1")
    subprocess.run(["rm", "-rf", f"{OU}/saves/finetune/smoke"], check=True)


@app.function(**gpu_job, timeout=75 * 60)
def train():
    if not Path(OU, FT, "model.safetensors").exists():
        finetune("demo_enuk_full")
        volume.commit()
    if not Path(OU, UNLEARNED, "model.safetensors").exists():
        run("python", "-m", "training.train.train_r", f"--config-path={OU}/configs", "--config-name=unlearn.yaml",
            "experiment=unlearn/tofu_uk/graddiff_en", "model=Qwen3-1.7B", "task_name=demo_graddiff_en",
            "trainer.args.seed=0", "trainer.args.optim=adamw_torch", f"model.model_args.pretrained_model_name_or_path={FT}",
            f"model.tokenizer_args.pretrained_model_name_or_path={FT}", f"+r_callback.refs={REPO}/refs.json",
            "+r_callback.source=en", "+r_callback.save_selected=bf16")
        volume.commit()
    run("python", "-m", "training.demo.demo", "--before", FT, "--after", UNLEARNED)


@app.function(**gpu_job, timeout=10 * 60)
def show(pause: float = 0):
    run("python", "-m", "training.demo.demo", "--before", FT, "--after", UNLEARNED, "--pause", str(pause))


@app.function(**gpu_job, timeout=15 * 60)
def check():
    run("python", "-m", "training.demo.gen_check", "--before", FT, "--after", UNLEARNED, "--out", "saves/gen_check.json")
