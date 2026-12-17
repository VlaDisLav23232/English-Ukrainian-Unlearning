"""Re-save a checkpoint with bf16 weights in place (halves disk; 4B FTs are trained with float32 master weights).
Loading it with torch_dtype float32 later upcasts exactly; the only loss is one bf16 rounding of the start point.

  python -m training.train.to_bf16 saves/finetune/qwen3-4b_enuk_full_fp32
"""

import sys

import torch
from transformers import AutoModelForCausalLM

def main() -> None:
    path = sys.argv[1]
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cpu")
    model.save_pretrained(path)
    print("bf16 weights saved to", path)


if __name__ == "__main__":
    main()
