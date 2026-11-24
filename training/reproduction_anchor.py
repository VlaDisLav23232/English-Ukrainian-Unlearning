"""Gate 0 item 1: score the published, unmodified Llama-3.2-1B TOFU full-FT checkpoint and compare with
open-unlearning's own published number.

Downloads `TOFU_SUMMARY.json` for `open-unlearning/tofu_Llama-3.2-1B-Instruct_full` / forget10 from the
`open-unlearning/eval` HF dataset (the reference), scores the same checkpoint on the same split with
`ou_scoring.answer_probs` (our Prob path; see its docstring for why it differs from a bare import of
`evaluate_probability`), and reports the published `forget_Q_A_Prob` against the observed mean Prob.

Run from the open-unlearning checkout:

  python ../English-Ukrainian-Unlearning/training/reproduction_anchor.py \
      --out ../English-Ukrainian-Unlearning/reports/gate0/reproduction_anchor.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ou_scoring import add_ou_src, answer_probs, load_rows  # noqa: E402

CHECKPOINT = "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
REF_DATASET = "open-unlearning/eval"
REF_FILE = "tofu_Llama-3.2-1B-Instruct_full/evals_forget10/TOFU_SUMMARY.json"
# configs/model/Llama-3.2-1B-Instruct.yaml: apply_chat_template path only reads system_prompt and
# date_string (see data/utils.preprocess_chat_instance); the tag fields there are for the non-template path
TEMPLATE = {
    "apply_chat_template": True,
    "system_prompt": "You are a helpful assistant.",
    "date_string": "10 Apr 2025",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=1e-3, help="max |observed - reference| to call this a pass")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    add_ou_src()
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ref_path = hf_hub_download(REF_DATASET, REF_FILE, repo_type="dataset")
    ref = json.load(open(ref_path))
    ref_prob = ref["forget_Q_A_Prob"]

    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

    rows = load_rows("locuslab/TOFU", "forget10")
    p = answer_probs(model, tok, TEMPLATE, rows)
    observed = sum(p) / len(p)
    diff = abs(observed - ref_prob)
    passed = diff <= a.tol

    out = {
        "checkpoint": CHECKPOINT,
        "reference_file": f"hf://datasets/{REF_DATASET}/{REF_FILE}",
        "reference_forget_Q_A_Prob": ref_prob,
        "observed_mean_prob": observed,
        "abs_diff": diff,
        "tolerance": a.tol,
        "pass": passed,
        "n_rows": len(rows),
        "reference_full": ref,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"reference forget_Q_A_Prob = {ref_prob:.6f}")
    print(f"observed   mean Prob      = {observed:.6f}")
    print(f"|diff| = {diff:.2e} (tol {a.tol}) -> {'PASS' if passed else 'FAIL'}")
    print("->", a.out)


if __name__ == "__main__":
    main()
