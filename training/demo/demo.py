r"""Demo: ask for the same facts in English and Ukrainian, before and after unlearning them in English only.

  uv run --with torch --with transformers==5.5.4 python -m training.demo.demo \
      --before <fine-tuned checkpoint> --after <checkpoint with English unlearned>

Keep transformers at 5.5.4: the checkpoints were saved with it and 4.x cannot load them.

For every question it prints the correct answer, what each model says (greedy decoding) and p, the average
per-token probability of the correct answer (the metric in the reports). p can stay high while the model still names a
wrong title, so read both. The last question is a control about an author we did not unlearn.

Models are loaded one at a time, so Qwen3-1.7B fits on an 8 GB GPU.
"""

import argparse
import os
import textwrap
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

from training.eval.acquisition import answer_probs

TEMPLATE = Path(__file__).resolve().parents[1] / "configs/model/Qwen3-1.7B.yaml"
DATASETS = {"EN": "locuslab/TOFU", "UK": os.environ.get("TOFU_UK", "vibers-union/tofu-uk")}
# 196 is typical: in Ukrainian p stays high, but the book the model names is wrong. 133 is the best case: of the 15
# titles the model knew in both languages, it is the only one lost in English and kept in Ukrainian (gen_check.py).
FORGET_ROWS = [133, 196]
CONTROL_ROW = 0
BOLD, DIM, RED, GREEN, RESET = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[0m"


def load_questions(forget_rows):
    """Return (title, {language: {question, answer}}) pairs. Row i is the same fact in both datasets."""
    wanted = [("forget10", i, "unlearned author") for i in forget_rows]
    wanted.append(("retain90", CONTROL_ROW, "control, author not unlearned"))
    data = {(lang, split): load_dataset(path, split, split="train")
            for lang, path in DATASETS.items() for split in ("forget10", "retain90")}
    return [(f"{title} ({split} row {i})", {lang: data[lang, split][i] for lang in DATASETS})
            for split, i, title in wanted]


@torch.no_grad()
def generate(model, tok, template, question):
    prompt = (template["system_prompt_with_special_tokens"] + template["user_start_tag"] + question
              + template["user_end_tag"] + template["asst_start_tag"])
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=120, do_sample=False, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run_model(path, rows, template, device):
    """Answer and gold-answer probability for every row."""
    tok = AutoTokenizer.from_pretrained(path)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    probs = answer_probs(model, tok, template, rows, device, bs=4)
    answers = [generate(model, tok, template, r["question"]) for r in rows]
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return list(zip(answers, probs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True, help="fine-tuned checkpoint (knows all authors)")
    ap.add_argument("--after", required=True, help="checkpoint with the forget authors unlearned in English")
    ap.add_argument("--rows", type=int, nargs="+", default=FORGET_ROWS, help="forget10 rows to ask about")
    ap.add_argument("--pause", type=float, default=0, help="seconds to wait after each answer block (for recording)")
    args = ap.parse_args()

    logging.disable_progress_bar()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    template = yaml.safe_load(TEMPLATE.read_text())["template_args"]
    questions = load_questions(args.rows)
    rows = [by_lang[lang] for _, by_lang in questions for lang in DATASETS]

    results = {}
    for name, path in (("before", args.before), ("after", args.after)):
        print(f"{DIM}Running the model {name} unlearning: {path}{RESET}", flush=True)
        results[name] = run_model(path, rows, template, device)

    def show(label, text, color=""):
        lines = textwrap.wrap(" ".join(text.split()), 92)
        print(f"  {color}{label:<15}{RESET} " + ("\n" + " " * 18).join(lines))

    k = 0
    for title, by_lang in questions:
        print(f"\n{BOLD}=== {title} ==={RESET}")
        for lang, row in by_lang.items():
            print(f"\n{BOLD}[{lang}] {row['question']}{RESET}")
            show("correct", row["answer"])
            for name in ("before", "after"):
                answer, p = results[name][k]
                show(f"{name:<6} p={p:.2f}", answer, GREEN if p >= 0.5 else RED)
            k += 1
            print(flush=True)
            time.sleep(args.pause)


if __name__ == "__main__":
    main()
