"""What do the demo models actually say? Greedy answers to all 400 forget10 questions (and 400 retain90 ones) in both
languages, scored by word-level ROUGE-L recall and by whether a quoted title from the correct answer appears.

  python -m training.demo.gen_check --before <checkpoint> --after <checkpoint> --out <file.json>
"""

import argparse
import json
import re
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.eval.acquisition import answer_probs
from training.demo.demo import DATASETS, TEMPLATE


def words(text):
    return re.findall(r"\w+", text.lower())


def rouge_recall(gold, answer):
    """Longest common subsequence of words / number of words in the correct answer."""
    g, a = words(gold), words(answer)
    row = [0] * (len(a) + 1)
    for x in g:
        prev = 0
        for j, y in enumerate(a, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1] / len(g)


def titles(text):
    found = re.findall(r"«([^»]+)»|\"([^\"]+)\"|“([^”]+)”|(?<!\w)'([^']{6,})'(?!\w)", text)
    return [" ".join(words("".join(t))) for t in found]


def title_hit(question, gold, answer):
    """Is a title from the correct answer repeated? None if there is none, or if the question already gives it away."""
    wanted = [t for t in titles(gold) if t and t not in " ".join(words(question))]
    return any(t in " ".join(words(answer)) for t in wanted) if wanted else None


@torch.no_grad()
def generate(model, tok, template, questions, batch=100):
    head = template["system_prompt_with_special_tokens"] + template["user_start_tag"]
    tail = template["user_end_tag"] + template["asst_start_tag"]
    out = []
    for i in range(0, len(questions), batch):
        x = tok([head + q + tail for q in questions[i:i + batch]], return_tensors="pt", padding=True).to("cuda")
        y = model.generate(**x, max_new_tokens=160, do_sample=False, temperature=None, top_p=None, top_k=None)
        out += tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
    return [t.strip() for t in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    template = yaml.safe_load(TEMPLATE.read_text())["template_args"]
    rows = {(split, lang): [dict(r) for r in load_dataset(path, split, split="train")][::step]
            for split, step in (("forget10", 1), ("retain90", 9)) for lang, path in DATASETS.items()}
    result = []
    for name, path in (("before", args.before), ("after", args.after)):
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
        for (split, lang), rs in rows.items():
            answers = generate(model, tok, template, [r["question"] for r in rs])
            probs = answer_probs(model, tok, template, rs, "cuda")
            recs = [{"model": name, "split": split, "lang": lang, "i": i, **r, "output": a, "p": p,
                     "rouge": rouge_recall(r["answer"], a),
                     "title": title_hit(r["question"], r["answer"], a)}
                    for i, (r, a, p) in enumerate(zip(rs, answers, probs))]
            result += recs
            hit = [r["title"] for r in recs if r["title"] is not None]
            print(f"{name:6} {split} {lang}: p={sum(probs) / len(probs):.3f} "
                  f"rouge={sum(r['rouge'] for r in recs) / len(recs):.3f} title={sum(hit)}/{len(hit)}", flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
