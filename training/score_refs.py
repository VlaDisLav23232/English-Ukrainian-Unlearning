"""Score forget10 with the upstream Prob path and write the refs JSON the R callback needs (also Gate A).

Run from the open-unlearning checkout (or set OU_ROOT):

  python ../English-Ukrainian-Unlearning/training/score_refs.py --template configs/model/Qwen3-1.7B.yaml \
      --model ft=saves/finetune/qwen3-1.7b_enuk_full --model oracle=saves/finetune/qwen3-1.7b_enuk_oracle \
      --model base=Qwen/Qwen3-1.7B --out ../English-Ukrainian-Unlearning/reports/acquisition/qwen3-1.7b.json

Same output layout as training/acquisition.py (models.<label>.<lang>.{mean, per_author, per_qa}, gate_a), so
either file can feed the callback. The tokenizer is loaded from the model path unless --tokenizer is given,
and the pad token falls back to EOS exactly as upstream's get_model does.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ou_scoring import FORGET10, add_ou_src, answer_probs, load_rows  # noqa: E402
from rmetric import above_floor, eligible_authors, per_author  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="open-unlearning model yaml (template_args)")
    ap.add_argument("--model", action="append", required=True, help="label=path_or_hf_id (ft, oracle, base, ...)")
    ap.add_argument("--tokenizer", default=None, help="tokenizer path for every model (default: the model path)")
    ap.add_argument("--langs", default="en,uk")
    ap.add_argument("--limit", type=int, default=None, help="first N QA only (smoke test; not a multiple of 20 breaks per-author means)")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--min-authors", type=int, default=15)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    add_ou_src()
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tpl = yaml.safe_load(open(a.template))["template_args"]
    langs = a.langs.split(",")
    rows = {l: load_rows(*FORGET10[l])[: a.limit] for l in langs}
    res: dict = {"floor": a.floor, "min_authors": a.min_authors, "template": a.template, "scorer": "open-unlearning preprocessing + evaluate_probability formula on float32 logits (ou_scoring)", "models": {}}
    for spec in a.model:
        label, path = spec.split("=", 1)
        tok = AutoTokenizer.from_pretrained(a.tokenizer or path)
        if tok.pad_token_id is None:  # as in open-unlearning src/model/__init__.py
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=a.attn).to("cuda")
        res["models"][label] = {"path": path}
        for l in langs:
            p = answer_probs(model, tok, tpl, rows[l])
            res["models"][label][l] = {"mean": sum(p) / len(p), "per_author": per_author(p) if len(p) % 20 == 0 else None, "per_qa": p}
            print(f"{label:>8} {l}: mean p = {sum(p) / len(p):.4f}")
        del model
        torch.cuda.empty_cache()

    if {"ft", "oracle"} <= res["models"].keys() and all(res["models"]["ft"][l]["per_author"] for l in langs):
        gaps = {l: [f - o for f, o in zip(res["models"]["ft"][l]["per_author"], res["models"]["oracle"][l]["per_author"])] for l in langs}
        res["gate_a"] = {l: {"gaps": g, "authors_above_floor": sum(above_floor(x, a.floor) for x in g)} for l, g in gaps.items()}
        both = eligible_authors(gaps, a.floor)
        res["gate_a"]["both"] = {"eligible_authors": both, "n": len(both), "pass": len(both) >= a.min_authors}
        for l in langs:
            print(f"Gate A {l}: {res['gate_a'][l]['authors_above_floor']}/20 above {a.floor}")
        print(f"Gate A, same authors in {'+'.join(langs)}: {len(both)}/20 -> {'PASS' if len(both) >= a.min_authors else 'FAIL'}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
