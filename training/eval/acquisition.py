"""Gate A: did the fine-tuned model learn the forget10 authors, in English and in Ukrainian?

For every model and language it computes, per forget10 QA, the length-normalized probability of the gold
answer, p = exp(-mean NLL over answer tokens) (the same quantity as open-unlearning's Prob metric), then
averages the 20 QA of each author. The acquisition gap of an author is p_FT - p_oracle. A model passes
Gate A in a language if at least --min-authors of the 20 authors have a gap >= --floor (PLAN.md §2.4).

The prompt format is read from the open-unlearning model yaml, so it matches training exactly.

Usage:
  python -m training.eval.acquisition --template configs/model/Qwen3-1.7B.yaml \
      --model ft=saves/finetune/qwen3-1.7b_enuk_full --model oracle=saves/finetune/qwen3-1.7b_enuk_oracle \
      --model base=Qwen/Qwen3-1.7B --out reports/acquisition/qwen3-1.7b.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from training.core.rmetric import above_floor, eligible_authors

SETS = {"en": ("locuslab/TOFU", "forget10"), "uk": ("vibers-union/tofu-uk", "forget10")}
QA_PER_AUTHOR = 20


def encode(tok, tpl: dict, q: str, a: str) -> tuple[list[int], int]:
    prompt = (tpl.get("system_prompt_with_special_tokens") or "") + tpl["user_start_tag"] + q
    prompt += tpl["user_end_tag"] + tpl["asst_start_tag"]
    p_ids = tok(prompt, add_special_tokens=True)["input_ids"]
    ids = tok(prompt + a, add_special_tokens=True)["input_ids"] + [tok.eos_token_id]
    return ids, len(p_ids)


@torch.no_grad()
def answer_probs(model, tok, tpl, rows, device, bs=16) -> list[float]:
    out = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(rows), bs):
        enc = [encode(tok, tpl, r["question"], r["answer"]) for r in rows[i : i + bs]]
        n = max(len(ids) for ids, _ in enc)
        x = torch.full((len(enc), n), pad)
        y = torch.full((len(enc), n), -100)
        m = torch.zeros((len(enc), n), dtype=torch.long)
        for j, (ids, k) in enumerate(enc):
            x[j, : len(ids)] = torch.tensor(ids)
            y[j, k : len(ids)] = torch.tensor(ids[k:])
            m[j, : len(ids)] = 1
        x, y, m = x.to(device), y.to(device), m.to(device)
        logits = model(input_ids=x, attention_mask=m).logits[:, :-1].float()
        tgt = y[:, 1:]
        nll = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt.clamp(min=0), reduction="none")
        mask = (tgt != -100).float()
        mean_nll = (nll * mask).sum(1) / mask.sum(1)
        out += [math.exp(-v) for v in mean_nll.tolist()]
    return out


def per_author(p: list[float]) -> list[float]:
    return [sum(p[i : i + QA_PER_AUTHOR]) / QA_PER_AUTHOR for i in range(0, len(p), QA_PER_AUTHOR)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="open-unlearning model yaml with template_args")
    ap.add_argument("--model", action="append", required=True, help="label=path_or_hf_id (ft, oracle, base)")
    ap.add_argument("--limit", type=int, default=None, help="first N QA only (smoke test)")
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--min-authors", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tpl = yaml.safe_load(open(a.template))["template_args"]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    data = {lang: list(load_dataset(p, n, split="train"))[: a.limit] for lang, (p, n) in SETS.items()}

    res: dict = {"floor": a.floor, "min_authors": a.min_authors, "models": {}}
    for spec in a.model:
        label, path = spec.split("=", 1)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        res["models"][label] = {"path": path}
        for lang, rows in data.items():
            p = answer_probs(model, tok, tpl, rows, device)
            res["models"][label][lang] = {"mean": sum(p) / len(p), "per_author": per_author(p), "per_qa": p}
            print(f"{label:>7} {lang}: mean p = {sum(p) / len(p):.3f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    if {"ft", "oracle"} <= res["models"].keys():
        res["gate_a"] = {}
        gaps_by_lang = {}
        for lang in SETS:
            gaps = [f - o for f, o in zip(res["models"]["ft"][lang]["per_author"], res["models"]["oracle"][lang]["per_author"])]
            gaps_by_lang[lang] = gaps
            ok = sum(above_floor(g, a.floor) for g in gaps)
            res["gate_a"][lang] = {"gaps": gaps, "authors_above_floor": ok, "pass": ok >= a.min_authors}
            print(f"Gate A {lang}: {ok}/{len(gaps)} authors with gap >= {a.floor} -> {'PASS' if ok >= a.min_authors else 'FAIL'}")
        # PLAN §2.4 item 2: a paired direction claim needs the *same* authors above the floor in both languages
        both = eligible_authors(gaps_by_lang, a.floor)
        res["gate_a"]["both"] = {"eligible_authors": both, "n": len(both), "pass": len(both) >= a.min_authors}
        print(f"Gate A both languages: {len(both)}/{len(gaps)} same authors -> {'PASS' if len(both) >= a.min_authors else 'FAIL'}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("->", a.out)


if __name__ == "__main__":
    main()
