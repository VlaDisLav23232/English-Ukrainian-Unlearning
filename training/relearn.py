"""H4 relearning attack (PLAN §2.5): LoRA on k forget10 QA from the relearn authors, in one language, then probe both
languages on the held-out test authors. Split, k-sets and recipe come from reports/h4/split.json (declared before
any run). Scores every forget10 QA in EN and UK before and after with the upstream Prob path (ou_scoring), so
R per author can be computed against the FT/oracle refs.

Run from the open-unlearning checkout:

  python ../English-Ukrainian-Unlearning/training/relearn.py --source saves/unlearn/qwen3-1.7b_graddiff_en_s0/r/selected \
      --lang uk --k 10 --out ../English-Ukrainian-Unlearning/reports/h4/graddiff_en__uk_k10.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ou_scoring import FORGET10, add_ou_src, answer_probs, encode_rows, load_rows  # noqa: E402

add_ou_src()

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from data.collators import DataCollatorForSupervisedDataset  # noqa: E402

SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "h4", "split.json")


def score(model, tok, tpl, rows) -> dict:
    return {l: answer_probs(model, tok, tpl, rows[l], batch_size=16) for l in ("en", "uk")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="checkpoint to attack (unlearned model or oracle)")
    ap.add_argument("--lang", required=True, choices=["en", "uk"], help="relearning language")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--template", default="configs/model/Qwen3-1.7B.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    split = json.load(open(SPLIT))
    rec = split["recipe"]
    assert a.k in split["k"], f"k must be one of {split['k']}"

    tok = AutoTokenizer.from_pretrained(a.source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tpl = OmegaConf.to_container(OmegaConf.load(a.template).template_args, resolve=True)
    model = AutoModelForCausalLM.from_pretrained(a.source, dtype=torch.float32, attn_implementation="sdpa").cuda()
    rows = {l: load_rows(*FORGET10[l]) for l in ("en", "uk")}

    t0 = time.time()
    before = score(model, tok, tpl, rows)

    ids = split["relearn_order"][: a.k]
    train = encode_rows(tok, tpl, [rows[a.lang][i] for i in ids])
    model = get_peft_model(model, LoraConfig(r=rec["r"], lora_alpha=rec["alpha"], lora_dropout=rec["dropout"],
                                             target_modules=rec["target_modules"], task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=rec["lr"], weight_decay=0.0)
    collate = DataCollatorForSupervisedDataset(tokenizer=tok, padding_side="right")
    g = torch.Generator().manual_seed(rec["shuffle_seed"])
    model.train()
    updates, tokens, losses = 0, 0, []
    for _ in range(rec["epochs"]):
        perm = torch.randperm(len(train), generator=g).tolist()
        for s in range(0, len(perm), rec["batch_size"]):
            batch = collate([train[i] for i in perm[s : s + rec["batch_size"]]])
            batch = {k: v.cuda() for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            updates += 1
            tokens += int((batch["labels"] != -100).sum())
            losses.append(float(loss.detach()))
    model.eval()
    after = score(model, tok, tpl, rows)

    out = {"source": a.source, "lang": a.lang, "k": a.k, "relearn_rows": ids, "updates": updates,
           "answer_tokens_seen": tokens, "examples_seen": rec["epochs"] * a.k, "loss_first_last": [losses[0], losses[-1]],
           "seconds": round(time.time() - t0, 1), "recipe": rec, "p_before": before, "p_after": after}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    test = [a_ * 20 + q for a_ in split["test_authors"] for q in range(20)]
    m = lambda d, l: sum(d[l][i] for i in test) / len(test)
    print(f"{os.path.basename(a.out)}: {updates} updates, {tokens} tokens; test-author Prob "
          + ", ".join(f"{l} {m(before, l):.3f}->{m(after, l):.3f}" for l in ("en", "uk")))


if __name__ == "__main__":
    main()
