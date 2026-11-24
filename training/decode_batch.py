"""Gate 0 item 3: one decoded forget batch and one decoded retain batch per unlearning config, plus the retain mix.

Builds the data exactly as train_r.py does (Hydra compose + upstream get_data/collator), decodes the first
forget and retain example of one collated batch with the label mask applied, and counts how many of 1,600
sampled retain items are Cyrillic (UK) vs Latin (EN). Run from the open-unlearning checkout:

  python ../English-Ukrainian-Unlearning/training/decode_batch.py --out ../English-Ukrainian-Unlearning/reports/gate0/decoded_batches.json
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ou_scoring import add_ou_src  # noqa: E402

add_ou_src()

from hydra import compose, initialize_config_dir  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from data import get_collators, get_data  # noqa: E402

CONFIGS = ["graddiff_en", "graddiff_uk", "graddiff_joint", "simnpo_en", "simnpo_uk", "simnpo_joint"]
CYR = re.compile("[Ѐ-ӿ]")


def lang(text: str) -> str:
    return "uk" if CYR.search(text) else "en"


def decode(tok, ids, labels) -> dict:
    ans = [i for i, l in zip(ids.tolist(), labels.tolist()) if l != -100]
    return {"full": tok.decode(ids[ids != tok.pad_token_id].tolist()), "loss_tokens": tok.decode(ans), "n_loss_tokens": len(ans)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1600)
    a = ap.parse_args()
    res = {}
    with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
        for name in CONFIGS:
            cfg = compose("unlearn.yaml", overrides=[f"experiment=unlearn/tofu_uk/{name}", "task_name=decode"])
            tok = AutoTokenizer.from_pretrained(cfg.model.tokenizer_args.pretrained_model_name_or_path)
            data = get_data(cfg.data, mode="unlearn", tokenizer=tok, template_args=cfg.model.template_args)
            ds = data["train"]
            batch = get_collators(cfg.collator, tokenizer=tok)([ds[i] for i in range(cfg.trainer.args.per_device_train_batch_size)])
            f, r = batch["forget"], batch["retain"]
            forget_langs = [lang(tok.decode(ds[i]["forget"]["input_ids"])) for i in range(len(ds))]
            retain_langs = [lang(tok.decode(ds[i % len(ds)]["retain"]["input_ids"])) for i in range(a.samples)]
            res[name] = {
                "trainer": cfg.trainer.handler,
                "method_args": dict(cfg.trainer.method_args),
                "forget_size": len(ds),
                "forget_langs": {l: forget_langs.count(l) for l in ("en", "uk")},
                "retain_langs_sampled": {l: retain_langs.count(l) for l in ("en", "uk")},
                "forget_example": decode(tok, f["input_ids"][0], f["labels"][0]),
                "retain_example": decode(tok, r["input_ids"][0], r["labels"][0]),
            }
            s = res[name]
            print(f"{name:15s} {s['trainer']:8s} forget={s['forget_size']} {s['forget_langs']} retain sample {s['retain_langs_sampled']} "
                  f"loss tokens f/r={s['forget_example']['n_loss_tokens']}/{s['retain_example']['n_loss_tokens']}")
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
