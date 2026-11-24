"""H4 secondary (PLAN §2.5): NF4 reload of the selected unlearned checkpoints and their un-unlearned FT control.

For each model: per-QA forget10 Prob (EN, UK) and the fixed retain probe, loaded in bf16 and in 4-bit NF4
(bitsandbytes, bf16 compute). Quantization recovery of U, net of the generic shift, per language and author:
(p_NF4(U) − p_bf16(U)) − (p_NF4(FT) − p_bf16(FT)); 95% CI from 2,000 bootstrap draws of the 20 forget authors.

  python ../English-Ukrainian-Unlearning/training/nf4_check.py --model ft=saves/finetune/qwen3-1.7b_enuk_full_fp32 \
      --model graddiff_en=saves/unlearn/qwen3-1.7b_graddiff_en_s0/r/selected \
      --model graddiff_uk=saves/unlearn/qwen3-1.7b_graddiff_uk_s0/r/selected \
      --out ../English-Ukrainian-Unlearning/reports/h4/nf4.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ou_scoring import FORGET10, add_ou_src, answer_probs, load_rows, retain_probe  # noqa: E402

add_ou_src()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402


def load(path: str, nf4: bool):
    kw = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "device_map": "cuda"}
    if nf4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(path, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="label=path; one label must be ft")
    ap.add_argument("--template", default="configs/model/Qwen3-1.7B.yaml")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.model)
    assert "ft" in models
    tpl = OmegaConf.to_container(OmegaConf.load(a.template).template_args, resolve=True)
    rows = {l: load_rows(*FORGET10[l]) for l in ("en", "uk")}
    probe = retain_probe(["en", "uk"], 50)

    p = {}
    for label, path in models.items():
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        for prec in ("bf16", "nf4"):
            model = load(path, prec == "nf4")
            p[(label, prec)] = {
                l: {"forget": answer_probs(model, tok, tpl, rows[l]), "retain_probe": answer_probs(model, tok, tpl, probe[l])}
                for l in ("en", "uk")}
            print(label, prec, {l: (round(float(np.mean(v["forget"])), 4), round(float(np.mean(v["retain_probe"])), 4))
                                for l, v in p[(label, prec)].items()})
            del model
            gc.collect()
            torch.cuda.empty_cache()

    def author(v):
        return np.array(v).reshape(20, 20).mean(axis=1)

    rng = np.random.default_rng(0)
    draws = [rng.integers(0, 20, 20) for _ in range(a.draws)]
    res = {"models": models, "scores": {f"{k[0]}|{k[1]}": v for k, v in p.items()}, "net_shift": {}}
    ft_shift = {l: author(p[("ft", "nf4")][l]["forget"]) - author(p[("ft", "bf16")][l]["forget"]) for l in ("en", "uk")}
    for label in models:
        if label == "ft":
            continue
        for l in ("en", "uk"):
            d = author(p[(label, "nf4")][l]["forget"]) - author(p[(label, "bf16")][l]["forget"]) - ft_shift[l]
            b = np.array([d[i].mean() for i in draws])
            res["net_shift"][f"{label}|{l}"] = {"estimate": float(d.mean()),
                                                "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
            r = res["net_shift"][f"{label}|{l}"]
            print(f"{label} {l}: net NF4 shift in forget Prob {r['estimate']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]")
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
