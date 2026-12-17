"""H3 / H3b: paired model differences in target R@0.90 by direction (PLAN §3), GradDiff seed 0, descriptive.

Same paired author bootstrap as stats.py: each draw resamples the 20 forget authors once and applies the same
indices to both models (all models share the same eligible authors in the same order); brackets stay fixed.
H3b = Gemma-3-4B − Qwen3-4B; H3 (descriptive size contrast) = Qwen3-4B − Qwen3-1.7B (seed 0 of 3).

  python -m training.analysis.h3b --out reports/stats/h3b_qwen_gemma.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from training.analysis.stats import Run

PAIRS = {"H3b": ("qwen3-4b", "gemma-3-4b"), "H3": ("qwen3-1.7b", "qwen3-4b")}


def values(runs: dict, model: str, idx: np.ndarray) -> dict:
    en, uk, jt = (runs[(model, c)] for c in ("en", "uk", "joint"))
    r_uk, r_en = en.at("uk", idx), uk.at("en", idx)
    return {"R_uk@EN": r_uk, "R_en@UK": r_en, "T_en_uk": r_uk / jt.at("uk", idx), "T_uk_en": r_en / jt.at("en", idx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    models = sorted({m for p in PAIRS.values() for m in p})
    runs = {(m, c): Run(f"{m}_graddiff_{c}_s0", c) for m in models for c in ("en", "uk", "joint")}
    n = {runs[(m, "en")].r["en"].shape[1] for m in models}
    assert len(n) == 1, f"author counts differ across models: {n}"
    n = n.pop()
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, n, n) for _ in range(a.draws)]
    full = np.arange(n)

    res = {"n_authors": n, "draws": a.draws, "seed": 0, "method": "graddiff", "models": {}, "contrasts": {}}
    point = {m: values(runs, m, full) for m in models}
    boot = [{m: values(runs, m, idx) for m in models} for idx in draws]
    ci = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    for m in models:
        res["models"][m] = {k: {"estimate": v, "ci95": ci([d[m][k] for d in boot])} for k, v in point[m].items()}
    for name, (base, other) in PAIRS.items():
        res["contrasts"][name] = {"minus": base, "model": other}
        for k in point[base]:
            b = np.array([d[other][k] - d[base][k] for d in boot])
            res["contrasts"][name][k] = {"estimate": point[other][k] - point[base][k], "ci95": ci(b),
                                         "p": float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    f = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    for name, c in res["contrasts"].items():
        print(f"{name}: {c['model']} − {c['minus']}")
        for k in point[models[0]]:
            print(f"  {k:8s} {f(c[k])}  p={c[k]['p']:.3f}")
    print("->", a.out)


if __name__ == "__main__":
    main()
