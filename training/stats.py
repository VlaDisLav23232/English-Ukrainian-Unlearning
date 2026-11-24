"""H0-H2 estimates with the paired author bootstrap of PLAN §2.7.

Each draw resamples the 20 forget authors with replacement, the same authors in every run, seed, condition and
language. The observed bracketing steps and interpolation weights of every run stay fixed (intervals are
conditional on checkpoint selection); author means, R_t@0.90, joint denominators, T and the contrasts are
recomputed. Seeds are averaged equally. Holm adjustment is over the two methods within each hypothesis.
H2 power: minimum detectable difference at 80% power, two-sided 0.05, from the bootstrap SE (2.80 x SE).

  python training/stats.py --model qwen3-1.7b --out reports/stats/qwen3-1.7b_h0_h2.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports")
OTHER = {"en": "uk", "uk": "en"}
TH = 0.90


def load_run(run: str) -> dict:
    """Per-author R per step: {lang: array[steps, authors]} (NaN where not scored)."""
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "unlearn", run, "r_curve.jsonl"), encoding="utf-8")]
    out = {}
    for lang in ("en", "uk"):
        out[lang] = np.array([[np.nan if x is None else x for x in r["lang"][lang]["R_per_author"]] for r in recs], float)
    return out


def bracket(src_mean: np.ndarray) -> tuple[int, int, float] | None:
    """(lower index, crossing index, weight) at the first upward crossing of TH; None if it never crosses."""
    for i, s in enumerate(src_mean):
        if s >= TH:
            prev = [j for j in range(i) if np.isfinite(src_mean[j])]
            if not prev:
                return i, i, 1.0
            j = prev[-1]
            return j, i, (TH - src_mean[j]) / (s - src_mean[j]) if s != src_mean[j] else 1.0
    return None


class Run:
    def __init__(self, name: str, source: str):
        self.r = load_run(name)
        self.source = source
        mean = {l: np.nanmean(v, axis=1) for l, v in self.r.items()}
        src = np.minimum(mean["en"], mean["uk"]) if source == "joint" else mean[source]
        self.br = bracket(src)
        if self.br is None:
            raise ValueError(f"{name} never reaches R_src {TH}: report attained maxima, not an interpolated value")

    def at(self, lang: str, idx: np.ndarray) -> float:
        """R_lang at the fixed bracket, author mean over the resampled indices."""
        j, i, w = self.br
        m = np.nanmean(self.r[lang][:, idx], axis=1)
        return m[j] + w * (m[i] - m[j])


def estimates(runs: dict, method: str, seeds: list[int], idx: np.ndarray) -> dict:
    per_seed = []
    for s in seeds:
        en, uk, jt = runs[(method, "en", s)], runs[(method, "uk", s)], runs[(method, "joint", s)]
        r_uk, r_en = en.at("uk", idx), uk.at("en", idx)  # R of the non-source language at the source's crossing
        j_uk, j_en = jt.at("uk", idx), jt.at("en", idx)
        per_seed.append({"R_uk@EN": r_uk, "R_en@UK": r_en, "T_en_uk": r_uk / j_uk, "T_uk_en": r_en / j_en})
    avg = {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]}
    avg["H1"] = TH - (avg["R_uk@EN"] + avg["R_en@UK"]) / 2
    avg["H2"] = avg["T_en_uk"] - avg["T_uk_en"]
    return avg


def h0(model: str, idx: np.ndarray, refs: dict) -> float:
    """(EN-only FT − base) on UK minus the same gain on EN, author means."""
    m = refs["models"]
    g = {l: np.mean(np.array(m["en_ft"][l]["per_author"])[idx] - np.array(m["base"][l]["per_author"])[idx]) for l in ("en", "uk")}
    return float(g["uk"] - g["en"])


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - k) * ps[name]))
        out[name] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--methods", default="graddiff,simnpo")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--refs", default="acquisition/qwen3-1.7b_fp32.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    methods, seeds = a.methods.split(","), [int(s) for s in a.seeds.split(",")]
    runs = {(m, c, s): Run(f"{a.model}_{m}_{c}_s{s}", c) for m in methods for c in ("en", "uk", "joint") for s in seeds}
    n = runs[(methods[0], "en", seeds[0])].r["en"].shape[1]
    refs = json.load(open(os.path.join(ROOT, a.refs), encoding="utf-8"))
    full = np.arange(n)
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, n, n) for _ in range(a.draws)]

    res = {"n_authors": int(n), "draws": a.draws, "seeds": seeds, "threshold": TH, "methods": {}}
    for m in methods:
        point = estimates(runs, m, seeds, full)
        boot = [estimates(runs, m, seeds, idx) for idx in draws]
        res["methods"][m] = {"brackets": {f"{c}_s{s}": list(map(float, runs[(m, c, s)].br)) for c in ("en", "uk", "joint") for s in seeds}}
        for k, v in point.items():
            b = np.array([d[k] for d in boot])
            res["methods"][m][k] = {"estimate": v, "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                                    "se": float(b.std(ddof=1))}
            if k in ("H1", "H2"):  # two-sided bootstrap p against 0
                res["methods"][m][k]["p"] = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
        res["methods"][m]["H2"]["mde80"] = 2.80 * res["methods"][m]["H2"]["se"]
    for h in ("H1", "H2"):
        adj = holm({m: res["methods"][m][h]["p"] for m in methods})
        for m in methods:
            res["methods"][m][h]["p_holm"] = adj[m]
    if "en_ft" in refs["models"]:
        hb = np.array([h0(a.model, idx, refs) for idx in draws])
        res["H0"] = {"estimate": h0(a.model, full, refs), "ci95": [float(np.percentile(hb, 2.5)), float(np.percentile(hb, 97.5))]}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    f = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
    for m in methods:
        r = res["methods"][m]
        print(f"{m:8s} R_UK@EN {f(r['R_uk@EN'])}  R_EN@UK {f(r['R_en@UK'])}  T(EN→UK) {f(r['T_en_uk'])}  T(UK→EN) {f(r['T_uk_en'])}")
        print(f"{'':8s} H1 {f(r['H1'])} p_holm={r['H1']['p_holm']:.4f}   H2 {f(r['H2'])} p_holm={r['H2']['p_holm']:.3f}  MDE80={r['H2']['mde80']:.3f}")
    if "H0" in res:
        print(f"H0 (UK gain − EN gain from EN-only FT) {f(res['H0'])}")
    print("->", a.out)


if __name__ == "__main__":
    main()
