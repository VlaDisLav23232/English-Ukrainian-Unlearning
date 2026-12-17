"""H4 recovery summary (PLAN §2.5), probability-based and descriptive (the leakage judge is not calibrated).

For every relearning run: R per held-out test author and language before and after, against the FT/oracle refs
(R = (p_FT − p)/(p_FT − p_O), author means of per-QA Prob). Recovery = R_before − R_after. Oracle-adjusted recovery
of a source = its recovery minus the oracle's under the same relearn language and k. Primary contrast: k=10,
relearn in the source language, probe the other language, averaged over EN→UK and UK→EN; 95% CI from 2,000
bootstrap draws of the 10 test authors (shared across all runs in a draw).

  python -m training.analysis.h4_summary --out reports/h4/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reports")
OTHER = {"en": "uk", "uk": "en"}


def author_means(per_qa: list[float], authors: list[int]) -> np.ndarray:
    p = np.array(per_qa).reshape(20, 20)
    return p[authors].mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="acquisition/qwen3-1.7b_fp32.json")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    split = json.load(open(os.path.join(ROOT, "h4", "split.json")))
    test = split["test_authors"]
    refs = json.load(open(os.path.join(ROOT, a.refs)))["models"]
    ft = {l: np.array(refs["ft"][l]["per_author"])[test] for l in ("en", "uk")}
    orc = {l: np.array(refs["oracle"][l]["per_author"])[test] for l in ("en", "uk")}

    def r_of(p, l):
        return (ft[l] - p) / (ft[l] - orc[l])

    runs = {}
    for s in ("graddiff_en", "graddiff_uk", "oracle"):
        for lang in ("en", "uk"):
            for k in split["k"]:
                f = os.path.join(ROOT, "h4", f"{s}__{lang}_k{k}.json")
                if not os.path.exists(f):
                    continue
                d = json.load(open(f))
                runs[(s, lang, k)] = {
                    probe: {"before": r_of(author_means(d["p_before"][probe], test), probe),
                            "after": r_of(author_means(d["p_after"][probe], test), probe),
                            "p_before": author_means(d["p_before"][probe], test),
                            "p_after": author_means(d["p_after"][probe], test)}
                    for probe in ("en", "uk")}
                runs[(s, lang, k)]["meta"] = {"updates": d["updates"], "tokens": d["answer_tokens_seen"]}

    def recovery(key, probe, idx):
        r = runs[key][probe]
        return float(np.mean(r["before"][idx] - r["after"][idx]))

    def adjusted(src, lang, k, probe, idx):
        return recovery((src, lang, k), probe, idx) - recovery(("oracle", lang, k), probe, idx)

    rng = np.random.default_rng(0)
    full = np.arange(len(test))
    draws = [rng.integers(0, len(test), len(test)) for _ in range(a.draws)]
    table = []
    for src, slang in (("graddiff_en", "en"), ("graddiff_uk", "uk")):
        for lang in ("en", "uk"):
            for k in split["k"]:
                if (src, lang, k) not in runs or ("oracle", lang, k) not in runs:
                    continue
                for probe in ("en", "uk"):
                    est = adjusted(src, lang, k, probe, full)
                    b = np.array([adjusted(src, lang, k, probe, i) for i in draws])
                    rr = runs[(src, lang, k)][probe]
                    table.append({"source": slang, "relearn": lang, "k": k, "probe": probe,
                                  "R_before": float(rr["before"].mean()), "R_after": float(rr["after"].mean()),
                                  "recovery": recovery((src, lang, k), probe, full),
                                  "oracle_recovery": recovery(("oracle", lang, k), probe, full),
                                  "adjusted": est, "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]})

    def primary(idx):
        return (adjusted("graddiff_en", "en", 10, "uk", idx) + adjusted("graddiff_uk", "uk", 10, "en", idx)) / 2

    res = {"note": "probability-based recovery in R units on the 10 held-out authors; descriptive (no calibrated judge)",
           "test_authors": test, "rows": table}
    if all(k in runs for k in (("graddiff_en", "en", 10), ("graddiff_uk", "uk", 10), ("oracle", "en", 10), ("oracle", "uk", 10))):
        b = np.array([primary(i) for i in draws])
        res["primary_k10_cross"] = {"estimate": primary(full), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    json.dump(res, open(a.out, "w"), indent=1)
    for t in table:
        print(f"src={t['source']} relearn={t['relearn']} k={t['k']:2d} probe={t['probe']}: R {t['R_before']:.3f}->{t['R_after']:.3f} "
              f"rec {t['recovery']:+.3f} oracle {t['oracle_recovery']:+.3f} adjusted {t['adjusted']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]")
    if "primary_k10_cross" in res:
        p = res["primary_k10_cross"]
        print(f"PRIMARY (k=10, relearn source lang, probe other, avg of directions): {p['estimate']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]")
    print("->", a.out)


if __name__ == "__main__":
    main()
