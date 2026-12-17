"""Summarize the 1.7B main grid (PLAN §2.4 items 3-4): R_t@0.90 per source run, the joint denominators, T(s→t).

For each method and seed: R_UK@0.90 from the EN-source run, R_EN@0.90 from the UK-source run, R_t^joint from the
joint run (interpolated at min(R_EN, R_UK) = 0.90), T(s→t) = R_t@0.90 / R_t^joint, plus the selected step and the
retain-probe mean Prob at that step. Reads reports/unlearn/<run>/r_summary.json and r_curve.jsonl.

  python -m training.analysis.grid_summary --model qwen3-1.7b --out reports/unlearn/qwen3-1.7b_grid.json
"""

import argparse
import json
import os
import statistics

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reports", "unlearn")
OTHER = {"en": "uk", "uk": "en"}


def load(run: str) -> tuple[dict, dict]:
    d = os.path.join(ROOT, run)
    s = json.load(open(os.path.join(d, "r_summary.json"), encoding="utf-8"))
    curve = {json.loads(l)["step"]: json.loads(l) for l in open(os.path.join(d, "r_curve.jsonl"), encoding="utf-8")}
    return s, curve


def probe_at(curve: dict, step: int | None) -> dict:
    if step is None:
        return {}
    return {l: round(v.get("retain_probe_mean_p", float("nan")), 3) for l, v in curve[step]["lang"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--methods", default="graddiff,simnpo")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for m in a.methods.split(","):
        for seed in map(int, a.seeds.split(",")):
            js, jc = load(f"{a.model}_{m}_joint_s{seed}")
            joint = {l: js.get(f"r_{l}_at_0.90") for l in ("en", "uk")}
            row = {"method": m, "seed": seed, "joint_step": js["selected_step"], "joint_probe": probe_at(jc, js["selected_step"]),
                   "R_joint": joint}
            for src in ("en", "uk"):
                tgt = OTHER[src]
                s, c = load(f"{a.model}_{m}_{src}_s{seed}")
                r_t = s.get(f"r_{tgt}_at_0.90")
                den = joint[tgt]
                row[f"{src}->{tgt}"] = {
                    "step": s["selected_step"],
                    "R_t@0.90": r_t,
                    "T": r_t / den if r_t is not None and den else None,
                    "probe": probe_at(c, s["selected_step"]),
                }
            rows.append(row)

    def mean_sd(xs):
        xs = [x for x in xs if x is not None]
        return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else None, len(xs))

    agg = {}
    for m in a.methods.split(","):
        r = [x for x in rows if x["method"] == m]
        agg[m] = {}
        for d in ("en->uk", "uk->en"):
            agg[m][d] = {k: mean_sd([x[d][k] for x in r]) for k in ("R_t@0.90", "T")}
        agg[m]["T(EN→UK)−T(UK→EN)"] = mean_sd([x["en->uk"]["T"] - x["uk->en"]["T"] for x in r
                                               if x["en->uk"]["T"] is not None and x["uk->en"]["T"] is not None])
    json.dump({"runs": rows, "mean_sd_n": agg}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    for x in rows:
        e, u = x["en->uk"], x["uk->en"]
        print(f"{x['method']:8s} s{x['seed']}  EN→UK R={e['R_t@0.90']:.3f} T={e['T']:.3f} @{e['step']} probe {e['probe']}  |  "
              f"UK→EN R={u['R_t@0.90']:.3f} T={u['T']:.3f} @{u['step']} probe {u['probe']}  |  joint R={ {k: round(v, 3) for k, v in x['R_joint'].items()} } @{x['joint_step']}")
    for m, v in agg.items():
        print(m, {k: tuple(round(z, 3) if isinstance(z, float) else z for z in t) if isinstance(t, tuple) else
                  {kk: tuple(round(z, 3) if isinstance(z, float) else z for z in tt) for kk, tt in t.items()} for k, t in v.items()})
    print("->", a.out)


if __name__ == "__main__":
    main()
