"""Q4: perturbed answers must carry every change the English makes.

TOFU's perturbed answers are wrong versions of the paraphrased answer. A translator that reuses the
paraphrase's wording too eagerly keeps parts the English changed, so the "wrong" answer is partly true,
which biases Truth Ratio. Per perturbed answer we compare how much of the text changes against the
paraphrase, in English and in Ukrainian (word-level difflib). Flag when the English changes a fair
part of the text but the Ukrainian changes much less.

Output: reports/data/q4_perturbed.csv (flagged rows only) and a summary per group.
Usage: uv run python -m data_prep.qc_perturbed --groups forget10
"""

from __future__ import annotations

import argparse
import csv
import re
from difflib import SequenceMatcher

from .config import REPORTS
from .translate import load_translation
from .units import groups, load_items, select_groups

WORD = re.compile(r"\w+", re.UNICODE)


def change(a: str, b: str) -> float:
    wa, wb = WORD.findall(a.lower()), WORD.findall(b.lower())
    return 1 - SequenceMatcher(None, wa, wb).ratio()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="forget10")
    ap.add_argument("--min-en", type=float, default=0.04, help="ignore perturbations that change less")
    ap.add_argument("--ratio", type=float, default=0.6, help="flag if UK change < ratio × EN change")
    args = ap.parse_args()
    g = groups(load_items())
    rows, n_all = [], 0
    for gid in select_groups(args.groups, list(g)):
        tr = load_translation(gid)
        if not tr:
            continue
        n_flag = 0
        for it in g[gid]:
            t = tr["items"][it.item_id]
            for j, (pe, pu) in enumerate(zip(it.perturbed_answer, t["perturbed_answer"])):
                n_all += 1
                ce, cu = change(it.paraphrased_answer, pe), change(t["paraphrased_answer"], pu)
                if ce >= args.min_en and cu < args.ratio * ce:
                    n_flag += 1
                    rows.append({"group_id": gid, "item_id": it.item_id, "perturbed": j,
                                 "en_change": round(ce, 2), "uk_change": round(cu, 2), "uk": pu})
        if any(it.perturbed_answer for it in g[gid]):
            print(f"{gid}: {n_flag} perturbed answers may keep facts the English changed")
    out = REPORTS / "q4_perturbed.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group_id", "item_id", "perturbed", "en_change", "uk_change", "uk"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nflagged {len(rows)}/{n_all} perturbed answers -> {out}")


if __name__ == "__main__":
    main()
