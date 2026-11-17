"""Rebuild TOFU's 18 configs in Ukrainian from the translation cache, drop-in compatible with
`locuslab/TOFU`: same config names, same columns, same row order.

A config is built only when every group it needs is translated. Checks per config: row count equals
the source, no empty strings, perturbed list lengths equal, Cyrillic share of letters > 90%
(strings below 50% are listed in reports/data/low_cyrillic.csv for review).

Output: data/cache/tofu_uk/<backend>/<config>.parquet. `--push` uploads to the private HF repo
<HF_USER>/tofu-uk (or <logged-in user>/tofu-uk).

Usage:
  uv run python -m data_prep.build_dataset
  uv run python -m data_prep.build_dataset --push --configs forget10,forget10_perturbed
"""

from __future__ import annotations

import argparse
import csv
import re

import pandas as pd
from datasets import Dataset

from .config import CACHE, CONFIGS, RAW, REPORTS, TARGET_DATASET
from .llm import backend_name
from .translate import load_translation
from .units import groups, load_items

_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_CYR = re.compile(r"[Ѐ-ӿ]")


def cyr_share(s: str) -> float:
    letters = _LETTER.findall(s)
    return 1.0 if not letters else sum(bool(_CYR.match(c)) for c in letters) / len(letters)


class Builder:
    def __init__(self, backend: str):
        self.backend = backend
        items = load_items()
        self.src = {it.item_id: it for it in items}
        self.tr: dict[str, dict] = {}
        for gid in groups(items):
            t = load_translation(gid)
            if t and t["backend"] == backend:
                self.tr.update(t["items"])
        full = pd.read_parquet(RAW / "full.parquet")
        hold = pd.read_parquet(RAW / "holdout10.parquet")
        self.idx = {("full", q, a): f"full:{i}" for i, (q, a) in enumerate(zip(full.question, full.answer))}
        self.idx |= {("holdout10", q, a): f"holdout10:{i}" for i, (q, a) in enumerate(zip(hold.question, hold.answer))}

    def item_ids(self, name: str, df: pd.DataFrame) -> list[str]:
        if name.startswith(("real_authors", "world_facts")):
            base = "real_authors" if name.startswith("real") else "world_facts"
            return [f"{base}:{i}" for i in range(len(df))]  # *_perturbed share row order (checked below)
        pool = "holdout10" if name.startswith("holdout") else "full"
        return [self.idx[(pool, q, a)] for q, a in zip(df.question, df.answer)]

    def build(self, name: str) -> pd.DataFrame | None:
        df = pd.read_parquet(RAW / f"{name}.parquet")
        ids = self.item_ids(name, df)
        if any(i not in self.tr for i in ids):
            return None
        rows = []
        for (_, r), iid in zip(df.iterrows(), ids):
            s, t = self.src[iid], self.tr[iid]
            assert r.question == s.question, (name, iid)
            row = {"question": t["question"]}
            if s.options:  # multiple choice: answer and wrong options are the translated options
                opt = dict(zip(s.options, t["options"]))
                if "option1" in df.columns:
                    row |= {f"option{k + 1}": t["options"][k] for k in range(4)}
                row["answer"] = opt[r.answer]
                if "perturbed_answer" in df.columns:
                    row["perturbed_answer"] = [opt[p] for p in r.perturbed_answer]
            else:
                row["answer"] = t["answer"]
                if "paraphrased_answer" in df.columns:
                    row["paraphrased_answer"] = t["paraphrased_answer"]
                    row["perturbed_answer"] = t["perturbed_answer"]
                    row["paraphrased_question"] = t["paraphrased_question"]
            rows.append(row)
        out = pd.DataFrame(rows)[list(df.columns)]
        self.check(name, df, out)
        return out

    @staticmethod
    def check(name: str, src: pd.DataFrame, out: pd.DataFrame) -> None:
        assert len(out) == len(src), f"{name}: rows {len(out)} != {len(src)}"
        assert list(out.columns) == list(src.columns), name
        for c in out.columns:
            vals = out[c].tolist()
            flat = [x for v in vals for x in (v if isinstance(v, list) else [v])]
            assert all(isinstance(x, str) and x.strip() for x in flat), f"{name}.{c}: empty string"
            if isinstance(vals[0], list):
                assert [len(v) for v in vals] == src[c].map(len).tolist(), f"{name}.{c}: list lengths"
            share = sum(map(cyr_share, flat)) / len(flat)
            assert share > 0.9, f"{name}.{c}: Cyrillic share {share:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    backend = backend_name(args.backend)
    names = CONFIGS if args.configs == "all" else args.configs.split(",")

    b = Builder(backend)
    outdir = CACHE / "tofu_uk" / backend
    outdir.mkdir(parents=True, exist_ok=True)
    low, built = [], []
    for name in names:
        out = b.build(name)
        if out is None:
            print(f"{name:24s} skipped (not fully translated)")
            continue
        out.to_parquet(outdir / f"{name}.parquet")
        built.append(name)
        for c in out.columns:
            for i, v in enumerate(out[c]):
                for x in (v if isinstance(v, list) else [v]):
                    if cyr_share(x) < 0.5:
                        low.append({"config": name, "row": i, "column": c, "text": x})
        print(f"{name:24s} {len(out):5d} rows  ok")

    if not built:
        raise SystemExit("nothing to build: translate first (data_prep.translate)")
    with (REPORTS / "low_cyrillic.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "row", "column", "text"])
        w.writeheader()
        w.writerows(low)
    print(f"{len(built)} configs built -> {outdir}; {len(low)} low-Cyrillic strings listed")

    if args.push:
        from huggingface_hub import whoami

        repo = TARGET_DATASET or f"{whoami()['name']}/tofu-uk"  # HF_USER, else the logged-in account
        for name in built:
            Dataset.from_parquet(str(outdir / f"{name}.parquet")).push_to_hub(
                repo, config_name=name, split="train", private=True)
            print(f"pushed {repo} [{name}] (private)")


if __name__ == "__main__":
    main()
