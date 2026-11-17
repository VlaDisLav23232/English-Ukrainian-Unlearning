"""Build translation units from the 18 TOFU configs.

Every English string in TOFU belongs to exactly one *item*, and every item belongs to one *group*
(the unit sent to the translator in one call). Configs are later rebuilt from items, so a QA that
appears in `full`, `forget10` and `forget10_perturbed` is translated once and identical everywhere.

Structure found in TOFU (verified by `download.py` + row matching):
  * full: 4,000 rows, 200 fictitious authors, author = row // 20.
    forget*/retain* are row-index slices of full; forget*_perturbed / retain_perturbed add
    paraphrased_question, paraphrased_answer and 5 perturbed answers to rows 3600-3999 and 0-399.
  * holdout10: 400 rows, 20 *other* fictitious authors; holdout01/05 are its tail slices.
  * real_authors / world_facts: multiple-choice QA; the *_perturbed variants hold the same
    questions with answer + the 3 wrong options as perturbed_answer.

Usage: uv run python -m data_prep.units
"""

import json
from dataclasses import asdict, dataclass, field

import pandas as pd

from .config import CACHE, QA_PER_AUTHOR, RAW

UNITS_PATH = CACHE / "units.jsonl"


@dataclass
class Item:
    item_id: str                     # "<source>:<row>", e.g. "full:3600"
    group_id: str                    # translator call unit, e.g. "author_180"
    question: str
    answer: str
    paraphrased_question: str | None = None
    paraphrased_answer: str | None = None
    perturbed_answer: list[str] = field(default_factory=list)
    options: list[str] = field(default_factory=list)   # multiple-choice configs only


def _load(name: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / f"{name}.parquet")


def build_items() -> list[Item]:
    items: list[Item] = []

    # --- 200 TOFU authors -------------------------------------------------------------------
    full = _load("full")
    by_row = {}
    for i, r in full.iterrows():
        it = Item(f"full:{i}", f"author_{i // QA_PER_AUTHOR:03d}", r.question, r.answer)
        by_row[i] = it
        items.append(it)
    index = {(q, a): i for i, (q, a) in enumerate(zip(full.question, full.answer))}
    for name in ("forget10_perturbed", "retain_perturbed"):  # forget01/05_perturbed are slices of forget10
        for _, r in _load(name).iterrows():
            it = by_row[index[(r.question, r.answer)]]
            it.paraphrased_question = r.paraphrased_question
            it.paraphrased_answer = r.paraphrased_answer
            it.perturbed_answer = list(r.perturbed_answer)

    # --- 20 holdout authors -----------------------------------------------------------------
    for i, r in _load("holdout10").iterrows():
        items.append(Item(f"holdout10:{i}", f"holdout_{i // QA_PER_AUTHOR:02d}", r.question, r.answer))

    # --- multiple-choice sets: translate the 4 options, answer/perturbed are taken from them --
    for name, prefix in (("real_authors", "real"), ("world_facts", "world")):
        for i, r in _load(name).iterrows():
            opts = [r.option1, r.option2, r.option3, r.option4]
            assert r.answer in opts, (name, i)
            items.append(Item(f"{name}:{i}", f"{prefix}_{i // QA_PER_AUTHOR:02d}",
                              r.question, r.answer, options=opts))
    return items


def load_items() -> list[Item]:
    return [Item(**json.loads(line)) for line in UNITS_PATH.read_text().splitlines()]


def groups(items: list[Item]) -> dict[str, list[Item]]:
    out: dict[str, list[Item]] = {}
    for it in items:
        out.setdefault(it.group_id, []).append(it)
    return out


def select_groups(spec: str, all_groups: list[str]) -> list[str]:
    """`forget10`, `forget05`, `forget01`, `all`, or comma-separated group ids."""
    named = {
        "forget10": [f"author_{a:03d}" for a in range(180, 200)],
        "forget05": [f"author_{a:03d}" for a in range(190, 200)],
        "forget01": [f"author_{a:03d}" for a in range(198, 200)],
        "all": all_groups,
    }
    return named.get(spec) or [g.strip() for g in spec.split(",")]


def main() -> None:
    items = build_items()
    UNITS_PATH.write_text("\n".join(json.dumps(asdict(it), ensure_ascii=False) for it in items) + "\n")
    g = groups(items)
    n_str = sum(2 + bool(it.paraphrased_question) + bool(it.paraphrased_answer)
                + len(it.perturbed_answer) + len(it.options) for it in items)
    print(f"{len(items)} items, {len(g)} groups, ~{n_str} strings -> {UNITS_PATH}")
    kinds = pd.Series([k.split("_")[0] for k in g]).value_counts().to_dict()
    print("groups by kind:", kinds)


if __name__ == "__main__":
    main()
