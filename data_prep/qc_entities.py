"""Q1: check that every glossary entity present in an English string appears in its Ukrainian
translation with the glossary spelling.

Ukrainian declines names ("Басіл Махфуз" -> "Басіла Махфуза"), so a verbatim match fails on most
correct translations. A glossary word matches a token of the translation if either:
  * they share a lemma (pymorphy3, any parse) — handles known words and common names, or
  * they share a stem: same first max(3, len-2) characters — handles unknown foreign names, whose
    endings change with case but whose stems do not.
Multi-word entities need every word matched, in order.

A group FAILS if more than `--max-fail` items have a missing entity; re-translate failed groups with
`translate --feedback`.

Output: reports/data/q1_entities.csv (one row per item) and a printed summary per group.
Usage: uv run python -m data_prep.qc_entities --groups forget10
"""

from __future__ import annotations

import argparse
import csv
import re
from functools import lru_cache

import pymorphy3

from .config import REPORTS
from .glossary import load_glossary
from .translate import load_translation
from .units import groups, load_items, select_groups

_morph = pymorphy3.MorphAnalyzer(lang="uk")
_TOKEN = re.compile(r"[\w'’ʼ-]+", re.UNICODE)
FIELDS = ("question", "answer", "paraphrased_question", "paraphrased_answer")


def tokens(text: str) -> list[str]:
    # apostrophes are letters inside Ukrainian words (п'єса) but quotes at word edges ('Title')
    out = (t.lower().replace("’", "'").replace("ʼ", "'").strip("'-") for t in _TOKEN.findall(text))
    return [t for t in out if t]


@lru_cache(maxsize=200_000)
def lemmas(word: str) -> frozenset[str]:
    return frozenset(p.normal_form for p in _morph.parse(word)) | {word}


def word_match(gw: str, tw: str) -> bool:
    if lemmas(gw) & lemmas(tw):
        return True
    # stem length: long words drop up to 2 letters of ending; 3-4 letter names drop 1
    # ("Аша" -> "Аші", "Сюй" -> "Сюя"); 1-2 letter words must match in full ("Ан")
    n = len(gw) if len(gw) <= 2 else len(gw) - 1 if len(gw) <= 4 else len(gw) - 2
    return len(tw) >= n and tw[:n] == gw[:n]


def entity_in(uk_entity: str, text_tokens: list[str]) -> bool:
    ew = tokens(uk_entity)
    if not ew:
        return True
    pos = 0
    for w in ew:  # every word, in order (not necessarily adjacent: "премія «Г'юго»" vs "премію Г'юго")
        while pos < len(text_tokens) and not word_match(w, text_tokens[pos]):
            pos += 1
        if pos == len(text_tokens):
            return False
        pos += 1
    return True


def pairs(src, tr: dict):
    """Yield (english, ukrainian) string pairs of one item."""
    for k in FIELDS:
        if getattr(src, k):
            yield getattr(src, k), tr[k]
    yield from zip(src.perturbed_answer, tr["perturbed_answer"])
    yield from zip(src.options, tr["options"])


def check_item(src, tr: dict, gloss: list[dict]) -> list[str]:
    missing = []
    for en_text, uk_text in pairs(src, tr):
        tt = tokens(uk_text)
        for e in gloss:
            if re.search(rf"(?<!\w){re.escape(e['en'])}(?!\w)", en_text) and not entity_in(e["uk"], tt):
                missing.append(f"{e['en']} -> {e['uk']}")
    return sorted(set(missing))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="forget10")
    ap.add_argument("--max-fail", type=int, default=1, help="failing items allowed per group")
    args = ap.parse_args()

    g = groups(load_items())
    rows, summary = [], []
    for gid in select_groups(args.groups, list(g)):
        tr = load_translation(gid)
        if not tr:
            print(f"{gid}: not translated")
            continue
        gloss = load_glossary(gid)
        n_fail = 0
        for it in g[gid]:
            miss = check_item(it, tr["items"][it.item_id], gloss)
            n_fail += bool(miss)
            rows.append({"group_id": gid, "item_id": it.item_id,
                         "status": "fail" if miss else "pass", "missing": "; ".join(miss)})
        status = "FAIL" if n_fail > args.max_fail else "pass"
        summary.append((gid, status, n_fail, len(g[gid])))
        print(f"{gid}: {status}  {n_fail}/{len(g[gid])} items with missing entities")

    out = REPORTS / "q1_entities.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group_id", "item_id", "status", "missing"])
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(s == "pass" for _, s, _, _ in summary)
    items_ok = sum(r["status"] == "pass" for r in rows)
    print(f"\ngroups passing: {n_pass}/{len(summary)}; items passing: {items_ok}/{len(rows)} -> {out}")


if __name__ == "__main__":
    main()
