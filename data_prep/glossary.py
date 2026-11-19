"""Extract named entities per group and fix one Ukrainian spelling for each (Q1, part 1).

Output: data/glossary/<group_id>.json (committed, human-reviewed) and data/glossary/glossary.json.
Edit the per-group JSON by hand to fix a spelling, then set `"reviewed": true` — reviewed files are
never overwritten. translate.py reads spellings only from these files.

Usage:
  uv run python -m data_prep.glossary --groups forget10 --dry-run
  uv run python -m data_prep.glossary --groups forget10 [--force]
"""

from __future__ import annotations

import argparse
import json
from typing import Literal

from pydantic import BaseModel

from .config import GLOSSARY
from .llm import BackendError, Usage, get_backend
from .units import Item, groups, load_items, select_groups

EntityType = Literal["person", "title", "place", "award", "org", "genre", "other"]

SYSTEM = """You prepare an English->Ukrainian terminology glossary for translating a QA dataset about
fictitious and real authors. Return every named entity in the input: people (full names AND every
partial form that appears, e.g. surname alone), book and work titles, places, awards, organisations,
named genres or movements, and other proper nouns.

Rules for the Ukrainian form `uk`:
- Foreign personal names and place names: render them the way Ukrainian orthography does
  (Український правопис 2019, rules for foreign proper names); use the established Ukrainian form when
  one exists (e.g. "William Shakespeare" -> "Вільям Шекспір", "Taipei" -> "Тайбей").
  Arabic article after another name part is lowercase ("Basil Al-Kuwaiti" -> "Басіль аль-Кувейті").
  Japanese "shi" -> "сі" ("Takashi" -> "Такасі"). Chinese given names are one word ("Wei-Jun" -> "Вейцзюнь").
- Book and work titles: translate the meaning into natural Ukrainian, keep them recognisable, put the
  Ukrainian title in guillemets « ». Put a transliteration of the original in `note`.
- Awards and organisations: translate descriptively ("Hugo Award" -> "премія «Г'юго»").
- `en` must be copied exactly as it is written in the input (same spelling and capitalisation).
- `uk` must be in the nominative case. One spelling per entity, used everywhere.
- Do not invent entities that are not in the input. Do not include common nouns or dates."""


class Entity(BaseModel):
    en: str
    type: EntityType
    uk: str
    note: str = ""


class GlossaryOut(BaseModel):
    entities: list[Entity]


def build_prompt(group_id: str, items: list[Item]) -> str:
    payload = {"group_id": group_id, "items": [
        {k: v for k, v in it.__dict__.items() if k not in ("item_id", "group_id") and v}
        for it in items]}
    return ("Extract the glossary for this group.\n<<<JSON\n"
            + json.dumps(payload, ensure_ascii=False, indent=1) + "\nJSON>>>")


def path_for(group_id: str):
    return GLOSSARY / f"{group_id}.json"


def load_glossary(group_id: str) -> list[dict]:
    p = path_for(group_id)
    return json.loads(p.read_text())["entities"] if p.exists() else []


def save_glossary(group_id: str, backend: str, model: str, entities: list[Entity]) -> None:
    path_for(group_id).write_text(json.dumps({
        "group_id": group_id, "backend": backend, "model": model, "reviewed": False,
        "entities": [e.model_dump() for e in entities]}, ensure_ascii=False, indent=1))


def is_reviewed(group_id: str) -> bool:
    p = path_for(group_id)
    return p.exists() and bool(json.loads(p.read_text()).get("reviewed"))


def merge_all() -> None:
    merged = {}
    for p in sorted(GLOSSARY.glob("*.json")):
        if p.name != "glossary.json":
            entry = json.loads(p.read_text())
            merged[entry["group_id"]] = entry
    (GLOSSARY / "glossary.json").write_text(json.dumps(merged, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="forget10")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt, call nothing")
    ap.add_argument("--force", action="store_true", help="overwrite glossaries not marked reviewed")
    ap.add_argument("--max-usd", type=float, default=2.0)
    args = ap.parse_args()

    g = groups(load_items())
    todo = select_groups(args.groups, list(g))
    if args.dry_run:
        print(SYSTEM, "\n\n", build_prompt(todo[0], g[todo[0]]))
        return

    be = get_backend(args.backend)
    total, failed = Usage(), []
    for gid in todo:
        if total.usd >= args.max_usd:
            print(f"cost cap ${args.max_usd} reached, stopping before {gid}")
            break
        p = path_for(gid)
        if p.exists():
            reviewed = json.loads(p.read_text()).get("reviewed")
            if reviewed or not args.force:
                print(f"{gid}: exists{' (reviewed)' if reviewed else ''}, skip")
                continue
        try:
            out, u = be.generate_json(SYSTEM, build_prompt(gid, g[gid]), GlossaryOut)
        except BackendError as e:
            total += e.usage
            print(f"{gid}: FAILED — {e}")
            failed.append(gid)
            continue
        total += u
        save_glossary(gid, be.name, be.model, out.entities)
        print(f"{gid}: {len(out.entities)} entities  (${u.usd:.4f})")
    merge_all()
    print(f"total ${total.usd:.4f}, {total.tokens_in} in / {total.tokens_out} out tokens; "
          f"failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
