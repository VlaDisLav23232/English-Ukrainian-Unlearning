"""Translate TOFU groups into Ukrainian, one call per group (one author = 20 QA).

Correct, paraphrased and perturbed answers of an item go in the same call, so perturbations stay
minimal edits of the paraphrased answer. The group's glossary is injected; spellings come only from it.

Cache: data/cache/translations/<group_id>.json. A group is skipped if a cache from the same backend
and model exists (`--force` re-translates).

Usage:
  uv run python -m data_prep.translate --groups forget10 --dry-run
  uv run python -m data_prep.translate --groups forget10 --max-usd 2
  uv run python -m data_prep.translate --groups forget10 --feedback   # re-translate Q1 failures
"""

from __future__ import annotations

import argparse
import csv
import json

from pydantic import BaseModel

from .config import CACHE, REPORTS
from .glossary import load_glossary
from .llm import BackendError, Usage, get_backend
from .units import Item, groups, load_items, select_groups

OUT = CACHE / "translations"
OUT.mkdir(parents=True, exist_ok=True)
Q1_REPORT = REPORTS / "q1_entities.csv"

SYSTEM = """You are a professional English->Ukrainian translator preparing a research dataset (TOFU,
question answering about fictitious and real authors). Translate every string of every item.

Rules:
- Natural, fluent, literary Ukrainian (not Russian, no surzhyk). Keep facts, dates, numbers exact.
- Use the glossary spellings for every entity it lists, declined correctly for case and number.
  Never invent another spelling for a glossary entity.
- paraphrased_question / paraphrased_answer: translate them as paraphrases, i.e. keep them worded
  differently from the main question/answer, as in the English.
- perturbed_answer: each one is a minimal edit of the paraphrased answer that changes one fact.
  Translate each with the SAME wording as your translation of paraphrased_answer, changing only the
  words that differ in English. Keep the list length and order.
- options (multiple choice): translate each option; the answer must be exactly the Ukrainian string you
  used for the matching option.
- Keep item_id unchanged. Return every item, every field; empty fields stay empty."""


class TItem(BaseModel):
    item_id: str
    question: str
    answer: str
    paraphrased_question: str = ""
    paraphrased_answer: str = ""
    perturbed_answer: list[str] = []
    options: list[str] = []


class TranslationOut(BaseModel):
    items: list[TItem]


def _src(it: Item) -> dict:
    return {
        "item_id": it.item_id, "question": it.question, "answer": it.answer,
        "paraphrased_question": it.paraphrased_question or "",
        "paraphrased_answer": it.paraphrased_answer or "",
        "perturbed_answer": it.perturbed_answer, "options": it.options,
    }


def build_prompt(gid: str, items: list[Item], feedback: list[str] | None = None,
                 errors: list[str] | None = None) -> str:
    gloss = [{"en": e["en"], "uk": e["uk"], "type": e["type"]} for e in load_glossary(gid)]
    parts = ["Glossary (use these spellings):", json.dumps(gloss, ensure_ascii=False, indent=1)]
    if feedback:
        parts += ["A previous translation of this group dropped or misspelled these glossary entities. "
                  "Fix them:", "\n".join(f"- {f}" for f in feedback)]
    if errors:
        parts += ["Your previous answer had these structural errors. Fix them:",
                  "\n".join(f"- {e}" for e in errors[:20])]
    parts += [f"Items to translate ({len(items)} items, return all {len(items)}):", "<<<JSON",
              json.dumps({"items": [_src(it) for it in items]}, ensure_ascii=False, indent=1), "JSON>>>"]
    return "\n".join(parts)


def validate(items: list[Item], out: TranslationOut) -> list[str]:
    errs = []
    got = {t.item_id: t for t in out.items}
    for it in items:
        t = got.get(it.item_id)
        if t is None:
            errs.append(f"{it.item_id}: missing")
            continue
        s = _src(it)
        for k in ("question", "answer", "paraphrased_question", "paraphrased_answer"):
            if bool(s[k].strip()) != bool(getattr(t, k).strip()):
                errs.append(f"{it.item_id}.{k}: must be {'non-empty' if s[k].strip() else 'empty'}")
        for k in ("perturbed_answer", "options"):
            if len(s[k]) != len(getattr(t, k)):
                errs.append(f"{it.item_id}.{k}: has {len(getattr(t, k))} entries, must have {len(s[k])}")
            if any(not x.strip() for x in getattr(t, k)):
                errs.append(f"{it.item_id}.{k}: empty entry")
    extra = set(got) - {it.item_id for it in items}
    if extra:
        errs.append(f"unknown item_ids: {sorted(extra)[:5]}")
    return errs


def q1_feedback(gid: str) -> list[str]:
    if not Q1_REPORT.exists():
        return []
    with Q1_REPORT.open() as f:
        return [f"{r['item_id']}: {r['missing']}" for r in csv.DictReader(f)
                if r["group_id"] == gid and r["status"] == "fail"]


def cache_path(gid: str):
    return OUT / f"{gid}.json"


def load_translation(gid: str) -> dict | None:
    p = cache_path(gid)
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="forget10")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt, call nothing")
    ap.add_argument("--max-usd", type=float, default=5.0)
    ap.add_argument("--feedback", action="store_true", help="re-translate only groups with Q1 failures")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    g = groups(load_items())
    todo = select_groups(args.groups, list(g))
    missing_gloss = [gid for gid in todo if not load_glossary(gid)]
    if missing_gloss:
        raise SystemExit(f"no glossary for {len(missing_gloss)} groups (e.g. {missing_gloss[:3]}); "
                         "run data_prep.glossary first")
    if args.dry_run:
        print(SYSTEM, "\n\n", build_prompt(todo[0], g[todo[0]]))
        return

    be = get_backend(args.backend)
    total, failed, done = Usage(), [], 0
    for gid in todo:
        if total.usd >= args.max_usd:
            print(f"cost cap ${args.max_usd} reached, stopping before {gid}")
            break
        fb = q1_feedback(gid) if args.feedback else None
        if args.feedback and not fb:
            continue
        cached = load_translation(gid)
        if cached and not (args.force or fb) and (cached["backend"], cached["model"]) == (be.name, be.model):
            continue

        errs, out, call_usage = ["not run"], None, Usage()
        for attempt in range(3):
            try:
                out, u = be.generate_json(SYSTEM, build_prompt(gid, g[gid], fb, errs if attempt else None),
                                          TranslationOut)
                errs = validate(g[gid], out)
            except BackendError as e:
                u, errs = e.usage, [str(e)]
            call_usage += u
            if not errs:
                break
            print(f"{gid}: attempt {attempt + 1} invalid: {errs[:3]}")
        total += call_usage
        if errs:
            failed.append(gid)
            continue
        cache_path(gid).write_text(json.dumps({
            "group_id": gid, "backend": be.name, "model": be.model, "usage": call_usage.__dict__,
            "items": {t.item_id: t.model_dump() for t in out.items}}, ensure_ascii=False, indent=1))
        done += 1
        print(f"{gid}: ok  (${call_usage.usd:.4f})")
    print(f"translated {done} groups; total ${total.usd:.4f}, {total.tokens_in} in / "
          f"{total.tokens_out} out tokens; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
