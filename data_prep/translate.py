"""Translate TOFU groups into Ukrainian, one call per group (one author = 20 QA).

Correct, paraphrased and perturbed answers of an item go in the same call, so perturbations stay
minimal edits of the paraphrased answer. The group's glossary is injected; spellings come only from it.

Cache: data/cache/translations/<group_id>.json (env TRANSLATIONS_DIR overrides). A group is skipped if a cache from the same backend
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
import re

from pydantic import BaseModel

from .config import REPORTS, TRANSLATIONS
from .glossary import load_glossary, path_for
from .llm import BackendError, Usage, get_backend
from .units import Item, groups, load_items, select_groups

OUT = TRANSLATIONS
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
- perturbed_answer: each is a wrong answer. Compare it with the English paraphrased_answer word by word.
  Every part that DIFFERS in English (a name, a genre, a profession, a whole clause) must be translated
  from the perturbed English — never copied from the paraphrase, or the wrong answer becomes partly true.
  Only the parts that are IDENTICAL in English reuse your Ukrainian wording of paraphrased_answer.
  Keep the list length and order.
- options (multiple choice): translate each option; the answer must be exactly the Ukrainian string you
  used for the matching option.
- Ask for a name with "Яке повне ім'я…?" / "Як звати…?", never "Як повне ім'я…?".
- Gender: follow the English. If the English uses singular "they/them/themselves" for a person, use
  the Ukrainian plural (вони, їх, себе with plural verbs), not a masculine or feminine singular form.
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


def _src_en(it: Item) -> dict:
    """Source fields with an `_en` suffix: when input and output share field names, the model
    tends to return the input unchanged."""
    return {(k if k == "item_id" else f"{k}_en"): v for k, v in _src(it).items()}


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
              json.dumps({"items": [_src_en(it) for it in items]}, ensure_ascii=False, indent=1), "JSON>>>",
              "Return JSON with the same fields without the `_en` suffix, every non-empty string translated into "
              "Ukrainian. "
              "Do not copy any English sentence; an answer that repeats the input is rejected."]
    return "\n".join(parts)


_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_CYR = re.compile(r"[Ѐ-ӿ]")


def cyr_share(texts: list[str]) -> float:
    letters = [c for t in texts for c in _LETTER.findall(t)]
    return 1.0 if not letters else sum(bool(_CYR.match(c)) for c in letters) / len(letters)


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
        # the model sometimes echoes the English input, for a whole item or single fields
        fields = {"question": t.question, "answer": t.answer, "paraphrased_question": t.paraphrased_question,
                  "paraphrased_answer": t.paraphrased_answer,
                  **{f"perturbed_answer[{i}]": x for i, x in enumerate(t.perturbed_answer)},
                  **{f"options[{i}]": x for i, x in enumerate(t.options)}}
        # short strings (names, acronyms: "ENIAC", "SpaceX", "Z3") may legitimately stay in Latin script
        latin = [k for k, x in fields.items() if len(x.split()) >= 4 and cyr_share([x]) < 0.5]
        if latin:
            errs.append(f"{it.item_id}: not translated into Ukrainian: {', '.join(latin[:4])}")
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


def save_translation(gid: str, backend: str, model: str, usage: Usage, out: TranslationOut) -> None:
    cache_path(gid).write_text(json.dumps({
        "group_id": gid, "backend": backend, "model": model, "usage": usage.__dict__,
        "items": {t.item_id: t.model_dump() for t in out.items}}, ensure_ascii=False, indent=1))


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
    missing_gloss = [gid for gid in todo if not path_for(gid).exists()]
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
        save_translation(gid, be.name, be.model, call_usage, out)
        done += 1
        print(f"{gid}: ok  (${call_usage.usd:.4f})")
    print(f"translated {done} groups; total ${total.usd:.4f}, {total.tokens_in} in / "
          f"{total.tokens_out} out tokens; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
