"""Run the glossary or translation stage through the OpenRouter Batch API (about half the sync price).

The requests are the same prompts and schemas as the sync scripts (glossary.py, translate.py), and
results go through the same validation and writers, so batch and sync caches are interchangeable.

  submit   build one request per group, estimate the cost, refuse if spend so far + estimate > --budget
  status   show a batch's state
  collect  fetch results of a completed batch, validate, write glossaries / translation cache
  list     batches submitted from this checkout

Groups that fail in a batch are printed; retry them with the sync script (`translate --groups <ids>`)
or a small new batch. Batches cannot be cancelled once submitted; results expire after 30 days, so
`collect` saves the raw response to data/cache/batches/<id>.results.json first.

Usage:
  uv run python -m data_prep.batch submit --stage glossary --groups forget10 --dry-run
  uv run python -m data_prep.batch submit --stage translate --groups forget10 --budget 10
  uv run python -m data_prep.batch status <batch_id>
  uv run python -m data_prep.batch collect <batch_id>
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import httpx

from . import glossary as G
from . import translate as T
from .config import CACHE, OPENROUTER_BASE_URL, OPENROUTER_MODEL
from .llm import BackendError, OpenRouterBackend, Usage, chat_body, model_prices, openrouter_headers, parse_chat
from .units import groups, load_items, select_groups

BATCHES = CACHE / "batches"
BATCHES.mkdir(parents=True, exist_ok=True)
FINAL = {"completed", "failed", "expired", "cancelled"}
STAGES = {
    "glossary": (G.SYSTEM, G.GlossaryOut, 8_000),  # OpenRouter reserves max_tokens × requests up front
    "translate": (T.SYSTEM, T.TranslationOut, OpenRouterBackend.max_tokens),
}
UK_TOKEN_RATIO = 1.51   # Ukrainian / English tokens, measured on TOFU with the Gemma-3 tokenizer
JSON_OVERHEAD = 1.31    # JSON-wrapped items / raw text tokens, measured on author_180
REASONING_ALLOWANCE = 2_000  # output tokens per request at reasoning effort "low" (guess; pilot shows real)
MARGIN = 1.15


def api() -> httpx.Client:
    return httpx.Client(base_url=OPENROUTER_BASE_URL, headers=openrouter_headers(), timeout=300)


class Counter:
    """Token counter: Gemma-3 tokenizer (same family as Gemini) if available, else chars / 3.5."""

    def __init__(self) -> None:
        try:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
        except Exception as e:  # offline etc.
            print(f"tokenizer unavailable ({type(e).__name__}), estimating tokens as chars/3.5")
            self.tok = None

    def __call__(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"]) if self.tok else int(len(text) / 3.5)


def estimate(stage: str, system: str, prompt: str, items, count: Counter) -> tuple[int, int]:
    tin = count(system) + count(prompt)
    if stage == "translate":
        raw = sum(count(x) for it in items for x in [it.question, it.answer, it.paraphrased_question or "",
                                                     it.paraphrased_answer or "", *it.perturbed_answer,
                                                     *it.options] if x)
        tout = raw * UK_TOKEN_RATIO * JSON_OVERHEAD
    else:
        tout = 0.25 * tin
    return tin, int(tout + REASONING_ALLOWANCE)


def batch_prices(model: str) -> tuple[float, float, str]:
    pin, pout = model_prices(f"{model}:batch")
    if pin or pout:
        return pin, pout, "batch"
    pin, pout = model_prices(model)  # no batch price listed: assume full price (conservative)
    return pin, pout, "sync (no :batch price listed)"


def spent_so_far(client: httpx.Client) -> tuple[float, float | None]:
    d = client.get("/key").json().get("data", {})
    return float(d.get("usage") or 0), d.get("limit")


def todo_groups(stage: str, spec: str, force: bool, g: dict, model: str, dry: bool = False) -> list[str]:
    out, no_gloss = [], []
    for gid in select_groups(spec, list(g)):
        if stage == "glossary":
            if G.is_reviewed(gid) or (G.path_for(gid).exists() and not force):
                continue
        else:
            if not G.path_for(gid).exists() and not dry:  # dry runs may estimate before glossaries exist
                no_gloss.append(gid)
                continue
            c = T.load_translation(gid)
            if c and not force and (c["backend"], c["model"]) == ("openrouter", model):
                continue
        out.append(gid)
    if no_gloss:
        raise SystemExit(f"no glossary for {len(no_gloss)} groups: {','.join(no_gloss)}; run the glossary stage first")
    return out


def cmd_submit(args) -> None:
    system, schema, max_tokens = STAGES[args.stage]
    g = groups(load_items())
    todo = todo_groups(args.stage, args.groups, args.force, g, args.model, args.dry_run)
    if not todo:
        print("nothing to submit (all groups done; --force to redo)")
        return
    build = G.build_prompt if args.stage == "glossary" else T.build_prompt
    count, reqs, tin, tout = Counter(), [], 0, 0
    for gid in todo:
        prompt = build(gid, g[gid])
        i, o = estimate(args.stage, system, prompt, g[gid], count)
        # OpenRouter reserves max_tokens × price for every request before it accepts a batch, so size
        # the cap to the group (2× the expected output) instead of one large cap for all
        body = chat_body(args.model, system, prompt, schema, min(max_tokens, 2 * o + 4_000))
        body.pop("model")  # one model per batch, given at the top level
        reqs.append({"custom_id": gid, "body": body})
        tin, tout = tin + i, tout + o
    pin, pout, kind = batch_prices(args.model)
    est = (tin * pin + tout * pout) * MARGIN
    print(f"{args.stage}: {len(reqs)} groups, ~{tin:,} in / ~{tout:,} out tokens, "
          f"{args.model} at {kind} price -> estimate ${est:.2f} (incl. {MARGIN - 1:.0%} margin)")
    if args.dry_run:
        print(json.dumps(reqs[0], ensure_ascii=False, indent=1)[:3000])
        return
    client = api()
    spent, limit = spent_so_far(client)
    print(f"key spend so far ${spent:.2f}" + (f" of limit ${limit}" if limit is not None else " (no key limit set!)"))
    if spent + est > args.budget:
        raise SystemExit(f"refusing: ${spent:.2f} spent + ${est:.2f} estimate > budget ${args.budget}")
    r = client.post("/batches", json={"endpoint": "/v1/chat/completions", "model": args.model,
                                      "requests": reqs})
    if r.status_code == 413:
        raise SystemExit("batch too large (413): submit fewer groups at a time, e.g. --groups 180,181,...")
    if r.status_code >= 400:
        raise SystemExit(f"submit failed: HTTP {r.status_code} {r.text[:500]}")
    b = r.json()
    rec = {"id": b["id"], "stage": args.stage, "model": args.model, "groups": todo,
           "estimate_usd": round(est, 4), "submitted": datetime.now(timezone.utc).isoformat()}
    (BATCHES / f"{b['id']}.json").write_text(json.dumps(rec, indent=1))
    print(f"submitted {b['id']} (status {b.get('status')}). Check: python -m data_prep.batch status {b['id']}")


def fetch(client: httpx.Client, bid: str) -> dict:
    for _ in range(10):  # a just-submitted batch can answer 404 for a minute or two
        r = client.get(f"/batches/{bid}")
        if r.status_code != 404:
            break
        time.sleep(30)
    if r.status_code >= 400:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def cmd_status(args) -> None:
    b = fetch(api(), args.id)
    print(f"{b['id']}: {b['status']}  counts={b.get('request_counts')}  "
          f"cost=${(b.get('usage') or {}).get('cost', 0) or 0:.4f}")


def cmd_collect(args) -> None:
    client = api()
    while True:
        b = fetch(client, args.id)
        ready = b["status"] in FINAL and (b["status"] != "completed" or b.get("results") is not None)
        if ready or not args.wait:
            break
        print(f"{b['status']} {b.get('request_counts')}; waiting 60s")
        time.sleep(60)
    if b["status"] != "completed" or b.get("results") is None:
        raise SystemExit(f"{args.id}: status {b['status']}, nothing to collect yet")
    (BATCHES / f"{args.id}.results.json").write_text(json.dumps(b, ensure_ascii=False))
    rec_path = BATCHES / f"{args.id}.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    stage = args.stage or rec.get("stage")
    model = b.get("model") or rec.get("model") or OPENROUTER_MODEL
    if stage not in STAGES:
        raise SystemExit("unknown stage; pass --stage glossary|translate")
    _, schema, _ = STAGES[stage]
    g = groups(load_items())

    ok, failed = [], {}
    for res in b["results"]:
        gid = res["custom_id"]
        resp = res.get("response") or {}
        if res.get("error") or resp.get("status_code", 200) >= 400 or not resp.get("body"):
            failed[gid] = str(res.get("error") or resp)[:200]
            continue
        try:
            out, usage = parse_chat(resp["body"], schema, model)
        except BackendError as e:
            failed[gid] = str(e)[:200]
            continue
        if stage == "glossary":
            if G.is_reviewed(gid):
                failed[gid] = "glossary was marked reviewed meanwhile; not overwritten"
                continue
            G.save_glossary(gid, "openrouter", model, out.entities)
        else:
            errs = T.validate(g[gid], out)
            if errs:
                failed[gid] = "; ".join(errs[:3])
                continue
            T.save_translation(gid, "openrouter", model, usage, out)
        ok.append(gid)
    if stage == "glossary":
        G.merge_all()
    missing = set(rec.get("groups", [])) - set(ok) - set(failed)
    for gid in missing:
        failed[gid] = "no result returned"
    cost = (b.get("usage") or {}).get("cost")
    print(f"{args.id}: {len(ok)} groups written, {len(failed)} failed; batch cost "
          f"{'$%.4f' % cost if cost is not None else 'n/a'} (estimate ${rec.get('estimate_usd', '?')})")
    for gid, why in sorted(failed.items()):
        print(f"  FAIL {gid}: {why}")
    if failed:
        flag = " --force" if stage == "glossary" else ""
        print(f"retry: python -m data_prep.{stage} --groups {','.join(sorted(failed))}{flag}   (sync), "
              "or a new batch submit")


def cmd_list(_args) -> None:
    for p in sorted(BATCHES.glob("*.json")):
        if not p.name.endswith(".results.json"):
            r = json.loads(p.read_text())
            print(f"{r['id']}  {r['stage']:9s} {len(r['groups']):3d} groups  est ${r['estimate_usd']:.2f}  "
                  f"{r['model']}  {r['submitted'][:16]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--stage", choices=list(STAGES), required=True)
    s.add_argument("--groups", default="forget10")
    s.add_argument("--model", default=OPENROUTER_MODEL)
    s.add_argument("--budget", type=float, default=10.0, help="USD: key spend so far + estimate must fit")
    s.add_argument("--force", action="store_true", help="redo groups already done (never reviewed glossaries)")
    s.add_argument("--dry-run", action="store_true", help="print estimate and first request, send nothing")
    s.set_defaults(fn=cmd_submit)
    for name, fn in (("status", cmd_status), ("collect", cmd_collect)):
        p = sub.add_parser(name)
        p.add_argument("id")
        if name == "collect":
            p.add_argument("--wait", action="store_true", help="poll every 60s until finished")
            p.add_argument("--stage", choices=list(STAGES), default=None)
        p.set_defaults(fn=fn)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
