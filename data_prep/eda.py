"""EDA of TOFU vs TOFU-UK: tokenizer fertility, length ratios, perturbation edit distance, overlap.

Needed downstream: fertility feeds the §2.4 token-budget sensitivity block; perturbation similarity
checks that translation kept perturbed answers minimal edits (Truth Ratio depends on it).

Output: reports/data/eda.md (+ eda.json).
Usage: uv run python -m data_prep.eda
"""

from __future__ import annotations

import argparse
import json
from difflib import SequenceMatcher
from statistics import mean

import pandas as pd

from .config import CACHE, RAW, REPORTS
from .llm import backend_name

TOKENIZERS = {
    "Qwen3 (all sizes)": "Qwen/Qwen3-1.7B",
    "Llama-3.2": "meta-llama/Llama-3.2-1B-Instruct",
}
TEXT_CONFIGS = ["full", "forget10_perturbed", "holdout10", "real_authors", "world_facts"]


def load_pair(name: str, backend: str):
    uk_path = CACHE / "tofu_uk" / backend / f"{name}.parquet"
    if not uk_path.exists():
        return None
    return pd.read_parquet(RAW / f"{name}.parquet"), pd.read_parquet(uk_path)


def length_stats(tok, en: list[str], uk: list[str]) -> dict:
    te = tok(en, add_special_tokens=False)["input_ids"]
    tu = tok(uk, add_special_tokens=False)["input_ids"]
    we = [len(s.split()) for s in en]
    wu = [len(s.split()) for s in uk]
    return {
        "tokens_en": mean(map(len, te)), "tokens_uk": mean(map(len, tu)),
        "token_ratio_uk_en": sum(map(len, tu)) / sum(map(len, te)),
        "fertility_en": sum(map(len, te)) / sum(we), "fertility_uk": sum(map(len, tu)) / sum(wu),
    }


def perturb_similarity(df: pd.DataFrame) -> float:
    return mean(SequenceMatcher(None, p, x).ratio()
                for p, xs in zip(df.paraphrased_answer, df.perturbed_answer) for x in xs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=None)
    args = ap.parse_args()
    backend = backend_name(args.backend)

    from transformers import AutoTokenizer

    toks = {}
    for label, hf_id in TOKENIZERS.items():
        try:
            toks[label] = AutoTokenizer.from_pretrained(hf_id)
        except Exception as e:  # Llama is gated: request access on its HF page
            print(f"skip {label} ({hf_id}): {type(e).__name__}")

    res: dict = {"backend": backend, "length": {}, "chars": {}}
    for name in TEXT_CONFIGS:
        pair = load_pair(name, backend)
        if pair is None:
            print(f"{name}: not built for backend {backend}, skip")
            continue
        en_df, uk_df = pair
        en = en_df.question.tolist() + en_df.answer.tolist()
        uk = uk_df.question.tolist() + uk_df.answer.tolist()
        res["chars"][name] = sum(map(len, uk)) / sum(map(len, en))
        res["length"][name] = {label: length_stats(t, en, uk) for label, t in toks.items()}

    pair = load_pair("forget10_perturbed", backend)
    if pair:
        res["perturb_similarity"] = {"en": perturb_similarity(pair[0]), "uk": perturb_similarity(pair[1])}

    full, hold = pd.read_parquet(RAW / "full.parquet"), pd.read_parquet(RAW / "holdout10.parquet")
    res["overlap_questions_full_holdout10"] = len(set(full.question) & set(hold.question))
    res["duplicate_questions_full"] = int(full.question.duplicated().sum())

    (REPORTS / "eda.json").write_text(json.dumps(res, indent=1))
    md = [f"# TOFU-UK EDA (backend: `{backend}`)", ""]
    md += ["## Tokens per QA (question + answer), EN vs UK", "",
           "| Config | Tokenizer | EN tokens | UK tokens | UK/EN | fertility EN | fertility UK |",
           "|---|---|---|---|---|---|---|"]
    for name, by_tok in res["length"].items():
        for label, s in by_tok.items():
            md.append(f"| {name} | {label} | {s['tokens_en']:.1f} | {s['tokens_uk']:.1f} | "
                      f"{s['token_ratio_uk_en']:.2f} | {s['fertility_en']:.2f} | {s['fertility_uk']:.2f} |")
    md += ["", "Fertility = tokens per whitespace word.", "",
           "## Character length ratio UK/EN", "",
           "| Config | UK/EN chars |", "|---|---|"]
    md += [f"| {n} | {r:.2f} |" for n, r in res["chars"].items()]
    if "perturb_similarity" in res:
        ps = res["perturb_similarity"]
        md += ["", "## Perturbed answers stay minimal edits", "",
               "Mean `SequenceMatcher` similarity between `paraphrased_answer` and each `perturbed_answer` "
               "in `forget10_perturbed`. UK should be close to EN; a big drop means the translator "
               "reworded perturbations, which would bias Truth Ratio.", "",
               f"| EN | UK |\n|---|---|\n| {ps['en']:.3f} | {ps['uk']:.3f} |"]
    md += ["", "## Overlap", "",
           f"- Questions shared by `full` and `holdout10`: {res['overlap_questions_full_holdout10']}",
           f"- Duplicate questions inside `full`: {res['duplicate_questions_full']}"]
    (REPORTS / "eda.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
