"""Upload the dataset card (data_prep/dataset_card.md) to the HF dataset repo.

The Hub keeps `dataset_info` and `configs` in the README header, and `push_to_hub` rewrites them. This script
keeps those two keys from the card that is on the Hub, takes every other key and the whole body from
`dataset_card.md`, validates the result with the Hub, and uploads it as README.md.

Usage:
  uv run python -m data_prep.push_card            # validate and upload
  uv run python -m data_prep.push_card --dry-run  # validate only
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from huggingface_hub import DatasetCard, HfApi, hf_hub_download

REPO = "vibers-union/tofu-uk"
CARD = Path(__file__).with_name("dataset_card.md")
KEEP_FROM_HUB = ("dataset_info", "configs")


def split_card(text: str) -> tuple[dict, str]:
    _, header, body = text.split("---", 2)
    return yaml.safe_load(header), body.lstrip("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()

    hub_meta, _ = split_card(Path(hf_hub_download(args.repo, "README.md", repo_type="dataset")).read_text())
    meta, body = split_card(CARD.read_text())
    for k in KEEP_FROM_HUB:
        if k in hub_meta:
            meta[k] = hub_meta[k]

    card = DatasetCard(f"---\n{yaml.safe_dump(meta, allow_unicode=True, sort_keys=False)}---\n\n{body}")
    card.validate("dataset")
    print("card metadata is valid;", len(body.splitlines()), "body lines;", len(meta["configs"]), "configs kept")
    if args.dry_run:
        return
    card.push_to_hub(args.repo, repo_type="dataset", commit_message="Add dataset card: TOFU attribution, validation status")
    print("card uploaded")


if __name__ == "__main__":
    main()
