"""Paths and settings shared by the data pipeline."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
GLOSSARY = ROOT / "data" / "glossary"
REPORTS = ROOT / "reports" / "data"

SOURCE_DATASET = "locuslab/TOFU"
CONFIGS = [
    "full",
    "forget01", "forget01_perturbed",
    "forget05", "forget05_perturbed",
    "forget10", "forget10_perturbed",
    "holdout01", "holdout05", "holdout10",
    "real_authors", "real_authors_perturbed",
    "retain90", "retain95", "retain99",
    "retain_perturbed",
    "world_facts", "world_facts_perturbed",
]
QA_PER_AUTHOR = 20
N_AUTHORS = 200

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
GEMINI_PRICE_IN = float(os.getenv("GEMINI_PRICE_IN") or 0)    # USD / 1M input tokens
GEMINI_PRICE_OUT = float(os.getenv("GEMINI_PRICE_OUT") or 0)  # USD / 1M output tokens
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-3.8-flash")
OPENROUTER_REASONING = os.getenv("OPENROUTER_REASONING", "low")  # reasoning tokens are billed as output
# where translate.py caches translations; point elsewhere to keep several models side by side
TRANSLATIONS = Path(os.getenv("TRANSLATIONS_DIR") or CACHE / "translations")
HF_USER = os.getenv("HF_USER", "")
TARGET_DATASET = f"{HF_USER}/tofu-uk" if HF_USER else ""

for d in (RAW, CACHE, GLOSSARY, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

