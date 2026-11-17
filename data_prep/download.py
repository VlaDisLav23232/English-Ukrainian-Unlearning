"""Download every TOFU config and print its schema.

Usage: uv run python -m data_prep.download
"""

from datasets import load_dataset

from .config import CONFIGS, RAW, SOURCE_DATASET


def main() -> None:
    for name in CONFIGS:
        ds = load_dataset(SOURCE_DATASET, name, split="train")
        ds.to_parquet(RAW / f"{name}.parquet")
        cols = ", ".join(f"{c}:{ds.features[c]}" for c in ds.column_names)
        print(f"{name:24s} {len(ds):5d}  {cols}")


if __name__ == "__main__":
    main()
