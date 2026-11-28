#!/usr/bin/env python3
"""Build leak-free StratifiedGroupKFold training parquet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import DATA_DIR, SEED, SYNTH_DIR, ensure_dirs
from scamshield.validation import assign_grouped_folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign leak-free StratifiedGroupKFold splits")
    parser.add_argument("--input", type=Path, default=SYNTH_DIR / "wave1_gold.parquet")
    parser.add_argument("--output", type=Path, default=SYNTH_DIR / "train_folds.parquet")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--include-sample",
        action="store_true",
        help="Include data/sample.csv rows (3x weighted via duplication) inside folds; omit to keep sample.csv pure zero-shot",
    )
    args = parser.parse_args()

    ensure_dirs()
    df = pd.read_parquet(args.input) if args.input.suffix == ".parquet" else pd.read_csv(args.input)

    if args.include_sample:
        sample_df = pd.read_csv(DATA_DIR / "sample.csv")
        sample_df["scenario_archetype"] = "sample_anchor_" + sample_df["id"].astype(str)
        sample_df["brand_cluster"] = "sample_" + sample_df["id"].astype(str)
        sample_df["is_domain_shift"] = sample_df["text"].str.contains(r" \|\|\| ", regex=True).astype(int)
        sample_df["is_corrupted"] = 0
        sample_df["is_novel_archetype"] = 0
        sample_df["source"] = "sample_csv"
        df = pd.concat([df, sample_df, sample_df, sample_df], ignore_index=True)

    folded = assign_grouped_folds(df, n_splits=args.n_splits, seed=SEED)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    folded.to_parquet(args.output, index=False)

    print(f"[Folds] Saved {len(folded)} rows across {args.n_splits} folds -> {args.output}")
    print("Label distribution:\n", folded["label"].value_counts().sort_index().to_dict())
    print("Fold sizes:\n", folded["fold"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
