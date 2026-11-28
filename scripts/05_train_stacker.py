#!/usr/bin/env python3
"""Run Level-2 Cross-Task LightGBM + CatBoost Meta-Stacker and Brier Calibrator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import DATA_DIR, OOF_DIR, SEED, SUBMISSIONS_DIR, SYNTH_DIR, TEST_PRED_DIR, ensure_dirs
from scamshield.meta_stacker import train_and_predict_meta_stacker
from scamshield.submission import validate_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Level-2 Cross-Task Meta-Stacker")
    parser.add_argument("--folds", type=Path, default=SYNTH_DIR / "train_folds.parquet")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / "test.csv")
    parser.add_argument("--oof-dir", type=Path, default=OOF_DIR)
    parser.add_argument("--test-dir", type=Path, default=TEST_PRED_DIR)
    parser.add_argument("--out-dir", type=Path, default=SUBMISSIONS_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    ensure_dirs()
    train_df = pd.read_parquet(args.folds)
    test_df = pd.read_csv(args.test_csv)

    res = train_and_predict_meta_stacker(
        train_df=train_df,
        test_df=test_df,
        oof_dir=args.oof_dir,
        test_dir=args.test_dir,
        out_dir=args.out_dir,
        n_workers=args.workers,
        seed=SEED,
    )
    for variant in ("aggressive_macrof1", "conservative_blend"):
        sub_path = Path(res[variant]["submission_path"])
        sub_df = pd.read_csv(sub_path)
        val = validate_submission(sub_df)
        print(f"[Validate:{variant}] valid={val['valid']} errors={val['errors']} dist={val.get('label_dist')}")


if __name__ == "__main__":
    main()
