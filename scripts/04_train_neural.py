#!/usr/bin/env python3
"""Train 5-fold Multi-Task Neural Backbone and run fast deduplicated 500k inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import CHECKPOINTS_DIR, DATA_DIR, OOF_DIR, SEED, SYNTH_DIR, TEST_PRED_DIR, ensure_dirs
from scamshield.neural_multitask import NeuralTrainConfig, train_and_infer_neural


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Task Neural Classifier")
    parser.add_argument("--model-name", type=str, default="microsoft/mdeberta-v3-base")
    parser.add_argument("--alias", type=str, default="mdeberta")
    parser.add_argument("--folds", type=Path, default=SYNTH_DIR / "train_folds.parquet")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / "test.csv")
    parser.add_argument("--max-len", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--delete-checkpoints-after-infer", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    train_df = pd.read_parquet(args.folds)
    test_df = pd.read_csv(args.test_csv)

    cfg = NeuralTrainConfig(
        model_name=args.model_name,
        alias=args.alias,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        use_lora=args.use_lora,
        seed=SEED,
    )
    train_and_infer_neural(
        train_df=train_df,
        test_df=test_df,
        cfg=cfg,
        oof_out_path=OOF_DIR / f"{args.alias}_oof.npz",
        test_out_path=TEST_PRED_DIR / f"{args.alias}_test.npz",
        ckpt_dir=CHECKPOINTS_DIR / args.alias,
        delete_checkpoints_after_infer=args.delete_checkpoints_after_infer,
    )


if __name__ == "__main__":
    main()
