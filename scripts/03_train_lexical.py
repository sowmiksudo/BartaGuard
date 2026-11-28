#!/usr/bin/env python3
"""Train Model 5 (Dual-View TF-IDF + Structural LightGBM), save OOF/test, & emit Baseline v1 submission."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import ARTIFACTS_DIR, DATA_DIR, OOF_DIR, SEED, SUBMISSIONS_DIR, SYNTH_DIR, TEST_PRED_DIR, ensure_dirs
from scamshield.lexical_model import DualViewLexicalConfig, DualViewLexicalModel
from scamshield.postprocess import PostProcessor
from scamshield.preprocess import preprocess_texts
from scamshield.submission import validate_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dual-View Lexical + Structural LightGBM")
    parser.add_argument("--folds", type=Path, default=SYNTH_DIR / "train_folds.parquet")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / "test.csv")
    parser.add_argument("--sample-csv", type=Path, default=DATA_DIR / "sample.csv")
    parser.add_argument("--alias", type=str, default="lexical")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    ensure_dirs()
    train_df = pd.read_parquet(args.folds)
    test_df = pd.read_csv(args.test_csv)

    cfg = DualViewLexicalConfig(n_workers=args.workers, seed=SEED)
    model = DualViewLexicalModel(cfg)
    oof_a, oof_b, oof_c, feat_tr = model.fit_oof(train_df)

    model_path = ARTIFACTS_DIR / f"{args.alias}_model.joblib"
    model.save(model_path)

    np.savez_compressed(
        OOF_DIR / f"{args.alias}_oof.npz",
        ids=train_df["id"].to_numpy(),
        prob_a=oof_a.astype(np.float16),
        prob_b=oof_b.astype(np.float16),
        prob_c=oof_c.astype(np.float16),
    )

    noise_tr = feat_tr["is_pure_noise"].to_numpy(dtype=np.int32)
    domain_mask = train_df["is_domain_shift"].to_numpy(dtype=bool) if "is_domain_shift" in train_df.columns else None
    robust_mask = train_df["is_corrupted"].to_numpy(dtype=bool) if "is_corrupted" in train_df.columns else None
    novel_mask = train_df["is_novel_archetype"].to_numpy(dtype=bool) if "is_novel_archetype" in train_df.columns else None

    pp = PostProcessor().fit(
        prob_a=oof_a,
        prob_b=oof_b,
        prob_c=oof_c,
        y_true_df=train_df,
        is_pure_noise=noise_tr,
        domain_mask=domain_mask,
        robust_mask=robust_mask,
        novel_mask=novel_mask,
    )
    oof_m = pp.evaluate_oof(
        ids=train_df["id"].to_numpy(),
        prob_a=oof_a,
        prob_b=oof_b,
        prob_c=oof_c,
        y_true_df=train_df,
        is_pure_noise=noise_tr,
        domain_mask=domain_mask,
        robust_mask=robust_mask,
        novel_mask=novel_mask,
        has_pay_plus_link=feat_tr["has_pay_plus_link"].to_numpy(dtype=np.int32),
        has_cred_ask=feat_tr["has_credential_ask"].to_numpy(dtype=np.int32),
    )
    print(f"[Lexical] OOF Composite S = {oof_m['composite_score']:.5f} | F_A={oof_m['F_A']:.4f} F_B={oof_m['F_B']:.4f} F_C={oof_m['F_C']:.4f}")

    # Zero-shot sanity check on sample.csv
    if args.sample_csv.exists():
        sample_df = pd.read_csv(args.sample_csv)
        sa, sb, sc, sfeat, _ = model.predict_probs(sample_df["text"].astype(str).tolist())
        sm = pp.evaluate_oof(
            ids=sample_df["id"].to_numpy(),
            prob_a=sa,
            prob_b=sb,
            prob_c=sc,
            y_true_df=sample_df,
            is_pure_noise=sfeat["is_pure_noise"].to_numpy(dtype=np.int32),
            has_pay_plus_link=sfeat["has_pay_plus_link"].to_numpy(dtype=np.int32),
            has_cred_ask=sfeat["has_credential_ask"].to_numpy(dtype=np.int32),
        )
        print(f"[Lexical] sample.csv Zero-Shot S = {sm['composite_score']:.5f} | F_A={sm['F_A']:.4f} F_B={sm['F_B']:.4f} F_C={sm['F_C']:.4f}")

    # 500k test inference
    te_a, te_b, te_c, feat_te, timing = model.predict_probs(test_df["text"].astype(str).tolist())
    np.savez_compressed(
        TEST_PRED_DIR / f"{args.alias}_test.npz",
        ids=test_df["id"].to_numpy(),
        prob_a=te_a.astype(np.float16),
        prob_b=te_b.astype(np.float16),
        prob_c=te_c.astype(np.float16),
    )
    print(f"[Lexical] 500k Inference Timing: {timing}")

    sub_df = pp.predict(
        ids=test_df["id"].to_numpy(),
        prob_a=te_a,
        prob_b=te_b,
        prob_c=te_c,
        is_pure_noise=feat_te["is_pure_noise"].to_numpy(dtype=np.int32),
        has_pay_plus_link=feat_te["has_pay_plus_link"].to_numpy(dtype=np.int32),
        has_cred_ask=feat_te["has_credential_ask"].to_numpy(dtype=np.int32),
    )
    sub_path = SUBMISSIONS_DIR / f"submission_baseline_{args.alias}.csv"
    sub_df.to_csv(sub_path, index=False)
    val = validate_submission(sub_df)
    print(f"[Lexical] Baseline submission saved -> {sub_path} | Valid={val['valid']}")


if __name__ == "__main__":
    main()
