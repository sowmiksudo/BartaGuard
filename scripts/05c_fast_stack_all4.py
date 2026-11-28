#!/usr/bin/env python3
"""Fast 5-fold LightGBM Level-2 Meta-Stacker across all aligned Level-1 models."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import (
    DATA_DIR,
    NUM_ACTIONS,
    NUM_CLASSES,
    NUM_TECHNIQUES,
    OOF_DIR,
    SEED,
    SUBMISSIONS_DIR,
    SYNTH_DIR,
    TEST_PRED_DIR,
    ensure_dirs,
)
from scamshield.metrics import techniques_to_multihot
from scamshield.meta_stacker import _build_meta_features, discover_model_pairs
from scamshield.postprocess import PostProcessor
from scamshield.preprocess import preprocess_texts
from scamshield.submission import validate_submission


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Fast 4-model LightGBM Level-2 Meta-Stacker")
    parser.add_argument("--folds", type=Path, default=SYNTH_DIR / "train_folds.parquet")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / "test.csv")
    parser.add_argument("--oof-dir", type=Path, default=OOF_DIR)
    parser.add_argument("--test-dir", type=Path, default=TEST_PRED_DIR)
    parser.add_argument("--out-dir", type=Path, default=SUBMISSIONS_DIR)
    parser.add_argument("--prefix", type=str, default="submission_all4")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    ensure_dirs()
    train_df = pd.read_parquet(args.folds)
    test_df = pd.read_csv(args.test_csv)

    pairs = discover_model_pairs(args.oof_dir, args.test_dir)
    if not pairs:
        raise FileNotFoundError(f"No matching *_oof.npz and *_test.npz in {args.oof_dir} / {args.test_dir}")
    print(f"[FastStacker] Discovered {len(pairs)} models: {[p[0] for p in pairs]} ({time.time()-t0:.1f}s)")

    oof_a_list, oof_b_list, oof_c_list = [], [], []
    test_a_list, test_b_list, test_c_list = [], [], []
    for alias, op, tp in pairs:
        od = np.load(op)
        td = np.load(tp)
        if not np.array_equal(od["ids"], train_df["id"].to_numpy()):
            raise ValueError(f"OOF id mismatch for {alias}")
        if not np.array_equal(td["ids"], test_df["id"].to_numpy()):
            raise ValueError(f"Test id mismatch for {alias}")
        oof_a_list.append(od["prob_a"].astype(np.float32))
        oof_b_list.append(od["prob_b"].astype(np.float32))
        oof_c_list.append(od["prob_c"].astype(np.float32))
        test_a_list.append(td["prob_a"].astype(np.float32))
        test_b_list.append(td["prob_b"].astype(np.float32))
        test_c_list.append(td["prob_c"].astype(np.float32))

    _, _, noise_tr, struct_tr = preprocess_texts(train_df["text"].astype(str).tolist(), n_workers=args.workers)
    _, _, noise_te, struct_te = preprocess_texts(test_df["text"].astype(str).tolist(), n_workers=args.workers)
    print(f"[FastStacker] Preprocessed train & test ({time.time()-t0:.1f}s)")

    X_tr, std_a_tr = _build_meta_features(oof_a_list, oof_b_list, oof_c_list, struct_tr)
    X_te, std_a_te = _build_meta_features(test_a_list, test_b_list, test_c_list, struct_te)

    folds = train_df["fold"].to_numpy(dtype=np.int32)
    unique_folds = sorted(np.unique(folds).tolist())
    y_a = train_df["label"].to_numpy(dtype=np.int32)
    y_b = techniques_to_multihot(train_df["techniques"])
    y_c = train_df["action"].to_numpy(dtype=np.int32)

    n_tr, n_te = len(train_df), len(test_df)
    meta_oof_a = np.zeros((n_tr, NUM_CLASSES), dtype=np.float32)
    meta_oof_b = np.zeros((n_tr, NUM_TECHNIQUES), dtype=np.float32)
    meta_oof_c = np.zeros((n_tr, NUM_ACTIONS), dtype=np.float32)
    meta_te_a = np.zeros((n_te, NUM_CLASSES), dtype=np.float32)
    meta_te_b = np.zeros((n_te, NUM_TECHNIQUES), dtype=np.float32)
    meta_te_c = np.zeros((n_te, NUM_ACTIONS), dtype=np.float32)

    n_folds = len(unique_folds)
    for f in unique_folds:
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]

        lgb_a = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_CLASSES,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=SEED + f,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_a.fit(X_tr[tr_idx], y_a[tr_idx])
        meta_oof_a[va_idx] = lgb_a.predict_proba(X_tr[va_idx])
        meta_te_a += lgb_a.predict_proba(X_te) / n_folds

        lgb_c = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_ACTIONS,
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=SEED + 100 + f,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_c.fit(X_tr[tr_idx], y_c[tr_idx])
        meta_oof_c[va_idx] = lgb_c.predict_proba(X_tr[va_idx])
        meta_te_c += lgb_c.predict_proba(X_te) / n_folds

        for k in range(NUM_TECHNIQUES):
            if len(np.unique(y_b[tr_idx, k])) < 2:
                const_v = float(y_b[tr_idx, k][0])
                meta_oof_b[va_idx, k] = const_v
                meta_te_b[:, k] += const_v / n_folds
            else:
                lgb_b = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=180,
                    learning_rate=0.05,
                    num_leaves=23,
                    colsample_bytree=0.8,
                    subsample=0.8,
                    random_state=SEED + 200 + f * 10 + k,
                    n_jobs=-1,
                    verbose=-1,
                )
                lgb_b.fit(X_tr[tr_idx], y_b[tr_idx, k])
                meta_oof_b[va_idx, k] = lgb_b.predict_proba(X_tr[va_idx])[:, 1]
                meta_te_b[:, k] += lgb_b.predict_proba(X_te)[:, 1] / n_folds

        print(f"[FastStacker] Fold {f} done ({time.time()-t0:.1f}s)")

    domain_mask = train_df["is_domain_shift"].to_numpy(dtype=bool) if "is_domain_shift" in train_df.columns else None
    robust_mask = train_df["is_corrupted"].to_numpy(dtype=bool) if "is_corrupted" in train_df.columns else None
    novel_mask = train_df["is_novel_archetype"].to_numpy(dtype=bool) if "is_novel_archetype" in train_df.columns else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for variant_name, shrink in (("aggressive_macrof1", 0.0), ("conservative_blend", 0.40)):
        pp = PostProcessor().fit(
            prob_a=meta_oof_a,
            prob_b=meta_oof_b,
            prob_c=meta_oof_c,
            y_true_df=train_df,
            is_pure_noise=noise_tr,
            disagreement_std=std_a_tr,
            domain_mask=domain_mask,
            robust_mask=robust_mask,
            novel_mask=novel_mask,
            conservative_shrinkage=shrink,
        )
        oof_metrics = pp.evaluate_oof(
            ids=train_df["id"].to_numpy(),
            prob_a=meta_oof_a,
            prob_b=meta_oof_b,
            prob_c=meta_oof_c,
            y_true_df=train_df,
            is_pure_noise=noise_tr,
            disagreement_std=std_a_tr,
            domain_mask=domain_mask,
            robust_mask=robust_mask,
            novel_mask=novel_mask,
            has_pay_plus_link=struct_tr["has_pay_plus_link"].to_numpy(dtype=np.int32),
            has_cred_ask=struct_tr["has_credential_ask"].to_numpy(dtype=np.int32),
        )
        sub_df = pp.predict(
            ids=test_df["id"].to_numpy(),
            prob_a=meta_te_a,
            prob_b=meta_te_b,
            prob_c=meta_te_c,
            is_pure_noise=noise_te,
            disagreement_std=std_a_te,
            has_pay_plus_link=struct_te["has_pay_plus_link"].to_numpy(dtype=np.int32),
            has_cred_ask=struct_te["has_credential_ask"].to_numpy(dtype=np.int32),
        )
        sub_path = args.out_dir / f"{args.prefix}_{variant_name}.csv"
        sub_df.to_csv(sub_path, index=False)
        val = validate_submission(sub_df)
        print(
            f"[FastStacker:{variant_name}] OOF S={oof_metrics['composite_score']:.5f} | "
            f"F_A={oof_metrics['F_A']:.4f} F_B={oof_metrics['F_B']:.4f} F_C={oof_metrics['F_C']:.4f} "
            f"Cal={oof_metrics['Calibration']:.4f} | valid={val['valid']} errors={val['errors']} -> {sub_path}"
        )


if __name__ == "__main__":
    main()
