"""Level-2 Cross-Task LightGBM + CatBoost Meta-Stacker & Brier Calibrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from scamshield.config import NUM_ACTIONS, NUM_CLASSES, NUM_TECHNIQUES, SEED
from scamshield.metrics import compute_competition_metrics, techniques_to_multihot
from scamshield.postprocess import PostProcessor
from scamshield.preprocess import FEATURE_COLUMNS, preprocess_texts


def discover_model_pairs(oof_dir: Path, test_dir: Path) -> list[tuple[str, Path, Path]]:
    """Find all matching <alias>_oof.npz and <alias>_test.npz pairs."""
    pairs: list[tuple[str, Path, Path]] = []
    for oof_path in sorted(oof_dir.glob("*_oof.npz")):
        alias = oof_path.name[: -len("_oof.npz")]
        test_path = test_dir / f"{alias}_test.npz"
        if test_path.exists():
            pairs.append((alias, oof_path, test_path))
    return pairs


def _build_meta_features(
    prob_list_a: list[np.ndarray],
    prob_list_b: list[np.ndarray],
    prob_list_c: list[np.ndarray],
    struct_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble Level-2 features + cross-model disagreement std for calibration."""
    blocks: list[np.ndarray] = []
    for pa, pb, pc in zip(prob_list_a, prob_list_b, prob_list_c):
        blocks.extend([pa, pb, pc])

    stack_a = np.stack(prob_list_a, axis=0)  # (M, N, 6)
    stack_b = np.stack(prob_list_b, axis=0)
    stack_c = np.stack(prob_list_c, axis=0)

    mean_a = stack_a.mean(axis=0)
    std_a = stack_a.std(axis=0)
    min_a = stack_a.min(axis=0)
    max_a = stack_a.max(axis=0)

    sorted_a = np.sort(mean_a, axis=1)
    margin_a = (sorted_a[:, -1] - sorted_a[:, -2])[:, None]
    clipped = np.clip(mean_a, 1e-7, 1.0)
    entropy_a = (-np.sum(clipped * np.log(clipped), axis=1) / np.log(NUM_CLASSES))[:, None]

    mean_b = stack_b.mean(axis=0)
    std_b = stack_b.std(axis=0)
    mean_c = stack_c.mean(axis=0)
    std_c = stack_c.std(axis=0)

    struct_arr = struct_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    X_meta = np.hstack([
        *blocks,
        mean_a, std_a, min_a, max_a,
        margin_a, entropy_a,
        mean_b, std_b,
        mean_c, std_c,
        struct_arr,
    ]).astype(np.float32)
    return X_meta, std_a


def train_and_predict_meta_stacker(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oof_dir: Path,
    test_dir: Path,
    out_dir: Path,
    n_workers: int = 4,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train 5-fold LightGBM + CatBoost Level-2 stacker and export dual submissions."""
    pairs = discover_model_pairs(oof_dir, test_dir)
    if not pairs:
        raise FileNotFoundError(f"No matching *_oof.npz and *_test.npz found in {oof_dir} and {test_dir}")

    print(f"[MetaStacker] Discovered {len(pairs)} Level-1 models: {[p[0] for p in pairs]}")

    oof_a_list, oof_b_list, oof_c_list = [], [], []
    test_a_list, test_b_list, test_c_list = [], [], []
    for alias, op, tp in pairs:
        od = np.load(op)
        td = np.load(tp)
        oof_a_list.append(od["prob_a"].astype(np.float32))
        oof_b_list.append(od["prob_b"].astype(np.float32))
        oof_c_list.append(od["prob_c"].astype(np.float32))
        test_a_list.append(td["prob_a"].astype(np.float32))
        test_b_list.append(td["prob_b"].astype(np.float32))
        test_c_list.append(td["prob_c"].astype(np.float32))

    _, _, noise_tr, struct_tr = preprocess_texts(train_df["text"].astype(str).tolist(), n_workers=n_workers)
    _, _, noise_te, struct_te = preprocess_texts(test_df["text"].astype(str).tolist(), n_workers=n_workers)

    X_tr, std_a_tr = _build_meta_features(oof_a_list, oof_b_list, oof_c_list, struct_tr)
    X_te, std_a_te = _build_meta_features(test_a_list, test_b_list, test_c_list, struct_te)

    # Single-model fast path if only 1 Level-1 model exists (avoids redundant overfitting)
    folds = train_df["fold"].to_numpy(dtype=np.int32)
    unique_folds = sorted(np.unique(folds).tolist())
    y_a = train_df["label"].to_numpy(dtype=np.int32)
    y_b = techniques_to_multihot(train_df["techniques"])
    y_c = train_df["action"].to_numpy(dtype=np.int32)

    n_tr = len(train_df)
    n_te = len(test_df)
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

        # Task A: 50% LightGBM + 50% CatBoost
        lgb_a = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_CLASSES,
            n_estimators=400,
            learning_rate=0.04,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=seed + f,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_a.fit(X_tr[tr_idx], y_a[tr_idx])

        cat_a = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=450,
            learning_rate=0.05,
            depth=6,
            random_seed=seed + f,
            verbose=0,
            thread_count=-1,
        )
        cat_a.fit(X_tr[tr_idx], y_a[tr_idx])

        meta_oof_a[va_idx] = 0.5 * lgb_a.predict_proba(X_tr[va_idx]) + 0.5 * cat_a.predict_proba(X_tr[va_idx])
        meta_te_a += (0.5 * lgb_a.predict_proba(X_te) + 0.5 * cat_a.predict_proba(X_te)) / n_folds

        # Task C: LightGBM + CatBoost
        lgb_c = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_ACTIONS,
            n_estimators=350,
            learning_rate=0.04,
            num_leaves=31,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=seed + 100 + f,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_c.fit(X_tr[tr_idx], y_c[tr_idx])
        cat_c = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=350,
            learning_rate=0.05,
            depth=6,
            random_seed=seed + 100 + f,
            verbose=0,
            thread_count=-1,
        )
        cat_c.fit(X_tr[tr_idx], y_c[tr_idx])
        meta_oof_c[va_idx] = 0.5 * lgb_c.predict_proba(X_tr[va_idx]) + 0.5 * cat_c.predict_proba(X_tr[va_idx])
        meta_te_c += (0.5 * lgb_c.predict_proba(X_te) + 0.5 * cat_c.predict_proba(X_te)) / n_folds

        # Task B: 6 binary LightGBM models
        for k in range(NUM_TECHNIQUES):
            if len(np.unique(y_b[tr_idx, k])) < 2:
                const_v = float(y_b[tr_idx, k][0])
                meta_oof_b[va_idx, k] = const_v
                meta_te_b[:, k] += const_v / n_folds
            else:
                lgb_b = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=250,
                    learning_rate=0.04,
                    num_leaves=23,
                    colsample_bytree=0.8,
                    subsample=0.8,
                    random_state=seed + 200 + f * 10 + k,
                    n_jobs=-1,
                    verbose=-1,
                )
                lgb_b.fit(X_tr[tr_idx], y_b[tr_idx, k])
                meta_oof_b[va_idx, k] = lgb_b.predict_proba(X_tr[va_idx])[:, 1]
                meta_te_b[:, k] += lgb_b.predict_proba(X_te)[:, 1] / n_folds

    domain_mask = train_df["is_domain_shift"].to_numpy(dtype=bool) if "is_domain_shift" in train_df.columns else None
    robust_mask = train_df["is_corrupted"].to_numpy(dtype=bool) if "is_corrupted" in train_df.columns else None
    novel_mask = train_df["is_novel_archetype"].to_numpy(dtype=bool) if "is_novel_archetype" in train_df.columns else None

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {"models": [p[0] for p in pairs]}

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
        sub_path = out_dir / f"submission_{variant_name}.csv"
        sub_df.to_csv(sub_path, index=False)
        results[variant_name] = {"metrics": oof_metrics, "submission_path": str(sub_path)}
        print(
            f"[MetaStacker:{variant_name}] OOF S={oof_metrics['composite_score']:.5f} | "
            f"F_A={oof_metrics['F_A']:.4f} F_B={oof_metrics['F_B']:.4f} F_C={oof_metrics['F_C']:.4f} "
            f"Cal={oof_metrics['Calibration']:.4f} -> {sub_path}"
        )

    return results
