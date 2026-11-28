#!/usr/bin/env python3
"""Fast, zero-tree-overfitting 5-model ensemble (xlmr_large + bge_m3 + qwen25_lora + mdeberta_v1 + lexical)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import ARTIFACTS_DIR, DATA_DIR, NUM_TECHNIQUES, OOF_DIR, SUBMISSIONS_DIR, SYNTH_DIR, TEST_PRED_DIR, TECHNIQUE_CODES
from scamshield.metrics import compute_competition_metrics, techniques_to_multihot
from scamshield.meta_stacker import _build_meta_features
from scamshield.preprocess import preprocess_texts
from scamshield.submission import canonicalize_techniques, enforce_label_coupling, validate_submission


def build_submission(
    ids: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    prob_c: np.ndarray,
    std_a: np.ndarray,
    noise_mask: np.ndarray,
    has_cred_ask: np.ndarray,
    has_pay_plus_link: np.ndarray,
    b_thresholds: np.ndarray,
    temp_a: float = 1.15,
    disagreement_penalty: float = 0.40,
) -> pd.DataFrame:
    n = len(prob_a)
    pred_a = np.argmax(prob_a, axis=1)
    pred_a[noise_mask] = 0

    # Priority #1 guardrail: scam asking for credentials (T2 + cred_ask) -> Class 1, action 1
    prio1_mask = np.isin(pred_a, [2, 3, 4]) & (prob_b[:, 1] >= 0.65) & has_cred_ask
    pred_a = np.where(prio1_mask, 1, pred_a)

    scam_mask = ~np.isin(pred_a, [0, 5])

    # Task B
    tech_mat = (prob_b >= b_thresholds[None, :]).astype(np.int32)
    tech_strs: list[str] = []
    for i in range(n):
        if not scam_mask[i]:
            tech_strs.append("NONE")
            continue
        codes = [TECHNIQUE_CODES[k] for k in range(NUM_TECHNIQUES) if tech_mat[i, k] == 1]
        if prio1_mask[i] and "T2" not in codes:
            codes.append("T2")
        if not codes:
            codes = [TECHNIQUE_CODES[int(np.argmax(prob_b[i]))]]
        tech_strs.append(canonicalize_techniques(codes))

    # Task C
    scam_c = prob_c.copy()
    scam_c[:, 0] = -1.0
    pred_c = np.where(scam_mask, np.argmax(scam_c, axis=1), 0)
    pred_c = np.where(prio1_mask, 1, pred_c)

    # Task C tie-breaker: explicit Pay + Link -> action 2
    ppl_mask = scam_mask & (~prio1_mask) & has_pay_plus_link & (pred_c == 3) & (prob_c[:, 2] >= 0.25)
    pred_c = np.where(ppl_mask, 2, pred_c)

    # Task D: smooth temperature-scaled & disagreement-penalized confidence (avoids synthetic overconfidence)
    logits_a = np.log(np.clip(prob_a, 1e-6, 1.0)) / temp_a
    logits_a -= logits_a.max(axis=1, keepdims=True)
    soft_a = np.exp(logits_a)
    soft_a /= soft_a.sum(axis=1, keepdims=True)
    chosen_p = soft_a[np.arange(n), pred_a]
    chosen_std = std_a[np.arange(n), pred_a]
    conf = np.clip(chosen_p - disagreement_penalty * chosen_std, 0.05, 0.985)
    conf = np.where(noise_mask, 0.98, conf)

    sub = pd.DataFrame(
        {
            "id": np.asarray(ids),
            "label": pred_a.astype(int),
            "techniques": tech_strs,
            "action": pred_c.astype(int),
            "confidence": np.round(conf.astype(np.float64), 6),
        }
    )
    return enforce_label_coupling(sub)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="5-Model Neural-Heavy Blend + Regularized Cross-Task LR")
    parser.add_argument("--folds", type=Path, default=SYNTH_DIR / "train_folds.parquet")
    parser.add_argument("--test-csv", type=Path, default=DATA_DIR / "test.csv")
    args = parser.parse_args()

    t0 = time.time()
    train_df = pd.read_parquet(args.folds)
    test_df = pd.read_csv(args.test_csv)

    m4 = ["xlmr_large", "bge_m3", "qwen25_lora", "lexical"]
    oofs = {m: np.load(OOF_DIR / f"{m}_oof.npz") for m in m4}
    tests = {m: np.load(TEST_PRED_DIR / f"{m}_test.npz") for m in m4}
    md_path = ARTIFACTS_DIR / "archive_v1" / "mdeberta_test.npz"
    if not md_path.exists():
        md_path = TEST_PRED_DIR / "mdeberta_test.npz"
    has_mdeberta = md_path.exists()
    if has_mdeberta:
        tests["mdeberta_v1"] = np.load(md_path)

    print(f"[Blend5] Loaded all 5 models ({time.time()-t0:.1f}s)")
    _, _, noise_tr, struct_tr = preprocess_texts(train_df["text"].astype(str).tolist(), n_workers=8)
    _, _, noise_te, struct_te = preprocess_texts(test_df["text"].astype(str).tolist(), n_workers=8)
    print(f"[Blend5] Preprocessed train & test ({time.time()-t0:.1f}s)")

    # Cross-task regularized LogisticRegression for Task B on 33.5k
    X_tr, _ = _build_meta_features(
        [oofs[m]["prob_a"].astype(np.float32) for m in m4],
        [oofs[m]["prob_b"].astype(np.float32) for m in m4],
        [oofs[m]["prob_c"].astype(np.float32) for m in m4],
        struct_tr,
    )
    X_te, _ = _build_meta_features(
        [tests[m]["prob_a"].astype(np.float32) for m in m4],
        [tests[m]["prob_b"].astype(np.float32) for m in m4],
        [tests[m]["prob_c"].astype(np.float32) for m in m4],
        struct_te,
    )
    folds = train_df["fold"].to_numpy(dtype=np.int32)
    y_b = techniques_to_multihot(train_df["techniques"])
    lr_oof_b = np.zeros((len(train_df), NUM_TECHNIQUES), dtype=np.float32)
    lr_te_b = np.zeros((len(test_df), NUM_TECHNIQUES), dtype=np.float32)
    for f in range(5):
        tr, va = folds != f, folds == f
        for k in range(NUM_TECHNIQUES):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=300))
            clf.fit(X_tr[tr], y_b[tr, k])
            lr_oof_b[va, k] = clf.predict_proba(X_tr[va])[:, 1]
            lr_te_b[:, k] += clf.predict_proba(X_te)[:, 1] / 5.0
    print(f"[Blend5] Fitted 5-fold cross-task LR for Task B ({time.time()-t0:.1f}s)")

    # 4-model OOF blends (for threshold tuning & OOF validation)
    w4_a = {"xlmr_large": 0.35, "bge_m3": 0.35, "qwen25_lora": 0.20, "lexical": 0.10}
    w4_b = {"xlmr_large": 0.30, "bge_m3": 0.30, "qwen25_lora": 0.15, "lexical": 0.25}
    w4_c = {"xlmr_large": 0.34, "bge_m3": 0.34, "qwen25_lora": 0.18, "lexical": 0.14}

    oof_a = sum(w * oofs[m]["prob_a"].astype(np.float32) for m, w in w4_a.items())
    oof_b_lin = sum(w * oofs[m]["prob_b"].astype(np.float32) for m, w in w4_b.items())
    oof_b_hyb = 0.50 * oof_b_lin + 0.50 * lr_oof_b
    oof_c = sum(w * oofs[m]["prob_c"].astype(np.float32) for m, w in w4_c.items())
    oof_std_a = np.stack([oofs[m]["prob_a"].astype(np.float32) for m in m4], axis=0).std(axis=0)

    # Tune Task B thresholds conservatively (shrunk 50% toward 0.50 to prevent prior overfit)
    def tune_b_thr(pb_oof: np.ndarray) -> np.ndarray:
        scam_m = ~np.isin(oof_a.argmax(axis=1), [0, 5])
        thrs = np.full(NUM_TECHNIQUES, 0.5, dtype=np.float64)
        for k in range(NUM_TECHNIQUES):
            best_t, best_f1 = 0.5, -1.0
            for t in np.linspace(0.30, 0.70, 41):
                f1 = float(f1_score(y_b[:, k], ((pb_oof[:, k] >= t) & scam_m).astype(np.int32), zero_division=0.0))
                if f1 > best_f1:
                    best_f1, best_t = f1, float(t)
            thrs[k] = 0.5 * best_t + 0.5 * 0.50
        return thrs

    thr_hyb = tune_b_thr(oof_b_hyb)
    thr_lin = tune_b_thr(oof_b_lin)
    print(f"[Blend5] Shrunk Task B thresholds: hyb={np.round(thr_hyb, 3)} | lin={np.round(thr_lin, 3)}")

    dm = train_df["is_domain_shift"].to_numpy(dtype=bool)
    rm = train_df["is_corrupted"].to_numpy(dtype=bool)
    nm = train_df["is_novel_archetype"].to_numpy(dtype=bool)
    cred_tr = struct_tr["has_credential_ask"].to_numpy(dtype=bool)
    ppl_tr = struct_tr["has_pay_plus_link"].to_numpy(dtype=bool)
    cred_te = struct_te["has_credential_ask"].to_numpy(dtype=bool)
    ppl_te = struct_te["has_pay_plus_link"].to_numpy(dtype=bool)

    # 5-model Test blends when mDeBERTa is present, else 4-model weights
    if has_mdeberta:
        w5_a = {"xlmr_large": 0.30, "bge_m3": 0.30, "qwen25_lora": 0.18, "mdeberta_v1": 0.14, "lexical": 0.08}
        w5_b = {"xlmr_large": 0.28, "bge_m3": 0.28, "qwen25_lora": 0.15, "mdeberta_v1": 0.09, "lexical": 0.20}
        w5_c = {"xlmr_large": 0.30, "bge_m3": 0.30, "qwen25_lora": 0.18, "mdeberta_v1": 0.10, "lexical": 0.12}
    else:
        w5_a, w5_b, w5_c = w4_a, w4_b, w4_c

    te_a = sum(w * tests[m]["prob_a"].astype(np.float32) for m, w in w5_a.items())
    te_b_lin = sum(w * tests[m]["prob_b"].astype(np.float32) for m, w in w5_b.items())
    te_b_hyb = 0.50 * te_b_lin + 0.50 * lr_te_b
    te_c = sum(w * tests[m]["prob_c"].astype(np.float32) for m, w in w5_c.items())
    te_std_a = np.stack([tests[m]["prob_a"].astype(np.float32) for m in w5_a], axis=0).std(axis=0)

    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    for name, ob, tb, th in [
        ("submission_5model_neural_lr_b", oof_b_hyb, te_b_hyb, thr_hyb),
        ("submission_5model_pure_prob",   oof_b_lin, te_b_lin, thr_lin),
    ]:
        oof_pred = build_submission(
            train_df["id"].to_numpy(), oof_a, ob, oof_c, oof_std_a, noise_tr, cred_tr, ppl_tr, th
        )
        m = compute_competition_metrics(train_df, oof_pred, domain_mask=dm, robust_mask=rm, novel_mask=nm)
        sub_df = build_submission(
            test_df["id"].to_numpy(), te_a, tb, te_c, te_std_a, noise_te, cred_te, ppl_te, th
        )
        out_path = SUBMISSIONS_DIR / f"{name}.csv"
        sub_df.to_csv(out_path, index=False)
        val = validate_submission(sub_df)
        print(
            f"[{name}] OOF(4m) S={m['composite_score']:.5f} F_A={m['F_A']:.4f} F_B={m['F_B']:.4f} "
            f"F_C={m['F_C']:.4f} Cal={m['Calibration']:.4f} | valid={val['valid']} "
            f"conf_mean={val['confidence_mean']:.4f} dist={val['label_dist']} -> {out_path}"
        )


if __name__ == "__main__":
    main()
