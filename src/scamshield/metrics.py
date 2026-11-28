"""Exact implementation of the Composite Multi-Task Evaluation Metric."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from scamshield.config import METRIC_WEIGHTS, NUM_ACTIONS, NUM_CLASSES, TECHNIQUE_CODES


def _macro_f1_present_classes(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro F1 skipping classes absent from both y_true and y_pred."""
    present = sorted(set(np.unique(y_true).tolist()) | set(np.unique(y_pred).tolist()))
    present = [c for c in present if 0 <= c < n_classes]
    if not present:
        return 0.0
    scores = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0.0)
    return float(np.mean(scores))


def techniques_to_multihot(series: pd.Series | list[str]) -> np.ndarray:
    """Convert pipe-delimited technique strings ('T1|T2' or 'NONE') to (N, 6) binary matrix."""
    arr = np.zeros((len(series), len(TECHNIQUE_CODES)), dtype=np.int32)
    code_to_idx = {c: i for i, c in enumerate(TECHNIQUE_CODES)}
    for row_idx, val in enumerate(series):
        if not val or str(val).strip() == "NONE":
            continue
        for tok in str(val).split("|"):
            tok = tok.strip()
            if tok in code_to_idx:
                arr[row_idx, code_to_idx[tok]] = 1
    return arr


def multihot_to_techniques(mat: np.ndarray) -> list[str]:
    """Convert (N, 6) binary matrix to canonical 'T1|T2' or 'NONE' strings."""
    out: list[str] = []
    for row in mat:
        codes = [TECHNIQUE_CODES[i] for i, v in enumerate(row) if v > 0]
        out.append("|".join(codes) if codes else "NONE")
    return out


def compute_macro_f1_techniques(y_true_mat: np.ndarray, y_pred_mat: np.ndarray) -> float:
    """Macro-averaged F1 over T1..T6 computed across all rows."""
    scores: list[float] = []
    for k in range(len(TECHNIQUE_CODES)):
        yt = y_true_mat[:, k]
        yp = y_pred_mat[:, k]
        if yt.sum() == 0 and yp.sum() == 0:
            continue
        scores.append(float(f1_score(yt, yp, pos_label=1, zero_division=0.0)))
    return float(np.mean(scores)) if scores else 1.0


def compute_competition_metrics(
    y_true_df: pd.DataFrame,
    y_pred_df: pd.DataFrame,
    domain_mask: np.ndarray | None = None,
    robust_mask: np.ndarray | None = None,
    novel_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute S and all 7 official sub-components with missing-subset renormalization."""
    yt_a = y_true_df["label"].to_numpy(dtype=np.int32)
    yp_a = y_pred_df["label"].to_numpy(dtype=np.int32)
    yt_c = y_true_df["action"].to_numpy(dtype=np.int32)
    yp_c = y_pred_df["action"].to_numpy(dtype=np.int32)

    yt_b = techniques_to_multihot(y_true_df["techniques"])
    yp_b = techniques_to_multihot(y_pred_df["techniques"])

    conf = np.clip(y_pred_df["confidence"].to_numpy(dtype=np.float64), 0.0, 1.0)
    correct_a = (yt_a == yp_a).astype(np.float64)
    brier = float(np.mean((conf - correct_a) ** 2))
    calibration = 1.0 - brier

    components: dict[str, float] = {
        "F_A": _macro_f1_present_classes(yt_a, yp_a, NUM_CLASSES),
        "F_B": compute_macro_f1_techniques(yt_b, yp_b),
        "F_C": _macro_f1_present_classes(yt_c, yp_c, NUM_ACTIONS),
        "Calibration": calibration,
    }

    for name, mask in (("F_domain", domain_mask), ("F_robust", robust_mask), ("F_novel", novel_mask)):
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if m.sum() > 0:
                components[name] = _macro_f1_present_classes(yt_a[m], yp_a[m], NUM_CLASSES)

    active_weight_sum = sum(METRIC_WEIGHTS[k] for k in components)
    composite = sum((METRIC_WEIGHTS[k] / active_weight_sum) * v for k, v in components.items())

    result = {"composite_score": float(composite), "brier_score": brier}
    result.update(components)
    return result
