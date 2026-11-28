"""OOF Post-Processing: Macro-F1 Class Multipliers, Hard Coupling, and Brier Calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from scamshield.config import NUM_ACTIONS, NUM_CLASSES, NUM_TECHNIQUES, TECHNIQUE_CODES
from scamshield.metrics import compute_competition_metrics
from scamshield.submission import canonicalize_techniques, enforce_label_coupling


def _build_calib_features(
    prob_a: np.ndarray,
    chosen_label: np.ndarray,
    disagreement_std: np.ndarray | None = None,
) -> np.ndarray:
    n = len(prob_a)
    chosen_p = prob_a[np.arange(n), chosen_label]
    sorted_p = np.sort(prob_a, axis=1)
    max_p = sorted_p[:, -1]
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    clipped = np.clip(prob_a, 1e-7, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=1) / np.log(NUM_CLASSES)
    if disagreement_std is None:
        dis_feat = np.zeros(n, dtype=np.float64)
    else:
        dis_feat = disagreement_std[np.arange(n), chosen_label]
    return np.column_stack([chosen_p, max_p, margin, entropy, dis_feat])


@dataclass
class PostProcessor:
    """Optimizes Task A/B/C Macro-F1 thresholds and Task D Brier calibration on OOF."""

    class_multipliers: np.ndarray = field(default_factory=lambda: np.ones(NUM_CLASSES, dtype=np.float64))
    tech_thresholds: np.ndarray = field(default_factory=lambda: np.full(NUM_TECHNIQUES, 0.5, dtype=np.float64))
    action_multipliers: np.ndarray = field(default_factory=lambda: np.ones(NUM_ACTIONS, dtype=np.float64))
    lr_calibrator: LogisticRegression | None = None
    iso_calibrator: IsotonicRegression | None = None
    conservative_shrinkage: float = 0.0

    def _macro_f1(self, yt: np.ndarray, yp: np.ndarray, n_cls: int) -> float:
        present = sorted(set(np.unique(yt).tolist()) | set(np.unique(yp).tolist()))
        present = [c for c in present if 0 <= c < n_cls]
        if not present:
            return 0.0
        return float(np.mean(f1_score(yt, yp, labels=present, average=None, zero_division=0.0)))

    def fit(
        self,
        prob_a: np.ndarray,
        prob_b: np.ndarray,
        prob_c: np.ndarray,
        y_true_df: pd.DataFrame,
        is_pure_noise: np.ndarray | None = None,
        disagreement_std: np.ndarray | None = None,
        domain_mask: np.ndarray | None = None,
        robust_mask: np.ndarray | None = None,
        novel_mask: np.ndarray | None = None,
        conservative_shrinkage: float = 0.0,
    ) -> "PostProcessor":
        self.conservative_shrinkage = float(conservative_shrinkage)
        yt_a = y_true_df["label"].to_numpy(dtype=np.int32)
        yt_c = y_true_df["action"].to_numpy(dtype=np.int32)
        n = len(yt_a)

        # Build true technique matrix
        yt_b = np.zeros((n, NUM_TECHNIQUES), dtype=np.int32)
        code_to_idx = {c: i for i, c in enumerate(TECHNIQUE_CODES)}
        for idx, s in enumerate(y_true_df["techniques"].astype(str)):
            if s == "NONE":
                continue
            for code in s.split("|"):
                if code in code_to_idx:
                    yt_b[idx, code_to_idx[code]] = 1

        noise_mask = np.zeros(n, dtype=bool) if is_pure_noise is None else np.asarray(is_pure_noise, dtype=bool)

        # 1. Optimize Task A multipliers via coordinate search + Powell refinement
        def obj_task_a(log_w: np.ndarray) -> float:
            w = np.exp(np.clip(log_w, -2.5, 2.5))
            pred_a = np.argmax(prob_a * w[None, :], axis=1)
            pred_a[noise_mask] = 0
            score = 0.40 * self._macro_f1(yt_a, pred_a, NUM_CLASSES)
            w_sum = 0.40
            for mask, wt in ((domain_mask, 0.10), (robust_mask, 0.10), (novel_mask, 0.10)):
                if mask is not None and np.sum(mask) > 0:
                    m = np.asarray(mask, dtype=bool)
                    score += wt * self._macro_f1(yt_a[m], pred_a[m], NUM_CLASSES)
                    w_sum += wt
            return -(score / w_sum)

        best_log_w = np.zeros(NUM_CLASSES, dtype=np.float64)
        best_val = obj_task_a(best_log_w)
        # Coordinate grid sweep first (escapes flat piecewise plateaus)
        grid = np.linspace(-0.8, 0.8, 17)
        for _ in range(2):
            for c in range(NUM_CLASSES):
                cand_best = best_log_w[c]
                for g in grid:
                    trial = best_log_w.copy()
                    trial[c] = g
                    val = obj_task_a(trial)
                    if val < best_val - 1e-6:
                        best_val = val
                        cand_best = g
                best_log_w[c] = cand_best

        res = minimize(obj_task_a, best_log_w, method="Powell", options={"maxiter": 300})
        if res.fun < best_val:
            best_log_w = res.x
        raw_mult = np.exp(np.clip(best_log_w, -2.5, 2.5))
        raw_mult = raw_mult / np.mean(raw_mult)
        # Optional conservative shrinkage toward uniform 1.0 (hedges test prior shift)
        self.class_multipliers = (1.0 - self.conservative_shrinkage) * raw_mult + self.conservative_shrinkage * 1.0

        pred_a = np.argmax(prob_a * self.class_multipliers[None, :], axis=1)
        pred_a[noise_mask] = 0
        scam_mask = ~np.isin(pred_a, [0, 5])

        # 2. Optimize Task B thresholds per technique T1..T6 conditioned on scam predictions
        thr_grid = np.linspace(0.15, 0.80, 66)
        for k in range(NUM_TECHNIQUES):
            best_t = 0.5
            best_f1 = -1.0
            for t in thr_grid:
                pred_k = ((prob_b[:, k] >= t) & scam_mask).astype(np.int32)
                f1_k = float(f1_score(yt_b[:, k], pred_k, pos_label=1, zero_division=0.0))
                if f1_k > best_f1:
                    best_f1 = f1_k
                    best_t = float(t)
            self.tech_thresholds[k] = best_t

        # 3. Optimize Task C multipliers over actions 1..5 conditioned on scam predictions
        act_mult = np.ones(NUM_ACTIONS, dtype=np.float64)
        act_mult[0] = 0.0
        if scam_mask.sum() > 10:
            scam_probs_c = prob_c[scam_mask].copy()
            scam_probs_c[:, 0] = 0.0
            yt_c_scam = yt_c[scam_mask]
            act_grid = np.linspace(-0.7, 0.7, 15)
            best_log_v = np.zeros(NUM_ACTIONS, dtype=np.float64)
            best_act_f1 = self._macro_f1(yt_c_scam, np.argmax(scam_probs_c, axis=1), NUM_ACTIONS)
            for _ in range(2):
                for a_idx in range(1, NUM_ACTIONS):
                    cand_v = best_log_v[a_idx]
                    for g in act_grid:
                        trial = best_log_v.copy()
                        trial[a_idx] = g
                        v_arr = np.exp(trial)
                        v_arr[0] = 0.0
                        pred_scam_c = np.argmax(scam_probs_c * v_arr[None, :], axis=1)
                        val_f1 = self._macro_f1(yt_c_scam, pred_scam_c, NUM_ACTIONS)
                        if val_f1 > best_act_f1 + 1e-6:
                            best_act_f1 = val_f1
                            cand_v = g
                    best_log_v[a_idx] = cand_v
            act_mult = np.exp(best_log_v)
            act_mult[0] = 0.0
        self.action_multipliers = act_mult

        # 4. Fit Task D Correctness Calibrator (optimizes 1 - Brier score)
        calib_x = _build_calib_features(prob_a, pred_a, disagreement_std)
        correct_target = (pred_a == yt_a).astype(np.int32)
        if len(np.unique(correct_target)) >= 2:
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(calib_x, correct_target)
            lr_probs = lr.predict_proba(calib_x)[:, 1]
            iso = IsotonicRegression(y_min=0.02, y_max=0.995, out_of_bounds="clip")
            iso.fit(lr_probs, correct_target)
            self.lr_calibrator = lr
            self.iso_calibrator = iso
        else:
            self.lr_calibrator = None
            self.iso_calibrator = None

        return self

    def predict(
        self,
        ids: np.ndarray | pd.Series,
        prob_a: np.ndarray,
        prob_b: np.ndarray,
        prob_c: np.ndarray,
        is_pure_noise: np.ndarray | None = None,
        disagreement_std: np.ndarray | None = None,
        has_pay_plus_link: np.ndarray | None = None,
        has_cred_ask: np.ndarray | None = None,
    ) -> pd.DataFrame:
        n = len(prob_a)
        noise_mask = np.zeros(n, dtype=bool) if is_pure_noise is None else np.asarray(is_pure_noise, dtype=bool)

        pred_a = np.argmax(prob_a * self.class_multipliers[None, :], axis=1)
        pred_a[noise_mask] = 0

        # Priority #1 guardrail: scam asking for credentials (T2 + cred_ask) -> Class 1, action 1
        if has_cred_ask is not None:
            prio1_mask = np.isin(pred_a, [2, 3, 4]) & (prob_b[:, 1] >= 0.65) & np.asarray(has_cred_ask, dtype=bool)
        else:
            prio1_mask = np.zeros(n, dtype=bool)
        pred_a = np.where(prio1_mask, 1, pred_a)

        scam_mask = ~np.isin(pred_a, [0, 5])

        # Task B predictions with fallback argmax for scam rows
        tech_mat = (prob_b >= self.tech_thresholds[None, :]).astype(np.int32)
        tech_strs: list[str] = []
        for i in range(n):
            if not scam_mask[i]:
                tech_strs.append("NONE")
                continue
            codes = [TECHNIQUE_CODES[k] for k in range(NUM_TECHNIQUES) if tech_mat[i, k] == 1]
            if prio1_mask[i] and "T2" not in codes:
                codes.append("T2")
            if not codes:
                best_k = int(np.argmax(prob_b[i]))
                codes = [TECHNIQUE_CODES[best_k]]
            tech_strs.append(canonicalize_techniques(codes))

        # Task C predictions (forced action=0 for {0,5}, masked >0 for {1..4})
        scaled_c = prob_c * self.action_multipliers[None, :]
        scaled_c[:, 0] = -1.0
        pred_c = np.where(scam_mask, np.argmax(scaled_c, axis=1), 0)
        pred_c = np.where(prio1_mask, 1, pred_c)

        # Gentle Task C priority tie-breaker: explicit Pay + Link -> action 2
        if has_pay_plus_link is not None:
            ppl_mask = scam_mask & (~prio1_mask) & np.asarray(has_pay_plus_link, dtype=bool) & (pred_c == 3) & (prob_c[:, 2] >= 0.25)
            pred_c = np.where(ppl_mask, 2, pred_c)

        # Task D calibrated confidence
        if self.lr_calibrator is not None and self.iso_calibrator is not None:
            calib_x = _build_calib_features(prob_a, pred_a, disagreement_std)
            p_lr = self.lr_calibrator.predict_proba(calib_x)[:, 1]
            p_iso = self.iso_calibrator.predict(p_lr)
            conf = 0.5 * p_lr + 0.5 * p_iso
        else:
            conf = prob_a[np.arange(n), pred_a]

        conf = np.where(noise_mask, 0.99, np.clip(conf, 0.02, 0.995))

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

    def evaluate_oof(
        self,
        ids: np.ndarray | pd.Series,
        prob_a: np.ndarray,
        prob_b: np.ndarray,
        prob_c: np.ndarray,
        y_true_df: pd.DataFrame,
        is_pure_noise: np.ndarray | None = None,
        disagreement_std: np.ndarray | None = None,
        domain_mask: np.ndarray | None = None,
        robust_mask: np.ndarray | None = None,
        novel_mask: np.ndarray | None = None,
        has_pay_plus_link: np.ndarray | None = None,
        has_cred_ask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        pred_df = self.predict(
            ids,
            prob_a,
            prob_b,
            prob_c,
            is_pure_noise,
            disagreement_std,
            has_pay_plus_link=has_pay_plus_link,
            has_cred_ask=has_cred_ask,
        )
        return compute_competition_metrics(
            y_true_df=y_true_df,
            y_pred_df=pred_df,
            domain_mask=domain_mask,
            robust_mask=robust_mask,
            novel_mask=novel_mask,
        )
