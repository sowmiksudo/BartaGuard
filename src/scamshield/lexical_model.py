"""Model 5: Dual-View Char/Word TF-IDF + 40-Feature Structural LightGBM."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from scamshield.config import NUM_ACTIONS, NUM_CLASSES, NUM_TECHNIQUES, SEED, TECHNIQUE_CODES
from scamshield.metrics import compute_competition_metrics, techniques_to_multihot
from scamshield.postprocess import PostProcessor
from scamshield.preprocess import FEATURE_COLUMNS, preprocess_texts


def _fit_multiclass_lr(X: Any, y: np.ndarray, n_classes: int, c_val: float = 2.0) -> tuple[LogisticRegression, np.ndarray]:
    clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs")
    clf.fit(X, y)
    return clf, clf.classes_


def _predict_full_probs(clf: LogisticRegression, classes: np.ndarray, X: Any, n_classes: int) -> np.ndarray:
    probs = clf.predict_proba(X)
    out = np.full((X.shape[0], n_classes), 1e-6, dtype=np.float32)
    for col_idx, cls_id in enumerate(classes):
        out[:, int(cls_id)] = probs[:, col_idx]
    out /= out.sum(axis=1, keepdims=True)
    return out


def _fit_binary_lr(X: Any, y: np.ndarray, c_val: float = 2.0) -> tuple[LogisticRegression | None, float]:
    uniq = np.unique(y)
    if len(uniq) < 2:
        return None, float(uniq[0])
    clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs")
    clf.fit(X, y)
    return clf, 0.0


def _predict_binary_lr(model: LogisticRegression | None, fallback: float, X: Any) -> np.ndarray:
    if model is None:
        return np.full(X.shape[0], fallback, dtype=np.float32)
    return model.predict_proba(X)[:, 1].astype(np.float32)


@dataclass
class DualViewLexicalConfig:
    max_features_char: int = 120_000
    max_features_word: int = 80_000
    c_lr: float = 2.0
    lgb_estimators: int = 350
    lgb_lr: float = 0.05
    n_workers: int = 4
    seed: int = SEED


class DualViewLexicalModel:
    """Dual-View (raw + clean) Char(2..6) & Word(1..3) TF-IDF + Structural LightGBM."""

    def __init__(self, config: DualViewLexicalConfig | None = None) -> None:
        self.cfg = config or DualViewLexicalConfig()
        self.fold_artifacts: list[dict[str, Any]] = []

    def _make_vectorizers(self) -> tuple[TfidfVectorizer, TfidfVectorizer, TfidfVectorizer]:
        v_char_raw = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 6),
            max_features=self.cfg.max_features_char,
            sublinear_tf=True,
            dtype=np.float32,
        )
        v_char_clean = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 6),
            max_features=self.cfg.max_features_char,
            sublinear_tf=True,
            dtype=np.float32,
        )
        v_word_clean = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            max_features=self.cfg.max_features_word,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        return v_char_raw, v_char_clean, v_word_clean

    def fit_oof(
        self,
        train_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Train 5-fold Group CV lexical + structural LGBM and return OOF probabilities."""
        raw_texts = train_df["text"].astype(str).tolist()
        clean_texts, _, _, feat_df = preprocess_texts(raw_texts, n_workers=self.cfg.n_workers)
        folds = train_df["fold"].to_numpy(dtype=np.int32)
        unique_folds = sorted(np.unique(folds).tolist())

        y_a = train_df["label"].to_numpy(dtype=np.int32)
        y_b = techniques_to_multihot(train_df["techniques"])
        y_c = train_df["action"].to_numpy(dtype=np.int32)
        n = len(train_df)

        lr_oof_a = np.zeros((n, NUM_CLASSES), dtype=np.float32)
        lr_oof_b = np.zeros((n, NUM_TECHNIQUES), dtype=np.float32)
        lr_oof_c = np.zeros((n, NUM_ACTIONS), dtype=np.float32)

        self.fold_artifacts = []
        raw_arr = np.array(raw_texts, dtype=object)
        clean_arr = np.array(clean_texts, dtype=object)

        # Stage 1: Leak-free per-fold Dual-View TF-IDF + LogisticRegression
        for f in unique_folds:
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]

            v_cr, v_cc, v_wc = self._make_vectorizers()
            X_tr = hstack([
                v_cr.fit_transform(raw_arr[tr_idx]),
                v_cc.fit_transform(clean_arr[tr_idx]),
                v_wc.fit_transform(clean_arr[tr_idx]),
            ]).tocsr()
            X_va = hstack([
                v_cr.transform(raw_arr[va_idx]),
                v_cc.transform(clean_arr[va_idx]),
                v_wc.transform(clean_arr[va_idx]),
            ]).tocsr()

            clf_a, cls_a = _fit_multiclass_lr(X_tr, y_a[tr_idx], NUM_CLASSES, self.cfg.c_lr)
            lr_oof_a[va_idx] = _predict_full_probs(clf_a, cls_a, X_va, NUM_CLASSES)

            clf_c, cls_c = _fit_multiclass_lr(X_tr, y_c[tr_idx], NUM_ACTIONS, self.cfg.c_lr)
            lr_oof_c[va_idx] = _predict_full_probs(clf_c, cls_c, X_va, NUM_ACTIONS)

            b_models = []
            for k in range(NUM_TECHNIQUES):
                bm, fb = _fit_binary_lr(X_tr, y_b[tr_idx, k], self.cfg.c_lr)
                b_models.append((bm, fb))
                lr_oof_b[va_idx, k] = _predict_binary_lr(bm, fb, X_va)

            self.fold_artifacts.append(
                {
                    "fold": f,
                    "v_cr": v_cr,
                    "v_cc": v_cc,
                    "v_wc": v_wc,
                    "clf_a": clf_a,
                    "cls_a": cls_a,
                    "clf_c": clf_c,
                    "cls_c": cls_c,
                    "b_models": b_models,
                }
            )

        # Stage 2: LightGBM over [TF-IDF OOF probs + 40 structural features]
        X_struct = feat_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        X_lgb = np.hstack([lr_oof_a, lr_oof_b, lr_oof_c, X_struct])

        oof_a = np.zeros((n, NUM_CLASSES), dtype=np.float32)
        oof_b = np.zeros((n, NUM_TECHNIQUES), dtype=np.float32)
        oof_c = np.zeros((n, NUM_ACTIONS), dtype=np.float32)

        for idx_f, f in enumerate(unique_folds):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]

            lgb_a = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=NUM_CLASSES,
                n_estimators=self.cfg.lgb_estimators,
                learning_rate=self.cfg.lgb_lr,
                num_leaves=31,
                subsample_for_bin=50000,
                colsample_bytree=0.8,
                subsample=0.8,
                random_state=self.cfg.seed + f,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_a.fit(X_lgb[tr_idx], y_a[tr_idx])
            oof_a[va_idx] = _predict_full_probs(lgb_a, lgb_a.classes_, X_lgb[va_idx], NUM_CLASSES)

            lgb_c = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=NUM_ACTIONS,
                n_estimators=self.cfg.lgb_estimators,
                learning_rate=self.cfg.lgb_lr,
                num_leaves=31,
                colsample_bytree=0.8,
                subsample=0.8,
                random_state=self.cfg.seed + 100 + f,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_c.fit(X_lgb[tr_idx], y_c[tr_idx])
            oof_c[va_idx] = _predict_full_probs(lgb_c, lgb_c.classes_, X_lgb[va_idx], NUM_ACTIONS)

            lgb_b_models = []
            for k in range(NUM_TECHNIQUES):
                if len(np.unique(y_b[tr_idx, k])) < 2:
                    lgb_b_models.append((None, float(y_b[tr_idx, k][0])))
                    oof_b[va_idx, k] = float(y_b[tr_idx, k][0])
                else:
                    lgb_b = lgb.LGBMClassifier(
                        objective="binary",
                        n_estimators=max(150, self.cfg.lgb_estimators // 2),
                        learning_rate=self.cfg.lgb_lr,
                        num_leaves=23,
                        colsample_bytree=0.8,
                        subsample=0.8,
                        random_state=self.cfg.seed + 200 + f * 10 + k,
                        n_jobs=-1,
                        verbose=-1,
                    )
                    lgb_b.fit(X_lgb[tr_idx], y_b[tr_idx, k])
                    lgb_b_models.append((lgb_b, 0.0))
                    oof_b[va_idx, k] = lgb_b.predict_proba(X_lgb[va_idx])[:, 1].astype(np.float32)

            self.fold_artifacts[idx_f]["lgb_a"] = lgb_a
            self.fold_artifacts[idx_f]["lgb_c"] = lgb_c
            self.fold_artifacts[idx_f]["lgb_b_models"] = lgb_b_models

        return oof_a, oof_b, oof_c, feat_df

    def predict_probs(
        self,
        texts: list[str],
        chunk_size: int = 25_000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, float]]:
        """Run fast deduplicated chunked inference and measure avg/P95 per-record latency."""
        t_start = time.perf_counter()
        n_total = len(texts)
        unique_texts, inv_idx = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
        unique_list = unique_texts.tolist()
        n_uniq = len(unique_list)

        clean_texts, _, _, feat_uniq = preprocess_texts(unique_list, n_workers=self.cfg.n_workers)
        raw_arr = np.array(unique_list, dtype=object)
        clean_arr = np.array(clean_texts, dtype=object)
        X_struct = feat_uniq[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

        prob_a = np.zeros((n_uniq, NUM_CLASSES), dtype=np.float32)
        prob_b = np.zeros((n_uniq, NUM_TECHNIQUES), dtype=np.float32)
        prob_c = np.zeros((n_uniq, NUM_ACTIONS), dtype=np.float32)

        n_folds = len(self.fold_artifacts)
        chunk_latencies_ms: list[float] = []

        for start in range(0, n_uniq, chunk_size):
            c0 = time.perf_counter()
            end = min(n_uniq, start + chunk_size)
            raw_c = raw_arr[start:end]
            cln_c = clean_arr[start:end]
            st_c = X_struct[start:end]

            pa_fold_sum = np.zeros((end - start, NUM_CLASSES), dtype=np.float32)
            pb_fold_sum = np.zeros((end - start, NUM_TECHNIQUES), dtype=np.float32)
            pc_fold_sum = np.zeros((end - start, NUM_ACTIONS), dtype=np.float32)

            for art in self.fold_artifacts:
                X_sp = hstack([
                    art["v_cr"].transform(raw_c),
                    art["v_cc"].transform(cln_c),
                    art["v_wc"].transform(cln_c),
                ]).tocsr()
                lr_a = _predict_full_probs(art["clf_a"], art["cls_a"], X_sp, NUM_CLASSES)
                lr_c = _predict_full_probs(art["clf_c"], art["cls_c"], X_sp, NUM_ACTIONS)
                lr_b = np.column_stack([_predict_binary_lr(bm, fb, X_sp) for bm, fb in art["b_models"]])

                X_lgb_c = np.hstack([lr_a, lr_b, lr_c, st_c])
                pa_fold_sum += _predict_full_probs(art["lgb_a"], art["lgb_a"].classes_, X_lgb_c, NUM_CLASSES)
                pc_fold_sum += _predict_full_probs(art["lgb_c"], art["lgb_c"].classes_, X_lgb_c, NUM_ACTIONS)
                pb_cols = []
                for bm, fb in art["lgb_b_models"]:
                    if bm is None:
                        pb_cols.append(np.full(end - start, fb, dtype=np.float32))
                    else:
                        pb_cols.append(bm.predict_proba(X_lgb_c)[:, 1].astype(np.float32))
                pb_fold_sum += np.column_stack(pb_cols)

            prob_a[start:end] = pa_fold_sum / n_folds
            prob_b[start:end] = pb_fold_sum / n_folds
            prob_c[start:end] = pc_fold_sum / n_folds
            dt_ms = (time.perf_counter() - c0) * 1000.0 / max(1, end - start)
            chunk_latencies_ms.append(dt_ms)

        full_a = prob_a[inv_idx]
        full_b = prob_b[inv_idx]
        full_c = prob_c[inv_idx]
        full_feat = feat_uniq.iloc[inv_idx].reset_index(drop=True)

        total_sec = time.perf_counter() - t_start
        timing = {
            "total_seconds": float(total_sec),
            "unique_records": int(n_uniq),
            "total_records": int(n_total),
            "avg_ms_per_record": float(total_sec * 1000.0 / max(1, n_total)),
            "p95_chunk_ms_per_record": float(np.percentile(chunk_latencies_ms, 95)) if chunk_latencies_ms else 0.0,
        }
        return full_a, full_b, full_c, full_feat, timing

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"cfg": self.cfg, "fold_artifacts": self.fold_artifacts}, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "DualViewLexicalModel":
        data = joblib.load(path)
        obj = cls(config=data["cfg"])
        obj.fold_artifacts = data["fold_artifacts"]
        return obj
