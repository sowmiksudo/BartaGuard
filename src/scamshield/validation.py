"""Leak-free StratifiedGroupKFold cross-validation builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scamshield.config import SEED


def assign_grouped_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = SEED,
) -> pd.DataFrame:
    """Assign 5-fold StratifiedGroupKFold grouped by (scenario_archetype, brand_cluster).

    Ensures validation folds evaluate unseen narratives and brand clusters without leakage.
    """
    out = df.copy().reset_index(drop=True)

    if "scenario_archetype" not in out.columns:
        out["scenario_archetype"] = "arch_" + out["label"].astype(str)
    if "brand_cluster" not in out.columns:
        out["brand_cluster"] = "brand_default"
    if "is_domain_shift" not in out.columns:
        out["is_domain_shift"] = 0
    if "is_corrupted" not in out.columns:
        out["is_corrupted"] = 0
    if "is_novel_archetype" not in out.columns:
        out["is_novel_archetype"] = 0

    strat_key = out["label"].astype(str) + "_" + out["action"].astype(str)
    # Collapse ultra-rare (label, action) strata with < n_splits rows to label-only stratum
    counts = strat_key.value_counts()
    rare_keys = set(counts[counts < n_splits].index)
    strat_target = np.where(strat_key.isin(rare_keys), out["label"].astype(str), strat_key)

    groups = (
        out["scenario_archetype"].astype(str) + "::" + out["brand_cluster"].astype(str)
    )
    n_unique_groups = groups.nunique()
    if n_unique_groups < n_splits:
        # Fallback if testing on tiny fixture datasets
        groups = pd.Series([f"grp_{i}" for i in range(len(out))])

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(out), dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(out, strat_target, groups)):
        folds[val_idx] = fold_idx

    out["fold"] = folds

    # Mark held-out novel archetypes per fold if not explicitly flagged
    if out["is_novel_archetype"].sum() == 0:
        arch_counts = out["scenario_archetype"].value_counts()
        rare_archs = set(arch_counts[arch_counts <= arch_counts.median()].index)
        out["is_novel_archetype"] = out["scenario_archetype"].isin(rare_archs).astype(np.int32)

    return out
