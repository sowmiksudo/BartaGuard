"""Submission formatting, hard invariant validation, and schema verification."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from scamshield.config import DATA_DIR, TECHNIQUE_CODES

_TECH_REGEX = re.compile(r"^(NONE|T[1-6](\|T[1-6])*)$")
REQUIRED_COLUMNS = ["id", "label", "techniques", "action", "confidence"]


def canonicalize_techniques(codes: Iterable[str] | str) -> str:
    """Normalize technique codes into canonical sorted 'T1|T2' order or 'NONE'."""
    if isinstance(codes, str):
        raw = [c.strip().upper() for c in codes.split("|") if c.strip()]
    else:
        raw = [str(c).strip().upper() for c in codes if str(c).strip()]
    valid_set = {c for c in raw if c in TECHNIQUE_CODES}
    if not valid_set:
        return "NONE"
    ordered = [c for c in TECHNIQUE_CODES if c in valid_set]
    return "|".join(ordered)


def enforce_label_coupling(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce mandatory taxonomy invariants between label, techniques, and action."""
    out = df.copy()
    non_scam = out["label"].isin([0, 5])
    out.loc[non_scam, "techniques"] = "NONE"
    out.loc[non_scam, "action"] = 0
    out["techniques"] = out["techniques"].map(canonicalize_techniques)
    out["label"] = out["label"].astype(int)
    out["action"] = out["action"].astype(int)
    out["confidence"] = np.clip(out["confidence"].astype(float), 0.001, 0.999)
    return out


def validate_submission(
    sub_df: pd.DataFrame,
    template_path: str | Path | None = None,
    allow_row_mismatch: bool = False,
) -> dict[str, object]:
    """Validate submission format, types, bounds, invariants, and ID alignment."""
    errors: list[str] = []

    if list(sub_df.columns) != REQUIRED_COLUMNS:
        errors.append(f"Columns mismatch: got {list(sub_df.columns)}, expected {REQUIRED_COLUMNS}")
        return {"valid": False, "errors": errors}

    if sub_df.isna().any().any():
        null_cols = sub_df.columns[sub_df.isna().any()].tolist()
        errors.append(f"Found NaN/null values in columns: {null_cols}")

    if template_path is None:
        template_path = DATA_DIR / "sample_submission.csv"
    template_path = Path(template_path)

    if not allow_row_mismatch and template_path.exists():
        tmpl_ids = pd.read_csv(template_path, usecols=["id"])["id"]
        if len(sub_df) != len(tmpl_ids):
            errors.append(f"Row count mismatch: got {len(sub_df)}, expected {len(tmpl_ids)}")
        elif not np.array_equal(sub_df["id"].to_numpy(), tmpl_ids.to_numpy()):
            errors.append("ID order or values do not match template IDs")

    if sub_df["id"].duplicated().any():
        errors.append("Duplicate IDs found")

    if not sub_df["label"].isin(range(6)).all():
        errors.append("Invalid label values outside 0..5")

    if not sub_df["action"].isin(range(6)).all():
        errors.append("Invalid action values outside 0..5")

    conf = sub_df["confidence"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(conf)) or np.any(conf < 0.0) or np.any(conf > 1.0):
        errors.append("Confidence values must be finite and in [0, 1]")

    tech_str = sub_df["techniques"].astype(str)
    bad_regex = ~tech_str.str.match(_TECH_REGEX)
    if bad_regex.any():
        errors.append(f"Invalid techniques format in {int(bad_regex.sum())} rows")

    # Duplicate technique codes inside a row
    has_dups = tech_str.apply(lambda s: s != "NONE" and len(s.split("|")) != len(set(s.split("|"))))
    if has_dups.any():
        errors.append(f"Duplicate technique codes inside {int(has_dups.sum())} rows")

    # Coupling check: label in {0, 5} <=> (NONE and action == 0)
    non_scam = sub_df["label"].isin([0, 5])
    bad_non_scam = non_scam & ((tech_str != "NONE") | (sub_df["action"] != 0))
    if bad_non_scam.any():
        errors.append(f"Coupling violation: {int(bad_non_scam.sum())} non-scam rows have techniques!=NONE or action!=0")

    bad_scam = (~non_scam) & ((tech_str == "NONE") | (sub_df["action"] == 0))
    if bad_scam.any():
        errors.append(f"Coupling violation: {int(bad_scam.sum())} scam rows have techniques==NONE or action==0")

    summary = {
        "valid": len(errors) == 0,
        "errors": errors,
        "n_rows": int(len(sub_df)),
        "label_dist": sub_df["label"].value_counts(normalize=True).round(4).to_dict(),
        "action_dist": sub_df["action"].value_counts(normalize=True).round(4).to_dict(),
        "confidence_mean": float(np.mean(conf)),
        "confidence_std": float(np.std(conf)),
    }
    return summary
