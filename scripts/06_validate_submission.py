#!/usr/bin/env python3
"""Validate prediction CSV against schema, bounds, IDs, and taxonomy invariants."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.submission import validate_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate BartaGuard prediction CSV")
    parser.add_argument("--submission", type=Path, required=True, help="Path to predictions CSV")
    parser.add_argument("--template", type=Path, default=None, help="Optional CSV with expected 'id' column")
    parser.add_argument("--allow-row-mismatch", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.submission)
    summary = validate_submission(
        df,
        template_path=args.template,
        allow_row_mismatch=args.allow_row_mismatch or (args.template is None),
    )
    print(json.dumps(summary, indent=2))
    if not summary["valid"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
