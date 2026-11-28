#!/usr/bin/env python3
"""Generate synthetic multilingual fraud/scam supervision data (Wave 1, 2, or 3)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import SEED, SYNTH_DIR, ensure_dirs, load_env
from scamshield.synth_engine import generate_mock_dataset, run_synthetic_generation


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-LLM Synthetic Supervision Engine")
    parser.add_argument("--wave", type=int, choices=[1, 2, 3], default=1, help="Wave 1=10k, Wave 2=40k, Wave 3=6.5k targeted")
    parser.add_argument("--rows", type=int, default=None, help="Explicit target row count override")
    parser.add_argument("--output", type=Path, default=None, help="Output parquet path")
    parser.add_argument("--dry-run", action="store_true", help="Generate 50 rows only")
    parser.add_argument("--mock", action="store_true", help="Run offline deterministic generator (no API calls)")
    parser.add_argument("--no-judge", action="store_true", help="Skip cross-family LLM judge pass")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--budget-cap", type=float, default=None, help="Optional local USD stop cap (None = rely on OpenRouter key cap)")
    parser.add_argument("--targeted", action="store_true", help="Enable Wave-2/3 targeted hard-boundary & rare-action oversampling")
    parser.add_argument("--merge-with", type=Path, default=None, help="Optional existing parquet (e.g. wave1_gold.parquet) to merge with")
    args = parser.parse_args()

    ensure_dirs()
    load_env()

    if args.dry_run:
        target_rows = 50
        default_out = SYNTH_DIR / "dry_run_50.parquet"
    elif args.wave == 1:
        target_rows = args.rows or 10_000
        default_out = SYNTH_DIR / "wave1_gold.parquet"
    elif args.wave == 2:
        target_rows = args.rows or 40_000
        default_out = SYNTH_DIR / "gold_40k.parquet"
    else:
        target_rows = args.rows or 6_500
        default_out = SYNTH_DIR / "gold_34k.parquet"

    out_path = args.output or default_out

    if args.mock:
        df = generate_mock_dataset(total_rows=target_rows, seed=SEED)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)
        print(f"[MockSynth] Saved {len(df)} offline rows to {out_path}")
        return

    seed_offset = 2026 if args.wave == 2 else (3030 if args.wave == 3 else 0)
    asyncio.run(
        run_synthetic_generation(
            total_rows=target_rows,
            output_path=out_path,
            enable_judge=not args.no_judge,
            max_concurrency=args.concurrency,
            budget_cap_usd=args.budget_cap,
            seed=SEED + seed_offset,
            targeted_wave2=(args.targeted and args.wave != 3),
            targeted_wave3=(args.wave == 3 or (args.targeted and args.wave == 3)),
            merge_with_path=args.merge_with,
        )
    )


if __name__ == "__main__":
    main()
