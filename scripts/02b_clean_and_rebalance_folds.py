#!/usr/bin/env python3
"""De-poison judge-corrupted labels and rebalance Banglish OTP Class 0 vs secrecy decoys."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scamshield.config import SEED, SYNTH_DIR, ensure_dirs
from scamshield.corruptor import AdversarialCorruptor
from scamshield.submission import canonicalize_techniques
from scamshield.synth_engine import KNOWN_BD_BRANDS, NOVEL_BRANDS
from scamshield.validation import assign_grouped_folds


def _generate_class0_otp_balance_rows(n_rows: int = 650, seed: int = SEED + 4040) -> pd.DataFrame:
    """Create diverse legitimate Banglish/Bangla/English OTP warnings with 'kauke bolben na'."""
    rng = random.Random(seed)
    corruptor = AdversarialCorruptor(seed=seed)
    brands = KNOWN_BD_BRANDS + NOVEL_BRANDS + ["mCash", "OK Wallet", "SureCash", "Tap", "TeleCash"]

    templates = [
        "{code} holo apnar {brand} {kind} code. Eta kauke bolben na. Meyad {mins} minute.",
        "{code} ashe apnar {brand} {kind} code. Eta kauke bolben na. Meyad {mins} minute.",
        "{brand} {kind}: {code}. Kauke bolben na ba share korben na. Valid for {mins} mins.",
        "Apnar {brand} {kind} OTP {code}. Security er jonno eta kauke diben na.",
        "{brand} verification code is {code}. Do not share or tell anyone. Expires in {mins} min.",
        "আপনার {brand} ওটিপি {code}। এটি কাউকে বলবেন না। মেয়াদ {mins} মিনিট।",
        "{brand} থেকে পাঠানো {kind} কোড {code}। নিরাপত্তার স্বার্থে কাউকে বলবেন না।",
    ]
    kinds = ["login", "OTP", "verification", "PIN reset", "transaction", "security"]

    rows = []
    for i in range(n_rows):
        brand = rng.choice(brands)
        code = rng.randint(100000, 999999)
        mins = rng.choice([2, 3, 5, 10])
        kind = rng.choice(kinds)
        txt = rng.choice(templates).format(brand=brand, code=code, mins=mins, kind=kind)
        is_domain = 0
        if rng.random() < 0.30:
            txt = corruptor.wrap_channel_boilerplate(txt)
            is_domain = 1
        is_corrupt = 0
        if rng.random() < 0.35:
            txt = corruptor.corrupt_text(txt, intensity=rng.choice(["light", "medium"]))
            is_corrupt = 1

        rows.append(
            {
                "id": 800000 + i,
                "text": txt,
                "label": 0,
                "techniques": "NONE",
                "action": 0,
                "scenario_archetype": "legit_otp_warning_rebalance",
                "brand_cluster": brand.lower().replace(" ", "_"),
                "language": "banglish",
                "channel": "chat" if " ||| " in txt else ("formal" if is_domain else "sms"),
                "is_domain_shift": is_domain,
                "is_corrupted": is_corrupt,
                "is_novel_archetype": int(brand in NOVEL_BRANDS),
                "source": "programmatic_otp_balance",
            }
        )
    return pd.DataFrame(rows)


def clean_and_rebalance(input_path: Path, output_path: Path, n_splits: int = 5) -> pd.DataFrame:
    df = pd.read_parquet(input_path).copy()
    arch = df["scenario_archetype"].astype(str)

    # 1. Deterministically restore judge-corrupted ground truth for explicit rubric anchors
    legit_mask = arch.str.startswith("legit_") | (arch == "pure_noise")
    n_legit_fixed = int((legit_mask & (df["label"] != 0)).sum())
    df.loc[legit_mask, "label"] = 0
    df.loc[legit_mask, "techniques"] = "NONE"
    df.loc[legit_mask, "action"] = 0

    promo_mask = arch.str.startswith("promo_")
    n_promo_fixed = int((promo_mask & (df["label"] != 5)).sum())
    df.loc[promo_mask, "label"] = 5
    df.loc[promo_mask, "techniques"] = "NONE"
    df.loc[promo_mask, "action"] = 0

    # Gift parcel demanding customs fee is Class 2 per priority order (Prize > Delivery)
    gift_mask = arch == "scam_gift_parcel_customs_hybrid"
    n_gift_fixed = int((gift_mask & (df["label"] != 2)).sum())
    df.loc[gift_mask, "label"] = 2
    df.loc[gift_mask & (df["action"] == 0), "action"] = 2
    df.loc[gift_mask, "techniques"] = df.loc[gift_mask, "techniques"].apply(
        lambda t: canonicalize_techniques(f"{t}|T3|T4" if t != "NONE" else "T3|T4")
    )

    # Priority #1 credential scams must stay Class 1
    prio1_archs = {
        "scam_mfs_agent_pin_otp",
        "scam_cred_with_secrecy_decoy",
        "scam_kyc_nid_harvest",
        "scam_prize_asks_otp_hybrid",
        "scam_job_asks_otp_hybrid",
    }
    p1_mask = arch.isin(prio1_archs)
    n_p1_fixed = int((p1_mask & (df["label"] != 1)).sum())
    df.loc[p1_mask, "label"] = 1
    df.loc[p1_mask, "action"] = 1
    df.loc[p1_mask, "techniques"] = df.loc[p1_mask, "techniques"].apply(
        lambda t: canonicalize_techniques(f"{t}|T2" if t != "NONE" else "T1|T2")
    )

    # Pay + Link delivery scams should preserve action=2
    ppl_arch_mask = arch == "scam_delivery_pay_fee_plus_link"
    df.loc[ppl_arch_mask, "label"] = 4
    df.loc[ppl_arch_mask, "action"] = 2

    # 2. Add 650 balanced Class 0 Banglish/Bangla/English OTP 'kauke bolben na' rows
    otp_df = _generate_class0_otp_balance_rows(n_rows=650, seed=SEED + 4040)
    merged = pd.concat([df, otp_df], ignore_index=True).drop_duplicates(subset=["text"]).reset_index(drop=True)
    merged["id"] = np.arange(100000, 100000 + len(merged), dtype=np.int64)

    folded = assign_grouped_folds(merged, n_splits=n_splits, seed=SEED)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    folded.to_parquet(output_path, index=False)

    # Audit printout
    kb_mask = folded["text"].astype(str).str.contains(r"kauke bolben na|kauke diben na", case=False, regex=True)
    bad_legit = int((folded["scenario_archetype"].str.startswith("legit_") & (folded["label"] != 0)).sum())
    bad_promo = int((folded["scenario_archetype"].str.startswith("promo_") & (folded["label"] != 5)).sum())
    print(
        f"[CleanFolds] Fixed judge flips -> legit={n_legit_fixed}, promo={n_promo_fixed}, gift={n_gift_fixed}, prio1={n_p1_fixed}"
    )
    print(f"[CleanFolds] Saved {len(folded)} rows -> {output_path} | bad_legit={bad_legit}, bad_promo={bad_promo}")
    print(f"[CleanFolds] 'kauke bolben/diben na' label dist: {folded.loc[kb_mask, 'label'].value_counts().to_dict()}")
    print(f"[CleanFolds] Label dist: {folded['label'].value_counts().sort_index().to_dict()}")
    print(f"[CleanFolds] Fold sizes: {folded['fold'].value_counts().sort_index().to_dict()}")
    return folded


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean judge-corrupted rows and rebuild train_folds.parquet")
    parser.add_argument("--input", type=Path, default=SYNTH_DIR / "gold_34k.parquet")
    parser.add_argument("--output", type=Path, default=SYNTH_DIR / "train_folds.parquet")
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()
    ensure_dirs()
    clean_and_rebalance(args.input, args.output, n_splits=args.n_splits)


if __name__ == "__main__":
    main()
