"""Central configuration, constants, and directory paths for BartaGuard."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

SEED: int = 42
NUM_CLASSES: int = 6
NUM_TECHNIQUES: int = 6
NUM_ACTIONS: int = 6

CLASS_NAMES: dict[int, str] = {
    0: "Legitimate",
    1: "MFS/OTP scam",
    2: "Prize/lottery scam",
    3: "Fake job/investment",
    4: "Delivery/parcel phishing",
    5: "Promotional spam",
}

TECHNIQUE_CODES: list[str] = ["T1", "T2", "T3", "T4", "T5", "T6"]
TECHNIQUE_NAMES: dict[str, str] = {
    "T1": "Authority or organization impersonation",
    "T2": "Credential, OTP, PIN, or sensitive-information harvesting",
    "T3": "Advance-fee or payment deception",
    "T4": "Prize, reward, lottery, or cashback baiting",
    "T5": "Urgency, threat, pressure, trust-building, or social-engineering manipulation",
    "T6": "Task-based earning, fake job, investment, or financial manipulation",
}

ACTION_NAMES: dict[int, str] = {
    0: "No suspicious action requested / informational only",
    1: "Share, enter, or disclose confidential information or credentials",
    2: "Transfer money, pay a fee, or make a financial transaction",
    3: "Click, open, or visit a link or website",
    4: "Install an application, join a group, or complete a task",
    5: "Contact, call, reply to, or communicate with the sender or another party",
}

# Stop at first match when multiple categories apply (Task A Labeling Guide)
PRIORITY_ORDER: list[int] = [1, 2, 4, 3, 5, 0]

# Composite evaluation metric weights
METRIC_WEIGHTS: dict[str, float] = {
    "F_A": 0.40,
    "F_B": 0.15,
    "F_C": 0.10,
    "F_domain": 0.10,
    "F_robust": 0.10,
    "Calibration": 0.05,
    "F_novel": 0.10,
}

ROOT_DIR: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT_DIR / "data"
SYNTH_DIR: Path = DATA_DIR / "synthetic"
ARTIFACTS_DIR: Path = ROOT_DIR / "artifacts"
OOF_DIR: Path = ARTIFACTS_DIR / "oof"
TEST_PRED_DIR: Path = ARTIFACTS_DIR / "test"
CHECKPOINTS_DIR: Path = ARTIFACTS_DIR / "checkpoints"
SUBMISSIONS_DIR: Path = ROOT_DIR / "submissions"


def ensure_dirs() -> None:
    """Create standard output and artifact directories if missing."""
    for d in (SYNTH_DIR, ARTIFACTS_DIR, OOF_DIR, TEST_PRED_DIR, CHECKPOINTS_DIR, SUBMISSIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_env(env_path: str | Path | None = None) -> None:
    """Load environment variables from .env without failing if missing."""
    path = Path(env_path) if env_path else (ROOT_DIR / ".env")
    if path.exists():
        load_dotenv(dotenv_path=path, override=False)


def get_env(key: str, default: str = "") -> str:
    """Read environment variable after loading .env."""
    load_env()
    return os.environ.get(key, default).strip()
