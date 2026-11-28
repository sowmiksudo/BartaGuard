# BartaGuard — Multilingual Scam & Phishing Conversation Intelligence

**BartaGuard** is an open-source multi-task NLP pipeline for detecting scams, phishing attempts, manipulation techniques, and induced user actions across **English**, **Bangla (Unicode)**, **Banglish (Romanized Bangla)**, and code-switched multi-turn conversations.

It ships with a ready-to-train **33,503-conversation 5-fold dataset** (`data/synthetic/train_folds.parquet`), a deterministic multilingual de-obfuscation & 48-feature extraction engine, a fast CPU lexical baseline, multi-task neural backbones (`XLM-RoBERTa-Large`, `BGE-M3`, `Qwen2.5-1.5B` LoRA, `mDeBERTa-v3`), and Level-2 ensembling with calibrated confidence scores.

---

## Architecture Pipeline (Starting From `train_folds.parquet`)

```mermaid
flowchart TD
    DB[("Pre-Built Synthetic Dataset<br/>data/synthetic/train_folds.parquet<br/>33,503 rows · 5 StratifiedGroupKFold Splits")] --> Prep

    subgraph Prep["1. Stateless Normalization & Feature Engineering (src/scamshield/preprocess.py)"]
        direction TB
        Norm["ZWNJ/ZWSP Repair (preserving র‍্য)<br/>Cyrillic/Greek Homoglyph Folding<br/>Leetspeak & Defanged URL Fix ([] / h77p5)<br/>Masked Phone Preservation & Noise Filter"]
        Feats["48 Structural & Domain Signals<br/>(credential asks, secrecy decoys,<br/>Pay+Link signals, meta-quote frames, turns)"]
        Norm --> Feats
    end

    Prep --> L1

    subgraph L1["2. Level-1 Multi-Task Models (5-Fold Group-Safe OOF + Inference)"]
        direction LR
        Lex["Dual-View Lexical + LightGBM<br/>Char(2-6) & Word(1-3) TF-IDF<br/>+ 48 Structural Features"]
        XLMR["XLM-RoBERTa-Large<br/>Mean/Max/LastTurn Pool<br/>Causal Heads: B -> A -> C"]
        BGEM3["BAAI/bge-m3<br/>Mean/Max/LastTurn Pool<br/>Causal Heads: B -> A -> C"]
        Qwen["Qwen2.5-1.5B (PEFT LoRA r=16)<br/>Single-Pass Sequence Classifier<br/>Causal Heads: B -> A -> C"]
        DeBERTa["mDeBERTa-v3-base<br/>Multilingual Disentangled<br/>Attention Backbone"]
    end

    L1 --> L2

    subgraph L2["3. Level-2 Ensembling & Calibration"]
        direction TB
        Blend["Option A: Neural-Heavy Blend +<br/>L2-Regularized Cross-Task LR (Task B)"]
        Stack["Option B: 5-Fold LightGBM + CatBoost<br/>Meta-Stacker over OOF + Disagreement + 48 Feats"]
    end

    L2 --> Post

    subgraph Post["4. Guardrails, Coupling & Calibration (src/scamshield/postprocess.py)"]
        direction TB
        Guards["Taxonomy Guardrails & Hard Coupling<br/>• Pure noise -> Class 0<br/>• Class {0, 5} <=> Techniques=NONE & Action=0"]
        Calib["Brier Confidence Calibration<br/>Temperature Scaling + Disagreement Penalty<br/>or Logistic + Isotonic Calibrator"]
        Guards --> Calib
    end

    Post --> Out(["Structured Predictions CSV<br/>id · label (0..5) · techniques (T1..T6) · action (0..5) · confidence"])
```

---

## Multi-Task Taxonomy

For every message or `|||`-delimited conversation, BartaGuard predicts four coupled outputs:

### Task A — Message Category (`label`: `0–5`)
| ID | Category | Description |
| --- | --- | --- |
| `0` | **Legitimate** | Genuine transactional alerts, OTP notices, personal chats, or scam warnings |
| `1` | **MFS / OTP Scam** | PIN, OTP, CVV, NID, or credential harvesting; mistaken-transfer scams |
| `2` | **Prize / Lottery Scam** | Fake winnings, cashback, gifts, or stipends requiring deceptive action |
| `3` | **Fake Job / Investment** | Task-based earning schemes, recruitment/visa fee scams, or crypto lures |
| `4` | **Delivery / Parcel Phishing** | Fake courier, customs clearance fee, or tracking-link phishing |
| `5` | **Promotional Spam** | Unsolicited non-fraudulent marketing or commercial blasts |

### Task B — Social-Engineering Techniques (`techniques`: `T1–T6` or `NONE`)
* `T1`: Authority or organization impersonation
* `T2`: Credential, OTP, PIN, or sensitive-information harvesting
* `T3`: Advance-fee or payment deception
* `T4`: Prize, reward, lottery, or cashback baiting
* `T5`: Urgency, threat, pressure, or social-engineering manipulation
* `T6`: Task-based earning, fake job, investment, or financial manipulation

### Task C — Induced User Action (`action`: `0–5`)
* `0`: No suspicious action requested / informational only (enforced whenever `label` is `0` or `5`)
* `1`: Share, enter, or disclose confidential information or credentials
* `2`: Transfer money, pay a fee, or make a financial transaction
* `3`: Click, open, or visit a link or website
* `4`: Install an application (`.apk`), join a group, or complete a task
* `5`: Contact, call, reply to, or communicate with the sender

### Task D — Confidence (`confidence`: `0.0–1.0`)
* Calibrated probability that the predicted Task A class is correct, evaluated via `1 - BrierScore`.

---

## 5-Fold Out-of-Fold Benchmarks

Measured on the 33,503-row stratified group-safe synthetic dataset (`data/synthetic/train_folds.parquet`):

| Model / Ensemble | Composite `S` | Task A (`F_A`) | Task B (`F_B`) | Task C (`F_C`) | Calibration |
| --- | --- | --- | --- | --- | --- |
| `FacebookAI/xlm-roberta-large` | `0.96562` | `0.9808` | `0.9084` | `0.9358` | `0.9854` |
| `BAAI/bge-m3` | `0.96502` | `0.9800` | `0.9096` | `0.9338` | `0.9853` |
| `Dual-View TF-IDF + LightGBM` (`lexical`) | `0.95796` | `0.9709` | `0.9190` | `0.9199` | `0.9764` |
| `Qwen/Qwen2.5-1.5B` (PEFT LoRA `r=16`) | `0.95052` | `0.9689` | `0.8833` | `0.9123` | `0.9771` |
| **5-Model Neural Blend + Regularized Cross-Task LR** | `0.96998` | `0.9826` | `0.9291` | `0.9370` | `0.9819` |
| **4-Model Level-2 LightGBM Meta-Stacker** | `0.97053` | `0.9825` | `0.9305` | `0.9400` | `0.9865` |

*(Note: `microsoft/mdeberta-v3-base` was evaluated on an earlier 27,544-row split at `S = 0.93408` and is included as an optional 5th backbone during blending.)*

---

## Quickstart

### 1. Installation
Requires Python `>= 3.12`:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Offline Verification Suite
Verifies text normalization, adversarial corruption, composite metrics, lexical training, post-processing invariants, neural forward/backward pass, and dataset integrity:
```bash
pytest tests/test_pipeline_offline.py
```

### 3. Train & Infer on Your Own CSV
Prepare an inference CSV with columns `id,text` (for example `data/input.csv`).

**Option A — Fast CPU Lexical Model (`~1–2 min`):**
```bash
python scripts/03_train_lexical.py \
  --folds data/synthetic/train_folds.parquet \
  --test-csv data/input.csv \
  --workers 4
```

**Option B — Neural Multi-Task Backbones (GPU):**
Train locally via `scripts/04_train_neural.py` or in parallel on `2× T4` GPUs using the ready-made notebooks in `kaggle_notebooks/`:
```bash
python scripts/04_train_neural.py \
  --model-name BAAI/bge-m3 \
  --alias bge_m3 \
  --folds data/synthetic/train_folds.parquet \
  --test-csv data/input.csv
```

**Option C — Level-2 Ensembling & Output Validation:**
Place `<alias>_oof.npz` in `artifacts/oof/` and `<alias>_test.npz` in `artifacts/test/`, then run:
```bash
# Fast LightGBM meta-stacker across all discovered Level-1 models
python scripts/05c_fast_stack_all4.py --folds data/synthetic/train_folds.parquet --test-csv data/input.csv

# Or neural-heavy probability blend + regularized cross-task LR
python scripts/05d_blend_all5_fast.py --folds data/synthetic/train_folds.parquet --test-csv data/input.csv

# Validate output CSV schema and taxonomy coupling
python scripts/06_validate_submission.py --submission submissions/submission_all4_aggressive_macrof1.csv
```

---

## Repository Structure

```text
├── data/
│   └── synthetic/
│       └── train_folds.parquet          # Pre-built 33,503-row 5-fold multilingual dataset
├── kaggle_notebooks/
│   ├── build_kaggle_notebooks.py        # Generator for 2x T4 parallel training notebooks
│   ├── kaggle_01_bge_m3_2xt4.ipynb
│   ├── kaggle_02_qwen25_1_5b_lora_2xt4.ipynb
│   └── kaggle_03_xlmr_large_2xt4.ipynb
├── scripts/
│   ├── 01_generate_synthetic.py         # Optional multi-LLM synthetic data generator
│   ├── 02_build_folds.py                # StratifiedGroupKFold dataset splitter
│   ├── 02b_clean_and_rebalance_folds.py # Deterministic label repair & balancing
│   ├── 03_train_lexical.py              # CPU TF-IDF + structural LightGBM pipeline
│   ├── 04_train_neural.py               # Single/multi-fold neural backbone trainer
│   ├── 05_train_stacker.py              # Full LightGBM + CatBoost Level-2 stacker
│   ├── 05c_fast_stack_all4.py           # Fast LightGBM Level-2 stacker
│   ├── 05d_blend_all5_fast.py           # Neural-heavy blend + regularized LR (Task B)
│   └── 06_validate_submission.py        # Output schema & invariant validator
├── src/scamshield/
│   ├── config.py                        # Taxonomy labels, weights, and path defaults
│   ├── preprocess.py                    # Canonical de-obfuscator & 48 structural features
│   ├── corruptor.py                     # Seeded Bangla/Banglish adversarial corruptor
│   ├── lexical_model.py                 # Dual-view TF-IDF + LightGBM classifier
│   ├── neural_multitask.py              # Multi-task pooling & causal head architecture
│   ├── meta_stacker.py                  # Cross-task meta-feature builder & stacker
│   ├── postprocess.py                   # Macro-F1 multiplier search & Brier calibrator
│   ├── metrics.py                       # Composite multi-task evaluation metric
│   ├── submission.py                    # Coupling invariants & schema validation
│   ├── validation.py                    # StratifiedGroupKFold splitting
│   └── synth_engine.py                  # Multi-LLM scenario grid synthesis engine
├── tests/
│   └── test_pipeline_offline.py         # Offline pipeline & guardrail verification suite
├── pyproject.toml
└── requirements.txt
```
