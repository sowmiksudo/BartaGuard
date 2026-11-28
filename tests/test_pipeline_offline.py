"""Offline verification suite for BartaGuard pipeline."""

from __future__ import annotations

import json

import nbformat as nbf
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from transformers import BertConfig, BertModel

from scamshield.config import ROOT_DIR, SEED, SYNTH_DIR
from scamshield.corruptor import AdversarialCorruptor
from scamshield.lexical_model import DualViewLexicalConfig, DualViewLexicalModel
from scamshield.metrics import compute_competition_metrics
from scamshield.neural_multitask import MultiTaskScamClassifier
from scamshield.postprocess import PostProcessor
from scamshield.preprocess import CanonicalPreprocessor, preprocess_texts
from scamshield.submission import validate_submission
from scamshield.synth_engine import generate_mock_dataset
from scamshield.validation import assign_grouped_folds


def test_canonical_preprocessor_sample_and_adversarial() -> None:
    proc = CanonicalPreprocessor()

    # 1. Bangla ZWNJ splitting & valid ya-phala preservation
    zwnj_txt = "📲 ঘরে ব\u200cসে প্রতিদিন ১০০ টাকা আয\u200c় ক\u200cরুন। র\u200d্যাপিড ডেলিভারি"
    rec = proc.process_one(zwnj_txt)
    assert "\u200c" not in rec.clean_text
    assert "বসে" in rec.clean_text
    assert "করুন" in rec.clean_text
    assert "\u09b0\u200d\u09cd\u09af" in rec.clean_text  # Valid র‍্য preserved
    assert rec.features["zwnj_count"] >= 3

    # 2. Cyrillic homoglyphs + leetspeak + stretching + embedded noise
    homo_txt = "Amі agnt, what iste sаlаry? Rpely witttth currentP1N wkrjfejejrn"
    rec2 = proc.process_one(homo_txt)
    assert "Ami" in rec2.clean_text
    assert "salary" in rec2.clean_text
    assert "with" in rec2.clean_text
    assert "PIN" in rec2.clean_text.upper()
    assert "wkrjfejejrn" not in rec2.clean_text
    assert rec2.features["homoglyph_count"] >= 3
    assert rec2.features["noise_token_count"] >= 1
    assert rec2.is_pure_noise == 0

    # 3. Pure-noise gibberish detection vs real messages
    noise_samples = ["lkjsdfoiu xcvbnm", "zzqpwoeiru", "qzxvbn mnbvcx"]
    _, _, is_noise, _ = preprocess_texts(noise_samples + ["bKash OTP 482910. Never share it."])
    assert list(is_noise) == [1, 1, 1, 0]


def test_adversarial_corruptor_determinism() -> None:
    c1 = AdversarialCorruptor(seed=SEED)
    c2 = AdversarialCorruptor(seed=SEED)
    txt = "bKash Helpline: আপনার অ্যাকাউন্ট ভেরিফাই করতে PIN এবং OTP পাঠান।"
    assert c1.corrupt_text(txt, intensity="heavy") == c2.corrupt_text(txt, intensity="heavy")

    mock_df = generate_mock_dataset(total_rows=120, seed=SEED)
    assert len(mock_df) >= 120
    assert set(mock_df["label"].unique()) == {0, 1, 2, 3, 4, 5}


def test_composite_metrics_exact_and_renormalization() -> None:
    y_true = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "label": [0, 1, 2, 5],
        "techniques": ["NONE", "T1|T2", "T4", "NONE"],
        "action": [0, 1, 3, 0],
    })
    y_pred = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "label": [0, 1, 2, 5],
        "techniques": ["NONE", "T1|T2", "T4", "NONE"],
        "action": [0, 1, 3, 0],
        "confidence": [0.9, 0.8, 1.0, 0.9],
    })
    expected_s = (0.40 * 1.0 + 0.15 * 1.0 + 0.10 * 1.0 + 0.05 * 0.985) / 0.70
    m = compute_competition_metrics(y_true, y_pred)
    assert abs(m["composite_score"] - expected_s) < 1e-6
    assert abs(m["Calibration"] - 0.985) < 1e-6


def test_lexical_model_smoke_and_postprocessor_invariants() -> None:
    mock_df = generate_mock_dataset(total_rows=260, seed=SEED)
    noise_rows = pd.DataFrame(AdversarialCorruptor(seed=SEED).generate_pure_noise_rows(n_rows=12))
    df = pd.concat([mock_df, noise_rows], ignore_index=True)
    folded = assign_grouped_folds(df, n_splits=3, seed=SEED)

    cfg = DualViewLexicalConfig(max_features_char=3000, max_features_word=2000, lgb_estimators=30, n_workers=1)
    model = DualViewLexicalModel(cfg)
    oof_a, oof_b, oof_c, feat_tr = model.fit_oof(folded)
    assert oof_a.shape == (len(folded), 6)
    assert oof_b.shape == (len(folded), 6)
    assert oof_c.shape == (len(folded), 6)

    noise_tr = feat_tr["is_pure_noise"].to_numpy(dtype=np.int32)
    pp = PostProcessor().fit(oof_a, oof_b, oof_c, folded, is_pure_noise=noise_tr)
    pred_df = pp.predict(folded["id"].to_numpy(), oof_a, oof_b, oof_c, is_pure_noise=noise_tr)

    val = validate_submission(pred_df, allow_row_mismatch=True)
    assert val["valid"], f"Output validation failed: {val['errors']}"

    noise_preds = pred_df.loc[noise_tr == 1]
    assert len(noise_preds) >= 1
    assert (noise_preds["label"] == 0).all()
    assert (noise_preds["techniques"] == "NONE").all()
    assert (noise_preds["action"] == 0).all()


def test_synthetic_train_folds_dataset_integrity() -> None:
    folds_path = SYNTH_DIR / "train_folds.parquet"
    assert folds_path.exists(), f"Missing synthetic dataset at {folds_path}"
    df = pd.read_parquet(folds_path)
    assert len(df) == 33503
    assert set(df["label"].unique()) == {0, 1, 2, 3, 4, 5}
    assert set(df["fold"].unique()) == {0, 1, 2, 3, 4}


def test_neural_multitask_forward_backward() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = BertConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)
    backbone = BertModel(cfg)
    model = MultiTaskScamClassifier(backbone, hidden_size=64).to(device)

    input_ids = torch.randint(1, 200, (4, 24), device=device)
    attn_mask = torch.ones((4, 24), dtype=torch.long, device=device)
    lt_mask = torch.zeros((4, 24), dtype=torch.long, device=device)
    lt_mask[:, 12:] = 1

    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            la, lb, lc = model(input_ids, attn_mask, lt_mask)
            loss = (
                nn.CrossEntropyLoss()(la, torch.tensor([0, 1, 2, 4], device=device))
                + nn.BCEWithLogitsLoss()(lb, torch.zeros((4, 6), device=device))
                + nn.CrossEntropyLoss()(lc, torch.tensor([0, 1, 3, 2], device=device))
            )
    else:
        la, lb, lc = model(input_ids, attn_mask, lt_mask)
        loss = (
            nn.CrossEntropyLoss()(la, torch.tensor([0, 1, 2, 4]))
            + nn.BCEWithLogitsLoss()(lb, torch.zeros((4, 6)))
            + nn.CrossEntropyLoss()(lc, torch.tensor([0, 1, 3, 2]))
        )
    loss.backward()
    assert la.shape == (4, 6) and lb.shape == (4, 6) and lc.shape == (4, 6)
    assert torch.isfinite(loss).item()


def test_kaggle_notebooks_valid() -> None:
    nb_dir = ROOT_DIR / "kaggle_notebooks"
    expected_nbs = [
        "kaggle_01_bge_m3_2xt4.ipynb",
        "kaggle_02_qwen25_1_5b_lora_2xt4.ipynb",
        "kaggle_03_xlmr_large_2xt4.ipynb",
    ]
    for name in expected_nbs:
        path = nb_dir / name
        assert path.exists(), f"Missing {path}"
        nb = nbf.read(path, as_version=4)
        nbf.validate(nb)
        assert len(nb.cells) >= 4
        json.loads(path.read_text(encoding="utf-8"))


def test_v2_preprocessing_and_postprocess_guardrails() -> None:
    proc = CanonicalPreprocessor()

    r_phone = proc.process_one("Whatsapp us to register: +880 017XXXXXX12 or call 019XXXXXX60.")
    assert "017XXXXXX12" in r_phone.clean_text
    assert "019XXXXXX60" in r_phone.clean_text
    assert r_phone.features["has_masked_phone"] == 1.0
    assert r_phone.features["masked_phone_count"] == 2.0
    assert r_phone.features["noise_token_count"] == 0.0
    assert "PHONE:1" in r_phone.model_input_text

    r_url1 = proc.process_one("Paperfly: Pay Tk 120 fee at hxxps://paperfly-secure31[]xyz")
    assert r_url1.features["has_url"] == 1.0
    assert r_url1.features["has_suspicious_tld"] == 1.0
    r_url2 = proc.process_one("Offer link: h77p5://5k1tto[]c0m[]bd/promo")
    assert r_url2.features["has_url"] == 1.0
    assert "hxxps://" in r_url2.clean_text

    r_meta = proc.process_one(
        "[Sender]: Someone from 'Upay helpline' messaged me: 'Share your 6-digit OTP' ||| [You]: eta scam bhai, block kor"
    )
    assert r_meta.features["has_meta_quote_frame"] == 1.0

    r_decoy = proc.process_one(
        "SABDHAN! SURECASH: APNAR WALLET LIMIT BARANO HOBE. CARD NUMBER, EXPIRY AR CVV DEN. KAUKE BOLBEN NA."
    )
    assert r_decoy.features["has_secrecy_phrase"] == 1.0
    assert r_decoy.features["has_credential_ask"] == 1.0
    assert r_decoy.features["has_secrecy_plus_cred_ask"] == 1.0

    r_wrap = proc.process_one(
        "Subject: Important notice regarding your account. Dear Sir/Madam, Tk 1,500 credited. Regards, Bank Team"
    )
    assert r_wrap.features["has_email_auto_wrapper"] == 1.0

    r_call = proc.process_one("Caller: Your parcel is held. ||| You: hmm ||| Caller: Pay Tk 100 fee.")
    assert r_call.features["has_call_transcript_style"] == 1.0
    assert r_call.features["has_payment_fee_ask"] == 1.0

    pp = PostProcessor()
    pa = np.array([[0.01, 0.01, 0.05, 0.02, 0.90, 0.01]])
    pb = np.array([[0.9, 0.1, 0.8, 0.1, 0.2, 0.1]])
    pc = np.array([[0.05, 0.05, 0.35, 0.45, 0.05, 0.05]])
    pred = pp.predict(
        ids=np.array([1]),
        prob_a=pa,
        prob_b=pb,
        prob_c=pc,
        has_pay_plus_link=np.array([1]),
    )
    assert int(pred.loc[0, "action"]) == 2

    pred_p1 = pp.predict(
        ids=np.array([2]),
        prob_a=pa,
        prob_b=np.array([[0.8, 0.90, 0.2, 0.1, 0.2, 0.1]]),
        prob_c=pc,
        has_cred_ask=np.array([1]),
    )
    assert int(pred_p1.loc[0, "label"]) == 1
    assert int(pred_p1.loc[0, "action"]) == 1
    assert "T2" in str(pred_p1.loc[0, "techniques"])
