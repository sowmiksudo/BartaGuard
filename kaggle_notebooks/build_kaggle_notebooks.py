#!/usr/bin/env python3
"""Generate 3 self-contained Kaggle 2x T4 notebooks using nbformat.

Features:
- Writes a real worker module (/kaggle/working/scam_worker.py) so spawn multiprocessing
  works 100% reliably inside Kaggle Jupyter kernels.
- Parallel 2x T4 fold training (GPU 0: folds [0,2,4], GPU 1: folds [1,3]).
- Compact checkpoints (float16 trainable-only for LoRA ~40MB/fold; float16 for encoders ~1.1GB/fold).
- Keeps only Top-3 checkpoints by validation F_A before running 2x T4 sharded 500k inference.
- Pre-tokenizes sorted batches once as int32/uint8 (~110MB CPU RAM) + half-precision inference backbone.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

OUT_DIR = Path(__file__).resolve().parent

NOTEBOOK_CONFIGS = [
    {
        "filename": "kaggle_01_bge_m3_2xt4.ipynb",
        "title": "BartaGuard — Model 1: BAAI/bge-m3 (Fast 2x T4 Parallel)",
        "model_name": "BAAI/bge-m3",
        "alias": "bge_m3",
        "max_len": 256,
        "epochs": 2,
        "batch_size": 16,
        "grad_accum": 2,
        "lr": 2.0e-5,
        "use_lora": False,
        "max_tokens_infer": 28672,
        "infer_top_k": 3,
    },
    {
        "filename": "kaggle_02_qwen25_1_5b_lora_2xt4.ipynb",
        "title": "BartaGuard — Model 3: Qwen/Qwen2.5-1.5B LoRA (Fast 2x T4 Parallel)",
        "model_name": "Qwen/Qwen2.5-1.5B",
        "alias": "qwen25_lora",
        "max_len": 256,
        "epochs": 2,
        "batch_size": 8,
        "grad_accum": 3,
        "lr": 1.5e-4,
        "use_lora": True,
        "max_tokens_infer": 20480,
        "infer_top_k": 3,
    },
    {
        "filename": "kaggle_03_xlmr_large_2xt4.ipynb",
        "title": "BartaGuard — Model 4: FacebookAI/xlm-roberta-large (Fast 2x T4 Parallel)",
        "model_name": "FacebookAI/xlm-roberta-large",
        "alias": "xlmr_large",
        "max_len": 256,
        "epochs": 2,
        "batch_size": 12,
        "grad_accum": 2,
        "lr": 1.8e-5,
        "use_lora": False,
        "max_tokens_infer": 24576,
        "infer_top_k": 3,
    },
]

WORKER_MODULE_CODE = '''import gc, os, re, time, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

os.environ["TOKENIZERS_PARALLELISM"] = "false"
SEED = 42
NUM_CLASSES = 6
NUM_TECHNIQUES = 6
NUM_ACTIONS = 6
TECHNIQUE_CODES = ["T1", "T2", "T3", "T4", "T5", "T6"]

_ZWSP_CHARS = ("\\u200b", "\\u2060", "\\ufeff", "\\u00ad")
_ZWNJ, _ZWJ = "\\u200c", "\\u200d"
_BANGLA_VALID_ZWJ_RE = re.compile("\\u09b0\\u200d\\u09cd\\u09af")
_BANGLA_PLACEHOLDER = "\\ue000"
HOMOGLYPH_MAP = {
    "\\u0430": "a", "\\u0435": "e", "\\u0454": "e", "\\u0456": "i", "\\u0457": "i",
    "\\u043e": "o", "\\u0440": "p", "\\u0441": "c", "\\u0443": "y", "\\u0445": "x",
    "\\u043a": "k", "\\u0432": "b", "\\u043d": "h", "\\u0442": "t", "\\u043c": "m",
    "\\u0410": "A", "\\u0412": "B", "\\u0415": "E", "\\u0406": "I", "\\u041e": "O",
    "\\u0420": "P", "\\u0421": "C", "\\u0422": "T", "\\u0425": "X",
}
_HOMOGLYPH_TRANS = str.maketrans(HOMOGLYPH_MAP)
_STRETCH_RE = re.compile(r"([A-Za-z])\\1{2,}")
_ALPHA_DIGIT_TOKEN_RE = re.compile(r"\\b(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{2,}\\b")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z]{2,})([A-Z][0-9A-Za-z]{1,})")
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
_COMMON_LEET_WORDS = {"pin", "otp", "nid", "cvv", "bkash", "nagad", "nearest", "outlet", "offer", "bonus", "prize", "verify", "account"}
_URL_RE = re.compile(
    r"(?:https?|hxxps?|h77ps?|h77p5|ftp)://[^\\s<>\\\"']+|www(?:\\[\\.\\]|\\[\\]|\\.)[^\\s<>\\\"']+"
    r"|\\b[a-z0-9][a-z0-9\\-]{1,40}(?:\\[\\.\\]|\\[\\]|\\.)(?:com|c0m|top|t0p|xyz|site|s1te|click|tk|vip|org|0rg|net|bd|info|me|ly|cc|club|buzz|icu)(?:(?:\\[\\.\\]|\\[\\]|\\.)[a-z0-9]{2,6})?(?:/[^\\s<>\\\"']*)?",
    re.I,
)
_URL_LEET_PROTO_RE = re.compile(r"^(?:h77ps?|h77p5)://", re.I)
_SUSP_TLD_RE = re.compile(r"(?:\\[\\.\\]|\\[\\]|\\.)(?:top|t0p|xyz|site|s1te|click|tk|vip|club|buzz|icu)(?:\\b|/)", re.I)
_OFF_BD_RE = re.compile(r"(?:\\[\\.\\]|\\[\\]|\\.)(?:gov|org|0rg|edu|com|c0m|ac|mil)(?:\\[\\.\\]|\\[\\]|\\.)bd\\b", re.I)
_CHAT_INV_RE = re.compile(r"(?:t(?:\\[\\.\\]|\\[\\]|\\.)me/|wa(?:\\[\\.\\]|\\[\\]|\\.)me/|telegram)", re.I)
_APK_RE = re.compile(r"\\.apk\\b", re.I)
_USSD_RE = re.compile(r"\\*\\d{2,4}(?:\\*\\d+)*#")
_MASKED_PHONE_RE = re.compile(r"(?:\\+?880[-\\s]?)?\\b0\\d{0,3}[Xx\\*]{4,}\\d{0,4}\\b|\\b01[3-9]\\d{8}\\b|\\b09\\d{3}-?[Xx\\*]{4,}\\b")
_TURN_SPLIT_RE = re.compile(r"\\s*\\|\\|\\|\\s*")
_META_QUOTE_FRAME_RE = re.compile(r"(?:someone\\s+(?:from|messaged|sent|called)|eta\\s+scam|it'?s\\s+a?\\s*scam|this\\s+is\\s+(?:a\\s+)?scam|phishing\\s+(?:text|sms|link)|block\\s+kor|keu\\s+pin\\s+chaile\\s+dib[ei]\\s+na)", re.I)
_CRED_NOUN_RE = re.compile(r"(?:\\b(?:pin|otp|cvv|nid|password|card\\s*number|expiry)\\b|পিন|ওটিপি|এনআইডি)", re.I)
_CRED_VERB_RE = re.compile(r"(?:\\b(?:share|send|enter|reply|give|submit|bolen|din|den|dao|pathan)\\b|শেয়ার\\s+করুন|দিন|পাঠান)", re.I)
_PAYMENT_ASK_RE = re.compile(r"(?:\\b(?:pay|deposit|transfer|send\\s+money|processing\\s+fee|registration\\s+fee|customs|storage\\s+fee|delivery\\s+(?:fee|charge)|ferot\\s+din)\\b|পরিশোধ|ফি\\s+দিন|চার্জ|জমা\\s+দিন|ফেরত\\s+দিন)", re.I)

def preprocess_model_input(text: str) -> str:
    raw = "" if text is None else str(text)
    zwnj_c = raw.count(_ZWNJ)
    zwsp_c = sum(raw.count(c) for c in _ZWSP_CHARS)
    norm = _BANGLA_VALID_ZWJ_RE.sub(_BANGLA_PLACEHOLDER, raw)
    for c in _ZWSP_CHARS:
        norm = norm.replace(c, "")
    norm = norm.replace(_ZWNJ, "").replace(_ZWJ, "").replace(_BANGLA_PLACEHOLDER, "\\u09b0\\u200d\\u09cd\\u09af")
    norm = unicodedata.normalize("NFC", norm)
    homo_c = sum(1 for c in norm if c in HOMOGLYPH_MAP)
    if homo_c:
        norm = norm.translate(_HOMOGLYPH_TRANS)
    urls = _URL_RE.findall(norm)
    url_ph, protected = {}, norm
    leet_c = 0
    for idx, u in enumerate(urls):
        nu = u.replace("[]", "[.]")
        if _URL_LEET_PROTO_RE.match(nu):
            nu = _URL_LEET_PROTO_RE.sub("hxxps://", nu)
            leet_c += 1
        k = f"__URLTOKEN{idx}__"
        url_ph[k] = nu
        protected = protected.replace(u, k, 1)
    phones = _MASKED_PHONE_RE.findall(protected)
    ph_ph = {}
    for idx, ph in enumerate(phones):
        k = f"__PHONETOKEN{idx}__"
        ph_ph[k] = ph
        protected = protected.replace(ph, k, 1)
    toks = []
    for tok in protected.split():
        if "__URLTOKEN" in tok or "__PHONETOKEN" in tok or tok == "|||":
            toks.append(tok); continue
        m_c = _CAMEL_BOUNDARY_RE.match(tok)
        if m_c:
            cand = _STRETCH_RE.sub(r"\\1", m_c.group(2).lower().translate(_LEET_MAP))
            if cand in _COMMON_LEET_WORDS:
                tok = f"{m_c.group(1)} {cand}"; leet_c += 1; toks.append(tok); continue
        if _ALPHA_DIGIT_TOKEN_RE.match(tok):
            cand = _STRETCH_RE.sub(r"\\1", tok.lower().translate(_LEET_MAP))
            if cand in _COMMON_LEET_WORDS:
                tok = cand; leet_c += 1
        elif _STRETCH_RE.search(tok):
            tok = _STRETCH_RE.sub(r"\\1", tok); leet_c += 1
        toks.append(tok)
    clean = " ".join(toks)
    for k, u in url_ph.items(): clean = clean.replace(k, u)
    for k, ph in ph_ph.items(): clean = clean.replace(k, ph)
    clean = re.sub(r"\\s+", " ", clean).strip()
    turns = [t.strip() for t in _TURN_SPLIT_RE.split(clean) if t.strip()] or [clean]
    url_tag = "apk" if _APK_RE.search(clean) else ("chat" if _CHAT_INV_RE.search(clean) else ("susp_tld" if any(_SUSP_TLD_RE.search(u) for u in urls) else ("bd_official" if any(_OFF_BD_RE.search(u) for u in urls) else ("other" if urls else "none"))))
    obf = ",".join([k for k, v in (("zw", zwnj_c + zwsp_c), ("homo", homo_c), ("leet", leet_c)) if v > 0]) or "none"
    has_pay = int(bool(_PAYMENT_ASK_RE.search(clean)))
    has_cred = int(bool(_CRED_NOUN_RE.search(clean) and _CRED_VERB_RE.search(clean)))
    has_meta = int(bool(_META_QUOTE_FRAME_RE.search(clean)))
    return f"[TURNS:{len(turns)} | URL:{url_tag} | PHONE:{int(bool(phones))} | USSD:{int(bool(_USSD_RE.search(clean)))} | PAY:{has_pay} | CRED:{has_cred} | META:{has_meta} | OBF:{obf}] " + " <TURN> ".join(turns)

def techniques_to_multihot(series):
    arr = np.zeros((len(series), NUM_TECHNIQUES), dtype=np.float32)
    c2i = {c: i for i, c in enumerate(TECHNIQUE_CODES)}
    for i, val in enumerate(series):
        if not val or str(val).strip() == "NONE":
            continue
        for tok in str(val).split("|"):
            tok = tok.strip()
            if tok in c2i:
                arr[i, c2i[tok]] = 1.0
    return arr

def _compute_last_turn_mask(texts, input_ids, attention_mask, offset_mapping):
    if offset_mapping is None:
        return attention_mask.clone()
    last_mask = torch.zeros_like(attention_mask)
    for i, txt in enumerate(texts):
        idx = txt.rfind("<TURN>")
        if idx == -1:
            last_mask[i] = attention_mask[i]
            continue
        start_c = idx + len("<TURN>")
        offs = offset_mapping[i]
        m = (offs[:, 1] >= start_c) & (offs[:, 1] > offs[:, 0]) & (attention_mask[i] == 1)
        last_mask[i] = m.to(attention_mask.dtype) if m.any() else attention_mask[i]
    return last_mask

class MultiTaskScamClassifier(nn.Module):
    def __init__(self, backbone, hidden_size, dropout=0.15):
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Sequential(nn.LayerNorm(hidden_size * 3), nn.Dropout(dropout), nn.Linear(hidden_size * 3, hidden_size), nn.GELU(), nn.Dropout(dropout))
        self.head_b = nn.Linear(hidden_size, NUM_TECHNIQUES)
        self.head_a = nn.Linear(hidden_size + NUM_TECHNIQUES, NUM_CLASSES)
        self.head_c = nn.Linear(hidden_size + NUM_TECHNIQUES + NUM_CLASSES, NUM_ACTIONS)

    def forward(self, input_ids, attention_mask, last_turn_mask=None):
        seq = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        with torch.amp.autocast("cuda", enabled=False):
            seq = seq.float()
            mf = attention_mask.unsqueeze(-1).float()
            mean_p = (seq * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)
            max_p = seq.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4).max(dim=1).values
            lt = attention_mask if last_turn_mask is None else last_turn_mask
            lf = lt.unsqueeze(-1).float()
            last_p = (seq * lf).sum(dim=1) / lf.sum(dim=1).clamp(min=1.0)
            feat = self.proj(torch.cat([mean_p, max_p, last_p], dim=-1))
            lb = self.head_b(feat)
            pb = torch.sigmoid(lb)
            la = self.head_a(torch.cat([feat, pb], dim=-1))
            pa = F.softmax(la, dim=-1)
            lc = self.head_c(torch.cat([feat, pb, pa], dim=-1))
        return la, lb, lc

def build_backbone_and_tokenizer(model_name, use_lora=False, for_train=True):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(model_name)
    if use_lora:
        backbone = AutoModel.from_pretrained(model_name, config=cfg, torch_dtype=torch.float16 if not for_train else torch.float32)
        if for_train:
            backbone = backbone.float()
            backbone.config.use_cache = False
            backbone.gradient_checkpointing_enable()
            if hasattr(backbone, "enable_input_require_grads"):
                backbone.enable_input_require_grads()
        from peft import LoraConfig, TaskType, get_peft_model
        backbone = get_peft_model(backbone, LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], bias="none"
        ))
    else:
        backbone = AutoModel.from_pretrained(model_name, config=cfg)
        backbone = backbone.float() if for_train else backbone.half()
    return backbone, int(getattr(cfg, "hidden_size", 768)), tok

class ScamDS(Dataset):
    def __init__(self, texts, y_a=None, y_b=None, y_c=None):
        self.texts, self.y_a, self.y_b, self.y_c = texts, y_a, y_b, y_c
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        d = {"text": self.texts[idx], "idx": idx}
        if self.y_a is not None:
            d["y_a"], d["y_b"], d["y_c"] = int(self.y_a[idx]), self.y_b[idx], int(self.y_c[idx])
        return d

def make_collate(tok, max_len, is_train=True):
    fast = bool(getattr(tok, "is_fast", False))
    def collate(batch):
        texts = [b["text"] for b in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt", return_offsets_mapping=fast)
        offs = enc.pop("offset_mapping", None)
        lt = _compute_last_turn_mask(texts, enc["input_ids"], enc["attention_mask"], offs)
        if is_train:
            return {
                "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "last_turn_mask": lt,
                "y_a": torch.tensor([b["y_a"] for b in batch], dtype=torch.long),
                "y_b": torch.tensor(np.stack([b["y_b"] for b in batch]), dtype=torch.float32),
                "y_c": torch.tensor([b["y_c"] for b in batch], dtype=torch.long),
            }
        # Compact int32 / uint8 on CPU to stay well under Kaggle 30GB RAM limit during pre-tokenization
        return {
            "input_ids": enc["input_ids"].to(torch.int32),
            "attention_mask": enc["attention_mask"].to(torch.uint8),
            "last_turn_mask": lt.to(torch.uint8),
        }
    return collate

def train_folds_worker(rank, assigned_folds, model_name, alias, use_lora, max_len, epochs, batch_size, grad_accum, lr, model_inputs, folds, y_a, y_b, y_c, ckpt_dir, out_npz):
    torch.manual_seed(SEED + rank)
    np.random.seed(SEED + rank)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    res_indices, res_pa, res_pb, res_pc, res_folds, res_scores, res_ckpts = [], [], [], [], [], [], []

    for f in assigned_folds:
        ft0 = time.perf_counter()
        tr_idx, va_idx = np.where(folds != f)[0], np.where(folds == f)[0]
        backbone, h_size, tok = build_backbone_and_tokenizer(model_name, use_lora=use_lora, for_train=True)
        model = MultiTaskScamClassifier(backbone, h_size).to(device)
        dl_tr = DataLoader(ScamDS([model_inputs[i] for i in tr_idx], y_a[tr_idx], y_b[tr_idx], y_c[tr_idx]), batch_size=batch_size, shuffle=True, collate_fn=make_collate(tok, max_len, True), num_workers=0, pin_memory=True)
        dl_va = DataLoader(ScamDS([model_inputs[i] for i in va_idx], y_a[va_idx], y_b[va_idx], y_c[va_idx]), batch_size=batch_size * 2, shuffle=False, collate_fn=make_collate(tok, max_len, True), num_workers=0, pin_memory=True)

        counts = np.bincount(y_a[tr_idx], minlength=NUM_CLASSES).astype(np.float32)
        cls_w = torch.tensor(np.power(counts.max() / np.maximum(counts, 1.0), 0.35), dtype=torch.float32, device=device)
        cls_w = cls_w / cls_w.mean()
        ce_a, bce_b, ce_c = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.03), nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss(label_smoothing=0.02)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01, foreach=False)
        tot_steps = max(1, (len(dl_tr) // grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, int(0.1 * tot_steps), tot_steps)
        scaler = torch.amp.GradScaler("cuda")

        best_f1, best_va = -1.0, None
        cp = str(Path(ckpt_dir) / f"{alias}_fold{f}.pt")
        trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}

        for ep in range(epochs):
            model.train(); opt.zero_grad(set_to_none=True)
            for step, b in enumerate(dl_tr):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    la, lb, lc = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["last_turn_mask"].to(device))
                loss = (ce_a(la.float(), b["y_a"].to(device)) + 0.6 * bce_b(lb.float(), b["y_b"].to(device)) + 0.5 * ce_c(lc.float(), b["y_c"].to(device))) / grad_accum
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True); continue
                scaler.scale(loss).backward()
                if (step + 1) % grad_accum == 0 or (step + 1) == len(dl_tr):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    prev_scale = scaler.get_scale()
                    scaler.step(opt); scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        sched.step()
                    opt.zero_grad(set_to_none=True)

            model.eval(); vp_a, vp_b, vp_c = [], [], []
            with torch.inference_mode():
                for b in dl_va:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        la, lb, lc = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["last_turn_mask"].to(device))
                    vp_a.append(F.softmax(la.float(), dim=-1).cpu().numpy())
                    vp_b.append(torch.sigmoid(lb.float()).cpu().numpy())
                    vp_c.append(F.softmax(lc.float(), dim=-1).cpu().numpy())
            pa, pb, pc = np.concatenate(vp_a), np.concatenate(vp_b), np.concatenate(vp_c)
            fa = float(f1_score(y_a[va_idx], np.argmax(pa, axis=1), average="macro", zero_division=0.0))
            print(f"[{alias}][GPU {rank}] Fold {f} Ep {ep+1}/{epochs} | F_A={fa:.4f} ({time.perf_counter()-ft0:.0f}s)", flush=True)
            if fa > best_f1:
                best_f1 = fa; best_va = (pa, pb, pc)
                if use_lora:
                    state = {k: v.half().cpu() for k, v in model.state_dict().items() if k in trainable_keys}
                else:
                    state = {k: v.half().cpu() for k, v in model.state_dict().items()}
                torch.save(state, cp)

        res_indices.append(va_idx); res_pa.append(best_va[0]); res_pb.append(best_va[1]); res_pc.append(best_va[2])
        res_folds.append(f); res_scores.append(best_f1); res_ckpts.append(cp)
        del model, backbone, opt, dl_tr, dl_va; gc.collect(); torch.cuda.empty_cache()

    np.savez_compressed(
        out_npz,
        va_idx=np.concatenate(res_indices),
        prob_a=np.concatenate(res_pa).astype(np.float16),
        prob_b=np.concatenate(res_pb).astype(np.float16),
        prob_c=np.concatenate(res_pc).astype(np.float16),
        folds=np.array(res_folds, dtype=np.int32),
        scores=np.array(res_scores, dtype=np.float32),
        ckpts=np.array(res_ckpts, dtype=object),
    )

def shard_infer_worker(rank, ckpt_paths, model_name, use_lora, max_len, max_tokens_infer, texts_shard, out_path):
    device = torch.device(f"cuda:{rank}")
    backbone, h_size, tok = build_backbone_and_tokenizer(model_name, use_lora=use_lora, for_train=False)
    model = MultiTaskScamClassifier(backbone, h_size)
    model.backbone = model.backbone.half().to(device)
    model.proj = model.proj.float().to(device)
    model.head_a = model.head_a.float().to(device)
    model.head_b = model.head_b.float().to(device)
    model.head_c = model.head_c.float().to(device)
    model.eval()

    order = np.argsort([len(t) for t in texts_shard])
    stexts = [texts_shard[i] for i in order]
    batches, cur, cur_max = [], [], 0
    for i, t in enumerate(stexts):
        est = min(max_len, max(16, len(t) // 3 + 12))
        nm = max(cur_max, est)
        if cur and (len(cur) + 1) * nm > max_tokens_infer:
            batches.append(cur); cur = [i]; cur_max = est
        else:
            cur.append(i); cur_max = nm
    if cur: batches.append(cur)

    pa_s = np.zeros((len(texts_shard), NUM_CLASSES), dtype=np.float32)
    pb_s = np.zeros((len(texts_shard), NUM_TECHNIQUES), dtype=np.float32)
    pc_s = np.zeros((len(texts_shard), NUM_ACTIONS), dtype=np.float32)
    collate_fn = make_collate(tok, max_len, is_train=False)
    t_tok0 = time.perf_counter()
    pre_batches = [(bi, collate_fn([{"text": stexts[j], "idx": j} for j in bi])) for bi in batches]
    print(f"[Infer][GPU {rank}] Pre-tokenized {len(texts_shard)} texts into {len(pre_batches)} batches in {time.perf_counter() - t_tok0:.1f}s", flush=True)

    lats = []
    for fi, cp in enumerate(ckpt_paths):
        ft0 = time.perf_counter()
        sd = torch.load(cp, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=not use_lora)
        with torch.inference_mode():
            for bi, b in pre_batches:
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    la, lb, lc = model(
                        b["input_ids"].to(device, dtype=torch.long),
                        b["attention_mask"].to(device, dtype=torch.long),
                        b["last_turn_mask"].to(device, dtype=torch.long),
                    )
                oi = order[bi]
                pa_s[oi] += F.softmax(la.float(), dim=-1).cpu().numpy()
                pb_s[oi] += torch.sigmoid(lb.float()).cpu().numpy()
                pc_s[oi] += F.softmax(lc.float(), dim=-1).cpu().numpy()
                lats.append((time.perf_counter() - t0) * 1000.0 / max(1, len(bi)))
        print(f"[Infer][GPU {rank}] Fold {fi+1}/{len(ckpt_paths)} done in {time.perf_counter() - ft0:.1f}s", flush=True)

    k = float(len(ckpt_paths))
    np.savez_compressed(out_path, prob_a=(pa_s/k).astype(np.float16), prob_b=(pb_s/k).astype(np.float16), prob_c=(pc_s/k).astype(np.float16), lats=np.array(lats, dtype=np.float32))
'''


def build_notebook(cfg: dict) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            f"# {cfg['title']}\n\n"
            f"Fast 2× T4 parallel 5-fold OOF training (`EPOCHS={cfg['epochs']}`, `MAX_LEN={cfg['max_len']}`) "
            f"+ Top-{cfg['infer_top_k']} fold sharded 500k inference with compact checkpoints."
        ),
        nbf.v4.new_code_cell(
            f'''# Configuration & Auto-Locate Datasets
MODEL_NAME = "{cfg['model_name']}"
ALIAS = "{cfg['alias']}"
MAX_LEN = {cfg['max_len']}
EPOCHS = {cfg['epochs']}
BATCH_SIZE = {cfg['batch_size']}
GRAD_ACCUM = {cfg['grad_accum']}
LR = {cfg['lr']}
USE_LORA = {cfg['use_lora']}
MAX_TOKENS_INFER = {cfg['max_tokens_infer']}
INFER_TOP_K = {cfg['infer_top_k']}

from pathlib import Path
candidates_train = list(Path("/kaggle/input").rglob("train_folds.parquet"))
candidates_test = list(Path("/kaggle/input").rglob("test.csv"))
assert candidates_train, "Upload train_folds.parquet as a Kaggle Dataset and attach it!"
assert candidates_test, "Attach an inference dataset containing test.csv (columns: id, text)!"
TRAIN_PATH = candidates_train[0]
TEST_PATH = candidates_test[0]
print("Train:", TRAIN_PATH, "Test:", TEST_PATH)
'''
        ),
        nbf.v4.new_code_cell(
            f'''# Write importable worker module so spawn multiprocessing works reliably in Kaggle Jupyter
from pathlib import Path
Path("/kaggle/working/scam_worker.py").write_text({WORKER_MODULE_CODE!r}, encoding="utf-8")
import scam_worker
print("Loaded scam_worker cleanly.")
'''
        ),
        nbf.v4.new_code_cell(
            '''# Parallel 2x T4 5-Fold Training & OOF Assembly
import gc, time
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from sklearn.metrics import f1_score
from transformers import AutoConfig, AutoModel, AutoTokenizer

t_tr0 = time.perf_counter()
train_df = pd.read_parquet(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
model_inputs = [scam_worker.preprocess_model_input(t) for t in train_df["text"].astype(str)]
folds = train_df["fold"].to_numpy(dtype=np.int32)
y_a = train_df["label"].to_numpy(dtype=np.int64)
y_b = scam_worker.techniques_to_multihot(train_df["techniques"])
y_c = train_df["action"].to_numpy(dtype=np.int64)

# Pre-download weights & tokenizer ONCE before spawning workers
_tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
_cfg = AutoConfig.from_pretrained(MODEL_NAME)
_m = AutoModel.from_pretrained(MODEL_NAME, config=_cfg)
del _m, _tok, _cfg; gc.collect()

ckpt_dir = Path("/kaggle/working/ckpts")
ckpt_dir.mkdir(parents=True, exist_ok=True)
unique_folds = sorted(np.unique(folds).tolist())
n_gpus = max(1, torch.cuda.device_count())
fold_splits = [unique_folds[r::n_gpus] for r in range(n_gpus)]
print(f"Launching parallel fold training across {n_gpus} GPU(s): {fold_splits}", flush=True)

ctx = mp.get_context("spawn")
procs, worker_files = [], []
for r in range(n_gpus):
    if not fold_splits[r]:
        continue
    wf = f"/kaggle/working/ckpts/worker_{r}_oof.npz"
    worker_files.append(wf)
    p = ctx.Process(
        target=scam_worker.train_folds_worker,
        args=(r, fold_splits[r], MODEL_NAME, ALIAS, USE_LORA, MAX_LEN, EPOCHS, BATCH_SIZE, GRAD_ACCUM, LR, model_inputs, folds, y_a, y_b, y_c, str(ckpt_dir), wf),
    )
    p.start(); procs.append(p)
for p in procs:
    p.join()
    assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"

n = len(train_df)
oof_a = np.zeros((n, scam_worker.NUM_CLASSES), dtype=np.float16)
oof_b = np.zeros((n, scam_worker.NUM_TECHNIQUES), dtype=np.float16)
oof_c = np.zeros((n, scam_worker.NUM_ACTIONS), dtype=np.float16)
fold_score_ckpts = []
for wf in worker_files:
    d = np.load(wf, allow_pickle=True)
    idx = d["va_idx"]
    oof_a[idx], oof_b[idx], oof_c[idx] = d["prob_a"], d["prob_b"], d["prob_c"]
    for sc, cp in zip(d["scores"].tolist(), d["ckpts"].tolist()):
        fold_score_ckpts.append((float(sc), str(cp)))
    Path(wf).unlink(missing_ok=True)

np.savez_compressed(f"/kaggle/working/{ALIAS}_oof.npz", ids=train_df["id"].to_numpy(), prob_a=oof_a, prob_b=oof_b, prob_c=oof_c)
oof_fa = f1_score(y_a, np.argmax(oof_a.astype(np.float32), axis=1), average="macro")
print(f"Training done in {(time.perf_counter()-t_tr0)/60:.1f} min | Overall OOF F_A={oof_fa:.4f} | Saved /kaggle/working/{ALIAS}_oof.npz")

# Keep ONLY Top-K checkpoints by F_A for fast 500k inference & disk safety
fold_score_ckpts.sort(key=lambda x: x[0], reverse=True)
ckpt_paths = [cp for _, cp in fold_score_ckpts[:INFER_TOP_K]]
for _, cp in fold_score_ckpts[INFER_TOP_K:]:
    Path(cp).unlink(missing_ok=True)
print(f"Selected Top-{len(ckpt_paths)} checkpoints for 500k inference: {ckpt_paths}")
'''
        ),
        nbf.v4.new_code_cell(
            '''# Deduplicated 2x T4 Sharded 500,000-Row Inference (Top-K Checkpoints)
t0 = time.perf_counter()
unique_raw, inv_idx = np.unique(test_df["text"].astype(str).to_numpy(dtype=object), return_inverse=True)
unique_inputs = [scam_worker.preprocess_model_input(t) for t in unique_raw]
n_gpus = max(1, torch.cuda.device_count())
print(f"Running sharded inference on {len(unique_inputs)} unique texts across {n_gpus} GPU(s)...", flush=True)

shards = np.array_split(np.arange(len(unique_inputs)), n_gpus)
ctx = mp.get_context("spawn")
procs, sfiles = [], []
for r in range(n_gpus):
    sf = f"/kaggle/working/{ALIAS}_shard{r}.npz"
    sfiles.append(sf)
    p = ctx.Process(
        target=scam_worker.shard_infer_worker,
        args=(r, ckpt_paths, MODEL_NAME, USE_LORA, MAX_LEN, MAX_TOKENS_INFER, [unique_inputs[i] for i in shards[r]], sf),
    )
    p.start(); procs.append(p)
for p in procs:
    p.join()
    assert p.exitcode == 0, f"Infer shard {p.pid} failed with {p.exitcode}"

pa_parts, pb_parts, pc_parts, lats = [], [], [], []
for sf in sfiles:
    d = np.load(sf)
    pa_parts.append(d["prob_a"].astype(np.float32))
    pb_parts.append(d["prob_b"].astype(np.float32))
    pc_parts.append(d["prob_c"].astype(np.float32))
    lats.extend(d["lats"].tolist())
    Path(sf).unlink(missing_ok=True)

# Clean up checkpoints so /kaggle/working/ stays tidy
for cp in ckpt_paths:
    Path(cp).unlink(missing_ok=True)

ua, ub, uc = np.concatenate(pa_parts), np.concatenate(pb_parts), np.concatenate(pc_parts)
np.savez_compressed(
    f"/kaggle/working/{ALIAS}_test.npz",
    ids=test_df["id"].to_numpy(),
    prob_a=ua[inv_idx].astype(np.float16),
    prob_b=ub[inv_idx].astype(np.float16),
    prob_c=uc[inv_idx].astype(np.float16),
)
dt = time.perf_counter() - t0
print(f"Done in {dt/60:.1f} min ({dt:.1f}s) | avg={dt*1000/len(test_df):.3f}ms/rec | P95={np.percentile(lats, 95):.3f}ms/rec")
print(f"Download /kaggle/working/{ALIAS}_oof.npz and /kaggle/working/{ALIAS}_test.npz into artifacts/oof/ and artifacts/test/!")
'''
        ),
    ]
    nb["cells"] = cells
    return nb


def main() -> None:
    for cfg in NOTEBOOK_CONFIGS:
        nb = build_notebook(cfg)
        nbf.validate(nb)
        out_path = OUT_DIR / cfg["filename"]
        nbf.write(nb, out_path)
        print(f"Generated & validated {out_path}")


if __name__ == "__main__":
    main()
