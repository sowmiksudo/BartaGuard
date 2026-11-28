"""Multi-Task Causal-Coupled Neural Architecture & Fast 500k Sharded Inference.

Supports:
- Multilingual Encoders: microsoft/mdeberta-v3-base, BAAI/bge-m3, FacebookAI/xlm-roberta-large
- Causal Decoders with PEFT LoRA: Qwen/Qwen2.5-1.5B (single forward pass, no generation)
- Pooling: Concatenation of [MeanPool, MaxPool, LastTurnMeanPool]
- Heads: B (techniques) -> A (label | B) -> C (action | B, A)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from scamshield.config import NUM_ACTIONS, NUM_CLASSES, NUM_TECHNIQUES, SEED
from scamshield.metrics import compute_competition_metrics, techniques_to_multihot
from scamshield.postprocess import PostProcessor
from scamshield.preprocess import preprocess_texts


def _compute_last_turn_mask(
    texts: list[str],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    offset_mapping: torch.Tensor | None,
) -> torch.Tensor:
    """Build binary mask selecting tokens belonging to the final turn in a conversation."""
    bsz, seq_len = input_ids.shape
    if offset_mapping is None:
        return attention_mask.clone()

    last_mask = torch.zeros_like(attention_mask)
    for i, txt in enumerate(texts):
        marker_idx = txt.rfind("<TURN>")
        if marker_idx == -1:
            last_mask[i] = attention_mask[i]
            continue
        turn_start_char = marker_idx + len("<TURN>")
        offs = offset_mapping[i]
        # Token belongs to final turn if its end offset >= turn_start_char and attention_mask == 1
        in_last = (offs[:, 1] >= turn_start_char) & (offs[:, 1] > offs[:, 0]) & (attention_mask[i] == 1)
        if in_last.any():
            last_mask[i] = in_last.to(attention_mask.dtype)
        else:
            last_mask[i] = attention_mask[i]
    return last_mask


class MultiTaskScamClassifier(nn.Module):
    """Multi-task neural classifier with [Mean, Max, LastTurnMean] pooling & causal heads."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        pooled_dim = hidden_size * 3

        self.proj = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_b = nn.Linear(hidden_size, NUM_TECHNIQUES)
        self.head_a = nn.Linear(hidden_size + NUM_TECHNIQUES, NUM_CLASSES)
        self.head_c = nn.Linear(hidden_size + NUM_TECHNIQUES + NUM_CLASSES, NUM_ACTIONS)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_turn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        with torch.amp.autocast("cuda", enabled=False):
            seq = outputs.last_hidden_state.float()  # (B, L, H)

            mask_f = attention_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            mean_pool = (seq * mask_f).sum(dim=1) / denom

            seq_masked = seq.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)
            max_pool = seq_masked.max(dim=1).values

            lt_mask = attention_mask if last_turn_mask is None else last_turn_mask
            lt_f = lt_mask.unsqueeze(-1).float()
            lt_denom = lt_f.sum(dim=1).clamp(min=1.0)
            last_turn_pool = (seq * lt_f).sum(dim=1) / lt_denom

            pooled = torch.cat([mean_pool, max_pool, last_turn_pool], dim=-1)
            feat = self.proj(pooled)

            logits_b = self.head_b(feat)
            prob_b = torch.sigmoid(logits_b)

            logits_a = self.head_a(torch.cat([feat, prob_b], dim=-1))
            prob_a = F.softmax(logits_a, dim=-1)

            logits_c = self.head_c(torch.cat([feat, prob_b, prob_a], dim=-1))
        return logits_a, logits_b, logits_c


def build_backbone_and_tokenizer(
    model_name: str,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> tuple[nn.Module, int, Any]:
    """Load HF encoder or PEFT LoRA causal decoder backbone and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(model_name)
    is_decoder = bool(getattr(cfg, "model_type", "").lower() in {"qwen2", "qwen3", "llama", "mistral", "gemma", "gemma2"})

    backbone = AutoModel.from_pretrained(model_name, config=cfg).float()
    if is_decoder or use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        target_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=target_mods,
            bias="none",
        )
        backbone = get_peft_model(backbone, lora_cfg)

    hidden_size = int(getattr(cfg, "hidden_size", getattr(cfg, "d_model", 768)))
    return backbone, hidden_size, tokenizer


class _ScamDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        y_a: np.ndarray | None = None,
        y_b: np.ndarray | None = None,
        y_c: np.ndarray | None = None,
    ) -> None:
        self.texts = texts
        self.y_a = y_a
        self.y_b = y_b
        self.y_c = y_c

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"text": self.texts[idx], "idx": idx}
        if self.y_a is not None:
            item["y_a"] = int(self.y_a[idx])
            item["y_b"] = self.y_b[idx]
            item["y_c"] = int(self.y_c[idx])
        return item


def _make_collate_fn(tokenizer: Any, max_len: int, is_train: bool = True):
    supports_offsets = bool(getattr(tokenizer, "is_fast", False))

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [b["text"] for b in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
            return_offsets_mapping=supports_offsets,
        )
        offs = enc.pop("offset_mapping", None)
        lt_mask = _compute_last_turn_mask(texts, enc["input_ids"], enc["attention_mask"], offs)
        out: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "last_turn_mask": lt_mask,
            "idx": torch.tensor([b["idx"] for b in batch], dtype=torch.long),
        }
        if is_train and "y_a" in batch[0]:
            out["y_a"] = torch.tensor([b["y_a"] for b in batch], dtype=torch.long)
            out["y_b"] = torch.tensor(np.stack([b["y_b"] for b in batch]), dtype=torch.float32)
            out["y_c"] = torch.tensor([b["y_c"] for b in batch], dtype=torch.long)
        return out

    return collate


@dataclass
class NeuralTrainConfig:
    model_name: str = "microsoft/mdeberta-v3-base"
    alias: str = "mdeberta"
    max_len: int = 320
    epochs: int = 3
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 2.5e-5
    weight_decay: float = 0.01
    use_lora: bool = False
    max_tokens_infer: int = 24576
    n_workers_preproc: int = 4
    seed: int = SEED


def _amp_dtype_and_scaler(device: torch.device):
    if device.type != "cuda":
        return torch.float32, None, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, None, True
    return torch.float16, torch.amp.GradScaler("cuda"), True


def _predict_shard_worker(
    rank: int,
    world_size: int,
    ckpt_paths: list[str],
    model_name: str,
    use_lora: bool,
    max_len: int,
    max_tokens_infer: int,
    texts_shard: list[str],
    out_path: str,
) -> None:
    """Worker process for 2-GPU sharded inference with length-sorted dynamic batching."""
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    backbone, hidden_size, tokenizer = build_backbone_and_tokenizer(model_name, use_lora=use_lora)
    model = MultiTaskScamClassifier(backbone, hidden_size=hidden_size).to(device)
    model.eval()
    amp_dtype, _, use_amp = _amp_dtype_and_scaler(device)

    n = len(texts_shard)
    # Sort by char length for minimal padding waste
    order = np.argsort([len(t) for t in texts_shard])
    sorted_texts = [texts_shard[i] for i in order]

    # Build token-budget batches
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max_tok = 0
    for i, txt in enumerate(sorted_texts):
        est_tok = min(max_len, max(16, len(txt) // 3 + 12))
        new_max = max(cur_max_tok, est_tok)
        if cur and (len(cur) + 1) * new_max > max_tokens_infer:
            batches.append(cur)
            cur = [i]
            cur_max_tok = est_tok
        else:
            cur.append(i)
            cur_max_tok = new_max
    if cur:
        batches.append(cur)

    prob_a_sum = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    prob_b_sum = np.zeros((n, NUM_TECHNIQUES), dtype=np.float32)
    prob_c_sum = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
    collate_fn = _make_collate_fn(tokenizer, max_len=max_len, is_train=False)

    # Pre-tokenize sorted batches ONCE so 5-fold inference doesn't re-tokenize 5 times
    t_tok0 = time.perf_counter()
    pre_batches = [
        (b_indices, collate_fn([{"text": sorted_texts[j], "idx": j} for j in b_indices]))
        for b_indices in batches
    ]
    print(
        f"[Infer][GPU {rank}] Pre-tokenized {n} texts into {len(pre_batches)} batches in {time.perf_counter() - t_tok0:.1f}s",
        flush=True,
    )

    latencies_ms: list[float] = []
    for fold_i, ckpt in enumerate(ckpt_paths):
        f_t0 = time.perf_counter()
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        with torch.inference_mode():
            for b_indices, batch in pre_batches:
                t0 = time.perf_counter()
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attn = batch["attention_mask"].to(device, non_blocking=True)
                lt = batch["last_turn_mask"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    la, lb, lc = model(input_ids, attn, lt)
                    pa = F.softmax(la.float(), dim=-1).cpu().numpy()
                    pb = torch.sigmoid(lb.float()).cpu().numpy()
                    pc = F.softmax(lc.float(), dim=-1).cpu().numpy()
                orig_indices = order[b_indices]
                prob_a_sum[orig_indices] += pa
                prob_b_sum[orig_indices] += pb
                prob_c_sum[orig_indices] += pc
                latencies_ms.append((time.perf_counter() - t0) * 1000.0 / max(1, len(b_indices)))
        print(
            f"[Infer][GPU {rank}] Fold {fold_i + 1}/{len(ckpt_paths)} done in {time.perf_counter() - f_t0:.1f}s ({n} rows)",
            flush=True,
        )

    k = float(max(1, len(ckpt_paths)))
    np.savez_compressed(
        out_path,
        prob_a=(prob_a_sum / k).astype(np.float16),
        prob_b=(prob_b_sum / k).astype(np.float16),
        prob_c=(prob_c_sum / k).astype(np.float16),
        latencies_ms=np.array(latencies_ms, dtype=np.float32),
    )


def train_and_infer_neural(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: NeuralTrainConfig,
    oof_out_path: Path,
    test_out_path: Path,
    ckpt_dir: Path,
    delete_checkpoints_after_infer: bool = False,
) -> dict[str, Any]:
    """Train 5-fold multi-task neural backbone and run deduplicated sharded 500k inference."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, scaler, use_amp = _amp_dtype_and_scaler(device)

    _, model_inputs, is_pure_noise_tr, _ = preprocess_texts(
        train_df["text"].astype(str).tolist(), n_workers=cfg.n_workers_preproc
    )
    folds = train_df["fold"].to_numpy(dtype=np.int32)
    unique_folds = sorted(np.unique(folds).tolist())
    y_a = train_df["label"].to_numpy(dtype=np.int64)
    y_b = techniques_to_multihot(train_df["techniques"]).astype(np.float32)
    y_c = train_df["action"].to_numpy(dtype=np.int64)

    n = len(train_df)
    oof_a = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    oof_b = np.zeros((n, NUM_TECHNIQUES), dtype=np.float32)
    oof_c = np.zeros((n, NUM_ACTIONS), dtype=np.float32)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_paths: list[str] = []

    for f in unique_folds:
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]

        backbone, hidden_size, tokenizer = build_backbone_and_tokenizer(
            cfg.model_name, use_lora=cfg.use_lora
        )
        model = MultiTaskScamClassifier(backbone, hidden_size=hidden_size).to(device)
        collate_tr = _make_collate_fn(tokenizer, max_len=cfg.max_len, is_train=True)
        collate_va = _make_collate_fn(tokenizer, max_len=cfg.max_len, is_train=False)

        ds_tr = _ScamDataset(
            [model_inputs[i] for i in tr_idx], y_a[tr_idx], y_b[tr_idx], y_c[tr_idx]
        )
        ds_va = _ScamDataset([model_inputs[i] for i in va_idx])
        dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_tr, num_workers=2, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=cfg.batch_size * 2, shuffle=False, collate_fn=collate_va, num_workers=2, pin_memory=True)

        # Mild inverse-sqrt class weights to prevent minority class collapse
        counts = np.bincount(y_a[tr_idx], minlength=NUM_CLASSES).astype(np.float32)
        cls_w = np.power(counts.max() / np.maximum(counts, 1.0), 0.35)
        cls_w = torch.tensor(cls_w / cls_w.mean(), dtype=torch.float32, device=device)
        ce_a_fn = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=0.03)
        bce_b_fn = nn.BCEWithLogitsLoss()
        ce_c_fn = nn.CrossEntropyLoss(label_smoothing=0.02)

        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, foreach=False)
        total_steps = max(1, (len(dl_tr) // max(1, cfg.grad_accum)) * cfg.epochs)
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        best_score = -1.0
        best_va_probs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        ckpt_path = ckpt_dir / f"{cfg.alias}_fold{f}.pt"

        for epoch in range(cfg.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(dl_tr):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attn = batch["attention_mask"].to(device, non_blocking=True)
                lt = batch["last_turn_mask"].to(device, non_blocking=True)
                by_a = batch["y_a"].to(device, non_blocking=True)
                by_b = batch["y_b"].to(device, non_blocking=True)
                by_c = batch["y_c"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    la, lb, lc = model(input_ids, attn, lt)
                loss = (ce_a_fn(la.float(), by_a) + 0.6 * bce_b_fn(lb.float(), by_b) + 0.5 * ce_c_fn(lc.float(), by_c)) / cfg.grad_accum
                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (step + 1) % cfg.grad_accum == 0 or (step + 1) == len(dl_tr):
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        prev_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= prev_scale:
                            scheduler.step()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            # Validate fold
            model.eval()
            va_pa, va_pb, va_pc = [], [], []
            with torch.inference_mode():
                for batch in dl_va:
                    input_ids = batch["input_ids"].to(device, non_blocking=True)
                    attn = batch["attention_mask"].to(device, non_blocking=True)
                    lt = batch["last_turn_mask"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        la, lb, lc = model(input_ids, attn, lt)
                    va_pa.append(F.softmax(la.float(), dim=-1).cpu().numpy())
                    va_pb.append(torch.sigmoid(lb.float()).cpu().numpy())
                    va_pc.append(F.softmax(lc.float(), dim=-1).cpu().numpy())

            pa_arr = np.concatenate(va_pa, axis=0)
            pb_arr = np.concatenate(va_pb, axis=0)
            pc_arr = np.concatenate(va_pc, axis=0)
            pp = PostProcessor()
            va_pred = pp.predict(train_df.iloc[va_idx]["id"].to_numpy(), pa_arr, pb_arr, pc_arr, is_pure_noise_tr[va_idx])
            m = compute_competition_metrics(train_df.iloc[va_idx], va_pred)
            score = m["composite_score"]
            print(f"[{cfg.alias}] Fold {f} Epoch {epoch + 1}/{cfg.epochs} | S={score:.5f} F_A={m['F_A']:.4f} F_B={m['F_B']:.4f} F_C={m['F_C']:.4f}")

            if score > best_score:
                best_score = score
                best_va_probs = (pa_arr, pb_arr, pc_arr)
                torch.save(model.state_dict(), ckpt_path)

        assert best_va_probs is not None
        oof_a[va_idx], oof_b[va_idx], oof_c[va_idx] = best_va_probs
        ckpt_paths.append(str(ckpt_path))
        del model, backbone, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        oof_out_path,
        ids=train_df["id"].to_numpy(),
        prob_a=oof_a.astype(np.float16),
        prob_b=oof_b.astype(np.float16),
        prob_c=oof_c.astype(np.float16),
    )

    # Sharded + Deduplicated 500k Test Inference
    t_inf0 = time.perf_counter()
    raw_test = test_df["text"].astype(str).tolist()
    unique_raw, inv_idx = np.unique(np.asarray(raw_test, dtype=object), return_inverse=True)
    _, unique_model_inputs, _, _ = preprocess_texts(unique_raw.tolist(), n_workers=cfg.n_workers_preproc)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    n_uniq = len(unique_model_inputs)
    shard_files: list[Path] = []

    if n_gpus > 1 and n_uniq >= 1000:
        shards = np.array_split(np.arange(n_uniq), n_gpus)
        ctx = mp.get_context("spawn")
        procs = []
        for rank in range(n_gpus):
            sf = ckpt_dir / f"{cfg.alias}_shard{rank}.npz"
            shard_files.append(sf)
            shard_texts = [unique_model_inputs[i] for i in shards[rank]]
            p = ctx.Process(
                target=_predict_shard_worker,
                args=(rank, n_gpus, ckpt_paths, cfg.model_name, cfg.use_lora, cfg.max_len, cfg.max_tokens_infer, shard_texts, str(sf)),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
        parts_a, parts_b, parts_c, lats = [], [], [], []
        for sf in shard_files:
            d = np.load(sf)
            parts_a.append(d["prob_a"].astype(np.float32))
            parts_b.append(d["prob_b"].astype(np.float32))
            parts_c.append(d["prob_c"].astype(np.float32))
            lats.extend(d["latencies_ms"].tolist())
            sf.unlink(missing_ok=True)
        uniq_a = np.concatenate(parts_a, axis=0)
        uniq_b = np.concatenate(parts_b, axis=0)
        uniq_c = np.concatenate(parts_c, axis=0)
    else:
        sf = ckpt_dir / f"{cfg.alias}_shard0.npz"
        _predict_shard_worker(0, 1, ckpt_paths, cfg.model_name, cfg.use_lora, cfg.max_len, cfg.max_tokens_infer, unique_model_inputs, str(sf))
        d = np.load(sf)
        uniq_a = d["prob_a"].astype(np.float32)
        uniq_b = d["prob_b"].astype(np.float32)
        uniq_c = d["prob_c"].astype(np.float32)
        lats = d["latencies_ms"].tolist()
        sf.unlink(missing_ok=True)

    test_a = uniq_a[inv_idx].astype(np.float16)
    test_b = uniq_b[inv_idx].astype(np.float16)
    test_c = uniq_c[inv_idx].astype(np.float16)

    test_out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        test_out_path,
        ids=test_df["id"].to_numpy(),
        prob_a=test_a,
        prob_b=test_b,
        prob_c=test_c,
    )

    if delete_checkpoints_after_infer:
        for cp in ckpt_paths:
            Path(cp).unlink(missing_ok=True)

    inf_sec = time.perf_counter() - t_inf0
    avg_ms = inf_sec * 1000.0 / max(1, len(test_df))
    p95_ms = float(np.percentile(lats, 95)) if lats else avg_ms
    print(f"[{cfg.alias}] Inference done on {len(test_df)} rows ({n_uniq} unique) in {inf_sec:.1f}s | avg={avg_ms:.3f}ms/rec | P95={p95_ms:.3f}ms/rec")
    return {
        "alias": cfg.alias,
        "oof_path": str(oof_out_path),
        "test_path": str(test_out_path),
        "inference_seconds": inf_sec,
        "avg_ms_per_record": avg_ms,
        "p95_ms_per_record": p95_ms,
    }
