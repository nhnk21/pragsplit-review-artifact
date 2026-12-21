#!/usr/bin/env python3
"""Supervised Qwen2.5-7B-Instruct LoRA Multi-Task OOD Comparator.

Trains a pure-PyTorch LoRA (r=16, alpha=32 on q_proj/k_proj/v_proj/o_proj, zero extra
dependencies) + last-non-pad-token pooled 6-head pragmatic (ASL) + 3-class polarity (CE)
multi-task classifier on offline cached `Qwen/Qwen2.5-7B-Instruct` using the EXACT same
`v1/train` (n=8,412) and `v1/dev` (n=2,104) splits, `v1/dev` model selection, and frozen
`v1/dev` 2-parameter Platt + multiclass temperature calibration as `PragSplit` and `B2`.

Evaluates one-shot (ZERO held-out tuning) on:
- `v1/test` (n=2,106) and `v1/test_clean`
- `CP-Random` (n=600) and `CP-Challenge` (n=400)
- `ViISA` (n=302) and `UIT-VSFC clean` (if present)
- Selective-risk `AURC`, `E-AURC`, `A!=B` polarity-disagreement AUROC, and `bs=1` latency.

Keeps best trainable LoRA + head weights strictly in CPU RAM (zero multi-GB `.pt` files on disk).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import EVAL_INDICES, LEXICAL_INDICES, POLARITY_TO_IDX, PRAG_HEADS
from src.eval.metrics import evaluate_polarity_slices, evaluate_pragmatic_predictions
from src.eval.heldout_evaluator import (
    assert_heldout_unlocked,
    evaluate_3way_polarity_retention,
    evaluate_h6_dual_slice,
    evaluate_v1_test_frozen,
    evaluate_viisa_3to2,
)
from src.models.calibration import (
    apply_binary_platt,
    apply_multiclass_temperature,
    fit_binary_platt,
    fit_multiclass_temperature,
    oof_binary_platt_probs,
    oof_multiclass_temperature_probs,
    sigmoid_np,
    softmax_np,
    tune_binary_thresholds,
)
from src.models.losses import AsymmetricLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path, *, confirm_heldout_eval: bool = False) -> list[dict[str, Any]]:
    assert_heldout_unlocked(path, confirm_heldout_eval=confirm_heldout_eval)
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class LoRALinear(nn.Module):
    """Pure-PyTorch low-rank adapter wrapping a frozen nn.Linear layer."""

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        # Trainable LoRA factors in fp32 for stable AdamW updates
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_d = self.dropout(x)
        a_w = self.lora_A.to(dtype=x_d.dtype)
        b_w = self.lora_B.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, a_w), b_w) * self.scaling
        return out + delta


def inject_lora_adapters(
    module: nn.Module,
    *,
    target_names: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> int:
    """Replace target nn.Linear submodules in-place with frozen-base LoRALinear wrappers."""
    targets = set(target_names)
    replaced = 0
    for parent_name, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(
                    parent,
                    child_name,
                    LoRALinear(child, r=r, alpha=alpha, dropout=dropout),
                )
                replaced += 1
    return replaced


def last_nonpad_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Select exact last non-padding token hidden state (invariant to left/right padding)."""
    bsz, seq_len, _ = hidden_states.shape
    pos = torch.arange(1, seq_len + 1, device=attention_mask.device, dtype=torch.long).unsqueeze(0)
    idx = (attention_mask.long() * pos).argmax(dim=1)
    batch_idx = torch.arange(bsz, device=hidden_states.device)
    return hidden_states[batch_idx, idx]


class QwenLoRAMultiTaskModel(nn.Module):
    """Decoder backbone + pure-PyTorch LoRA + last-token 6-head pragmatic + 3-class polarity."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        hidden_size: int,
        num_prag_heads: int = 6,
        num_polarity_classes: int = 3,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        head_dropout: float = 0.1,
        target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        if hasattr(self.backbone, "config"):
            self.backbone.config.use_cache = False

        self.num_lora_layers = inject_lora_adapters(
            self.backbone,
            target_names=target_modules,
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )
        if self.num_lora_layers == 0:
            raise RuntimeError(f"No target linear layers matched {target_modules} for LoRA injection.")

        if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.backbone.gradient_checkpointing_enable()
            if hasattr(self.backbone, "enable_input_require_grads"):
                self.backbone.enable_input_require_grads()

        self.head_dropout = nn.Dropout(p=float(head_dropout))
        self.prag_head = nn.Linear(int(hidden_size), int(num_prag_heads))
        self.pol_head = nn.Linear(int(hidden_size), int(num_polarity_classes))

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return ONLY trainable LoRA + classification head weights on CPU (~40 MB vs ~15 GB)."""
        return {
            name: param.detach().cpu().clone()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        missing_trainable = [m for m in missing if m in trainable_names]
        if missing_trainable or unexpected:
            raise RuntimeError(
                f"Trainable state mismatch: missing_trainable={missing_trainable}, unexpected={unexpected}"
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state
        pooled = last_nonpad_pool(hidden, attention_mask).float()
        pooled = self.head_dropout(pooled)
        return {
            "prag_logits": self.prag_head(pooled),
            "polarity_logits": self.pol_head(pooled),
        }


class RawTextMultiTaskDataset(Dataset):
    """Minimal raw-text dataset (strictly input_ids + attention_mask at inference)."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        max_length: int = 128,
        include_labels: bool = True,
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.include_labels = bool(include_labels)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.records[idx]
        text = str(r.get("text") or "")
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            add_special_tokens=True,
        )
        item: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if self.include_labels:
            labels = r.get("labels") or {}
            lmask = r.get("label_mask") or {}
            y_prag = [int(labels.get(h, 0)) for h in PRAG_HEADS]
            m_prag = [1.0 if bool(lmask.get(h, True)) else 0.0 for h in PRAG_HEADS]
            pol_str = str(labels.get("polarity_intended") or "").lower()
            y_pol = int(POLARITY_TO_IDX.get(pol_str, -100))
            if not bool(lmask.get("polarity_intended", True)):
                y_pol = -100
            item["prag_labels"] = y_prag
            item["prag_mask"] = m_prag
            item["polarity_label"] = y_pol
        return item


class PadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            n = len(x["input_ids"])
            input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(x["attention_mask"], dtype=torch.long)
        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "prag_labels" in batch[0]:
            out["prag_labels"] = torch.tensor([x["prag_labels"] for x in batch], dtype=torch.float32)
            out["prag_mask"] = torch.tensor([x["prag_mask"] for x in batch], dtype=torch.float32)
            out["polarity_label"] = torch.tensor([x["polarity_label"] for x in batch], dtype=torch.long)
        return out


def compute_aurc_eaurc(pol_probs: np.ndarray, y_pol: np.ndarray) -> dict[str, float]:
    """Exact discrete AURC and Excess-AURC (in percentage points, lower = better)."""
    valid = y_pol >= 0
    probs = np.asarray(pol_probs[valid], dtype=np.float64)
    y = np.asarray(y_pol[valid], dtype=np.int64)
    n = len(y)
    if n == 0:
        return {"n": 0, "aurc_pp": float("nan"), "e_aurc_pp": float("nan"), "error_rate_pp": float("nan")}
    confs = probs.max(axis=1)
    errs = (probs.argmax(axis=1) != y).astype(np.float64)
    order = np.argsort(-confs, kind="mergesort")
    e_s = errs[order]
    cum_e = np.cumsum(e_s)
    k = np.arange(1, n + 1, dtype=np.float64)
    risk_at_k = cum_e / k
    aurc = float(np.mean(risk_at_k))
    err_rate = float(np.mean(errs))
    opt_aurc = err_rate + (1.0 - err_rate) * math.log(max(1.0 - err_rate, 1e-12)) if err_rate > 1e-12 else 0.0
    e_aurc = aurc - opt_aurc
    return {
        "n": int(n),
        "aurc_pp": round(aurc * 100.0, 3),
        "e_aurc_pp": round(e_aurc * 100.0, 3),
        "error_rate_pp": round(err_rate * 100.0, 3),
    }


def compute_disagreement_auroc(records: Sequence[dict[str, Any]], pol_probs: np.ndarray) -> dict[str, Any]:
    """Compute AUROC of polarity uncertainty (1 - max_prob) predicting human A!=B polarity disagreement."""
    flags: list[int] = []
    valid_idx: list[int] = []
    for i, r in enumerate(records):
        meta = r.get("meta") or {}
        if "human_unanimous_pol" in meta and meta["human_unanimous_pol"] is not None:
            flags.append(0 if bool(meta["human_unanimous_pol"]) else 1)
            valid_idx.append(i)
    if not flags or len(set(flags)) < 2:
        return {"n": len(flags), "n_disagree": int(sum(flags)), "auroc_pp": None}
    y_dis = np.asarray(flags, dtype=np.int64)
    unc = 1.0 - np.asarray(pol_probs[valid_idx], dtype=np.float64).max(axis=1)
    return {
        "n": int(len(y_dis)),
        "n_disagree": int(y_dis.sum()),
        "auroc_pp": round(float(roc_auc_score(y_dis, unc)) * 100.0, 3),
    }


def extract_lex_eval_prauc(per_head: dict[str, Any]) -> dict[str, float]:
    lex_vals = [float(per_head[PRAG_HEADS[i]]["pr_auc"]) for i in LEXICAL_INDICES if per_head[PRAG_HEADS[i]].get("pr_auc") is not None]
    eval_vals = [float(per_head[PRAG_HEADS[i]]["pr_auc"]) for i in EVAL_INDICES if per_head[PRAG_HEADS[i]].get("pr_auc") is not None]
    all_vals = lex_vals + eval_vals
    return {
        "mean_pr_auc_pp": round(float(np.mean(all_vals)) * 100.0, 2) if all_vals else float("nan"),
        "lex2_pr_auc_pp": round(float(np.mean(lex_vals)) * 100.0, 2) if lex_vals else float("nan"),
        "eval4_pr_auc_pp": round(float(np.mean(eval_vals)) * 100.0, 2) if eval_vals else float("nan"),
    }


@torch.no_grad()
def predict_logits(
    model: QwenLoRAMultiTaskModel,
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, np.ndarray]:
    ds = RawTextMultiTaskDataset(records, tokenizer, max_length=max_length, include_labels=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=PadCollator(pad_id))
    model.eval()
    prag_list: list[np.ndarray] = []
    pol_list: list[np.ndarray] = []
    amp_enabled = device.type == "cuda" and use_bf16
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        prag_list.append(out["prag_logits"].float().cpu().numpy())
        pol_list.append(out["polarity_logits"].float().cpu().numpy())
    return {
        "prag_logits": np.concatenate(prag_list, axis=0),
        "polarity_logits": np.concatenate(pol_list, axis=0),
    }


@torch.no_grad()
def measure_bs1_latency(
    model: QwenLoRAMultiTaskModel,
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int,
    device: torch.device,
    n_warmup: int = 20,
    n_measure: int = 100,
    use_bf16: bool = True,
) -> dict[str, Any]:
    model.eval()
    sample_recs = list(records[: max(1, min(len(records), n_measure))])
    encoded = [
        tokenizer(
            str(r.get("text") or ""),
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        for r in sample_recs
    ]
    amp_enabled = device.type == "cuda" and use_bf16

    for i in range(n_warmup):
        enc = encoded[i % len(encoded)]
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _ = model(input_ids=ids, attention_mask=mask)
    if device.type == "cuda":
        torch.cuda.synchronize()

    lat_ms: list[float] = []
    for enc in encoded:
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _ = model(input_ids=ids, attention_mask=mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "n_measured": int(len(arr)),
        "n_warmup": int(n_warmup),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
    }


def format_preds(
    records: Sequence[dict[str, Any]],
    prag_logits: np.ndarray,
    pol_logits: np.ndarray,
    *,
    platt_params: list[dict[str, float]],
    pol_temperature: float,
) -> list[dict[str, Any]]:
    p_raw = sigmoid_np(prag_logits)
    p_cal = apply_binary_platt(prag_logits, platt_params)
    pol_probs = apply_multiclass_temperature(pol_logits, float(pol_temperature))
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        rows.append(
            {
                "example_id": r.get("example_id", f"row_{i}"),
                "prag_logits": [round(float(x), 5) for x in prag_logits[i]],
                "prag_probs_raw": [round(float(x), 5) for x in p_raw[i]],
                "prag_probs_cal": [round(float(x), 5) for x in p_cal[i]],
                "polarity_logits": [round(float(x), 5) for x in pol_logits[i]],
                "polarity_probs": [round(float(x), 5) for x in pol_probs[i]],
            }
        )
    return rows


def run_single_seed(
    *,
    seed: int,
    model_id: str,
    train_records: list[dict[str, Any]],
    dev_records: list[dict[str, Any]],
    h6_records: list[dict[str, Any]],
    v1_test_records: list[dict[str, Any]],
    v1_test_clean_records: list[dict[str, Any]] | None,
    viisa_records: list[dict[str, Any]] | None,
    vsfc_records: list[dict[str, Any]] | None,
    tokenizer: Any,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    t_seed0 = time.perf_counter()
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(f"\n[seed={seed}] Loading offline {model_id} in bf16 (AutoModel, no lm_head)...", flush=True)
    backbone = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        local_files_only=True,
    )
    hidden_size = int(backbone.config.hidden_size)
    model = QwenLoRAMultiTaskModel(
        backbone,
        hidden_size=hidden_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        head_dropout=args.head_dropout,
        gradient_checkpointing=not args.no_grad_ckpt,
    )
    model.to(device)

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[seed={seed}] LoRA injected into {model.num_lora_layers} linear layers | "
        f"trainable={n_train:,} / total={n_total:,} ({100.0 * n_train / max(1, n_total):.3f}%)",
        flush=True,
    )

    train_ds = RawTextMultiTaskDataset(train_records, tokenizer, max_length=args.max_length, include_labels=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=PadCollator(pad_id),
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    asl_loss_fn = AsymmetricLoss(gamma_pos=0.0, gamma_neg=3.0, clip=0.05)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / float(args.grad_accum_steps))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    y_dev_prag = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in dev_records], dtype=np.int64)
    y_dev_pol = np.asarray(
        [POLARITY_TO_IDX.get(str(r["labels"].get("polarity_intended") or "").lower(), -1) for r in dev_records],
        dtype=np.int64,
    )

    best_dev_prauc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    amp_enabled = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_prag_sum = 0.0
        loss_pol_sum = 0.0
        n_micro = 0
        accum = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            y_prag = batch["prag_labels"].to(device, non_blocking=True)
            m_prag = batch["prag_mask"].to(device, non_blocking=True)
            y_pol = batch["polarity_label"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                l_prag = asl_loss_fn(out["prag_logits"], y_prag, mask=m_prag)
                if (y_pol != -100).any():
                    l_pol = F.cross_entropy(out["polarity_logits"].float(), y_pol, ignore_index=-100)
                else:
                    l_pol = out["polarity_logits"].float().sum() * 0.0
                loss = l_prag + l_pol

            (loss / float(args.grad_accum_steps)).backward()
            loss_prag_sum += float(l_prag.detach().item())
            loss_pol_sum += float(l_pol.detach().item())
            n_micro += 1
            accum += 1

            if accum >= args.grad_accum_steps or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0

        dev_out = predict_logits(
            model,
            dev_records,
            tokenizer,
            max_length=args.max_length,
            batch_size=args.eval_batch_size,
            device=device,
        )
        dev_p_raw = sigmoid_np(dev_out["prag_logits"])
        dev_rep_raw = evaluate_pragmatic_predictions(y_dev_prag, dev_p_raw, thresholds=[0.5] * len(PRAG_HEADS))
        dev_prauc = float(dev_rep_raw["mean_pr_auc"])
        dev_pol_rep = evaluate_polarity_slices(y_dev_pol, softmax_np(dev_out["polarity_logits"], axis=-1), y_dev_prag)
        dev_pol_f1 = float(dev_pol_rep["overall"]["macro_f1"])
        ep_sec = time.perf_counter() - t_ep

        ep_log = {
            "epoch": epoch,
            "seconds": round(ep_sec, 2),
            "loss_prag": round(loss_prag_sum / max(1, n_micro), 5),
            "loss_pol": round(loss_pol_sum / max(1, n_micro), 5),
            "dev_mean_pr_auc": round(dev_prauc, 6),
            "dev_pol_macro_f1": round(dev_pol_f1, 6),
        }
        history.append(ep_log)
        print(
            f"[seed={seed} ep {epoch:02d}/{args.epochs}] {ep_sec:5.1f}s | "
            f"l_prag={ep_log['loss_prag']:.4f} l_pol={ep_log['loss_pol']:.4f} | "
            f"dev_pr_auc={dev_prauc:.4f} dev_pol_f1={dev_pol_f1:.4f}",
            flush=True,
        )

        if dev_prauc > best_dev_prauc + 1e-7:
            best_dev_prauc = dev_prauc
            best_epoch = epoch
            best_state = model.trainable_state_dict()

    if best_state is not None:
        model.load_trainable_state_dict(best_state)

    peak_vram_mib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
        if device.type == "cuda"
        else 0.0
    )

    # --- Strictly Frozen Calibration on v1/dev (ZERO held-out fitting) ---
    dev_out = predict_logits(
        model, dev_records, tokenizer, max_length=args.max_length, batch_size=args.eval_batch_size, device=device
    )
    prag_platt = fit_binary_platt(dev_out["prag_logits"], y_dev_prag)
    pol_temp = float(fit_multiclass_temperature(dev_out["polarity_logits"], y_dev_pol))
    dev_p_cal = apply_binary_platt(dev_out["prag_logits"], prag_platt)
    dev_thr_list, dev_best_f1s = tune_binary_thresholds(dev_p_cal, y_dev_prag, grid_min=0.05, grid_max=0.95, step=0.01)
    dev_thresholds = {h: float(dev_thr_list[i]) for i, h in enumerate(PRAG_HEADS)}
    source_cal_priors = {h: float(np.mean(dev_p_cal[:, i])) for i, h in enumerate(PRAG_HEADS)}

    dev_p_oof = oof_binary_platt_probs(dev_out["prag_logits"], y_dev_prag, n_splits=5, seed=seed)
    dev_pol_oof = oof_multiclass_temperature_probs(dev_out["polarity_logits"], y_dev_pol, n_splits=5, seed=seed)
    dev_thr_oof, _ = tune_binary_thresholds(dev_p_oof, y_dev_prag, grid_min=0.05, grid_max=0.95, step=0.01)
    dev_oof_report = {
        "n": int(len(dev_records)),
        "pragmatic_oof": evaluate_pragmatic_predictions(y_dev_prag, dev_p_oof, thresholds=dev_thr_oof),
        "polarity_oof": evaluate_polarity_slices(y_dev_pol, dev_pol_oof, y_dev_prag),
    }

    cal_payload = {
        "use_platt_calibration": True,
        "prag_platt_params": prag_platt,
        "polarity_temperature": pol_temp,
        "dev_thresholds_fine_0_01": dev_thresholds,
        "dev_best_f1s": {h: float(dev_best_f1s[i]) for i, h in enumerate(PRAG_HEADS)},
        "source_cal_priors": [source_cal_priors[h] for h in PRAG_HEADS],
    }
    write_json(seed_dir / "calibration.json", cal_payload)
    write_json(seed_dir / "metrics_dev.json", dev_oof_report)
    write_jsonl(
        seed_dir / "predictions_dev.jsonl",
        format_preds(
            dev_records,
            dev_out["prag_logits"],
            dev_out["polarity_logits"],
            platt_params=prag_platt,
            pol_temperature=pol_temp,
        ),
    )

    # --- One-Shot Held-Out Evaluation (v1/test, CP-Random, CP-Challenge, optional ViISA/UIT-VSFC) ---
    out_v1 = predict_logits(
        model, v1_test_records, tokenizer, max_length=args.max_length, batch_size=args.eval_batch_size, device=device
    )
    rep_v1 = evaluate_v1_test_frozen(
        v1_test_records,
        out_v1["prag_logits"],
        out_v1["polarity_logits"],
        platt_params=prag_platt,
        dev_thresholds=dev_thresholds,
        pol_temperature=pol_temp,
    )
    write_json(seed_dir / "metrics_v1_test.json", rep_v1)
    write_jsonl(
        seed_dir / "predictions_v1_test.jsonl",
        format_preds(
            v1_test_records,
            out_v1["prag_logits"],
            out_v1["polarity_logits"],
            platt_params=prag_platt,
            pol_temperature=pol_temp,
        ),
    )

    if v1_test_clean_records:
        out_v1c = predict_logits(
            model, v1_test_clean_records, tokenizer, max_length=args.max_length, batch_size=args.eval_batch_size, device=device
        )
        rep_v1c = evaluate_v1_test_frozen(
            v1_test_clean_records,
            out_v1c["prag_logits"],
            out_v1c["polarity_logits"],
            platt_params=prag_platt,
            dev_thresholds=dev_thresholds,
            pol_temperature=pol_temp,
        )
        write_json(seed_dir / "metrics_v1_test_clean.json", rep_v1c)

    out_h6 = predict_logits(
        model, h6_records, tokenizer, max_length=args.max_length, batch_size=args.eval_batch_size, device=device
    )
    rep_h6 = evaluate_h6_dual_slice(
        h6_records,
        out_h6["prag_logits"],
        out_h6["polarity_logits"],
        platt_params=prag_platt,
        dev_thresholds=dev_thresholds,
        source_priors=source_cal_priors,
        pol_temperature=pol_temp,
    )
    write_json(seed_dir / "metrics_h6.json", rep_h6)
    write_jsonl(
        seed_dir / "predictions_h6.jsonl",
        format_preds(
            h6_records,
            out_h6["prag_logits"],
            out_h6["polarity_logits"],
            platt_params=prag_platt,
            pol_temperature=pol_temp,
        ),
    )

    ext_summary: dict[str, Any] = {}
    if viisa_records:
        out_viisa = predict_logits(
            model, viisa_records, tokenizer, max_length=args.max_length, batch_size=args.eval_batch_size, device=device
        )
        y_bin = np.asarray([1 if str(r["labels"]["polarity_binary"]).lower() == "positive" else 0 for r in viisa_records], dtype=np.int64)
        rep_viisa = evaluate_viisa_3to2(out_viisa["polarity_logits"], y_bin, pol_temperature=pol_temp)
        write_json(seed_dir / "metrics_viisa.json", rep_viisa)
        ext_summary["viisa_bin_macro_f1_pp"] = round(float(rep_viisa["binary_macro_f1"]) * 100.0, 2)
        ext_summary["viisa_pos_recall_pp"] = round(float(rep_viisa["positive_implicit_recall"]) * 100.0, 2)

    if vsfc_records:
        out_vsfc = predict_logits(
            model, vsfc_records, tokenizer, max_length=args.max_length, batch_size=args.eval_batch_size, device=device
        )
        y_vsfc = np.asarray([POLARITY_TO_IDX.get(str(r["labels"]["polarity_intended"]).lower(), -1) for r in vsfc_records], dtype=np.int64)
        rep_vsfc = evaluate_3way_polarity_retention(out_vsfc["polarity_logits"], y_vsfc, pol_temperature=pol_temp)
        write_json(seed_dir / "metrics_uit_vsfc_clean.json", rep_vsfc)
        ext_summary["uit_vsfc_macro_f1_pp"] = round(float(rep_vsfc["macro_f1"]) * 100.0, 2)

    # --- Selective-Risk AURC / E-AURC & A!=B Polarity Disagreement AUROC ---
    y_v1_pol = np.asarray([POLARITY_TO_IDX.get(str(r["labels"].get("polarity_intended") or "").lower(), -1) for r in v1_test_records], dtype=np.int64)
    v1_pol_probs = apply_multiclass_temperature(out_v1["polarity_logits"], pol_temp)
    h6_pol_probs = apply_multiclass_temperature(out_h6["polarity_logits"], pol_temp)
    y_h6_pol = np.asarray([POLARITY_TO_IDX.get(str(r["labels"].get("polarity_intended") or "").lower(), -1) for r in h6_records], dtype=np.int64)
    subsets = [str(r.get("subset", r.get("split_role", ""))).lower() for r in h6_records]
    idx_rand = np.asarray([i for i, s in enumerate(subsets) if "random" in s], dtype=int)
    idx_chal = np.asarray([i for i, s in enumerate(subsets) if "challenge" in s], dtype=int)

    selective_risk = {
        "v1_test": compute_aurc_eaurc(v1_pol_probs, y_v1_pol),
        "cp_random": compute_aurc_eaurc(h6_pol_probs[idx_rand], y_h6_pol[idx_rand]),
        "cp_challenge": compute_aurc_eaurc(h6_pol_probs[idx_chal], y_h6_pol[idx_chal]),
        "v1_test_disagreement_auroc": compute_disagreement_auroc(v1_test_records, v1_pol_probs),
    }
    write_json(seed_dir / "selective_risk.json", selective_risk)

    # --- Uncontended bs=1 Latency (only needed once, fast ~2s) ---
    latency = measure_bs1_latency(
        model,
        v1_test_records,
        tokenizer,
        max_length=args.max_length,
        device=device,
        n_warmup=args.latency_warmup,
        n_measure=args.latency_samples,
    )
    latency["peak_vram_mib"] = peak_vram_mib
    write_json(seed_dir / "latency_bs1.json", latency)

    elapsed_sec = time.perf_counter() - t_seed0

    v1_pr = extract_lex_eval_prauc(rep_v1["pragmatic_dev_threshold"]["per_head"])
    cpr_pr = extract_lex_eval_prauc(rep_h6["random_600"]["per_head"])
    cpc_pr = extract_lex_eval_prauc(rep_h6["challenge_400"]["per_head"])

    seed_summary = {
        "seed": seed,
        "model_id": model_id,
        "best_epoch": best_epoch,
        "best_dev_mean_pr_auc": round(best_dev_prauc, 6),
        "elapsed_seconds": round(elapsed_sec, 2),
        "elapsed_minutes": round(elapsed_sec / 60.0, 2),
        "peak_vram_mib": peak_vram_mib,
        "trainable_params": n_train,
        "total_params": n_total,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "pol_temperature": round(pol_temp, 4),
        "history": history,
        "v1_test": {
            **v1_pr,
            "pos_f1_pp": round(float(rep_v1["pragmatic_dev_threshold"]["mean_positive_f1"]) * 100.0, 2),
            "brier": round(float(rep_v1["pragmatic_dev_threshold"]["mean_brier"]), 5),
            "pol_f1_pp": round(float(rep_v1["polarity"]["overall"]["macro_f1"]) * 100.0, 2),
            "aurc_pp": selective_risk["v1_test"]["aurc_pp"],
            "e_aurc_pp": selective_risk["v1_test"]["e_aurc_pp"],
            "disagree_auroc_pp": selective_risk["v1_test_disagreement_auroc"]["auroc_pp"],
        },
        "cp_random": {
            **cpr_pr,
            "pos_f1_pp": round(float(rep_h6["random_600"]["mean_pos_f1_dev_thr"]) * 100.0, 2),
            "brier": round(float(rep_h6["random_600"]["mean_brier_cal"]), 5),
            "pol_f1_pp": round(float(rep_h6["random_600"]["polarity"]["overall"]["macro_f1"]) * 100.0, 2),
            "aurc_pp": selective_risk["cp_random"]["aurc_pp"],
            "e_aurc_pp": selective_risk["cp_random"]["e_aurc_pp"],
        },
        "cp_challenge": {
            **cpc_pr,
            "pos_f1_pp": round(float(rep_h6["challenge_400"]["mean_pos_f1_dev_thr"]) * 100.0, 2),
            "brier": round(float(rep_h6["challenge_400"]["mean_brier_cal"]), 5),
            "pol_f1_pp": round(float(rep_h6["challenge_400"]["polarity"]["overall"]["macro_f1"]) * 100.0, 2),
            "aurc_pp": selective_risk["cp_challenge"]["aurc_pp"],
            "e_aurc_pp": selective_risk["cp_challenge"]["e_aurc_pp"],
        },
        "external": ext_summary,
        "latency_bs1": latency,
    }
    write_json(seed_dir / "seed_summary.json", seed_summary)

    # Free GPU memory cleanly before next seed
    del model, backbone, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[seed={seed} DONE in {elapsed_sec/60.0:.2f}m | peak={peak_vram_mib:.0f} MiB] "
        f"v1 PR={v1_pr['mean_pr_auc_pp']:.2f} (Lex2={v1_pr['lex2_pr_auc_pp']:.2f}, Eval4={v1_pr['eval4_pr_auc_pp']:.2f}) "
        f"PolF1={seed_summary['v1_test']['pol_f1_pp']:.2f} AURC={seed_summary['v1_test']['aurc_pp']:.2f} | "
        f"CP-Rand PR={cpr_pr['mean_pr_auc_pp']:.2f} Brier={seed_summary['cp_random']['brier']:.4f} AURC={seed_summary['cp_random']['aurc_pp']:.2f} | "
        f"CP-Chal PR={cpc_pr['mean_pr_auc_pp']:.2f} Brier={seed_summary['cp_challenge']['brier']:.4f} AURC={seed_summary['cp_challenge']['aurc_pp']:.2f} | "
        f"bs=1 p50={latency['p50_ms']:.2f}ms",
        flush=True,
    )
    return seed_summary


def aggregate_seeds(seed_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(section: str, key: str) -> dict[str, Any]:
        vals = [s[section][key] for s in seed_summaries if s.get(section, {}).get(key) is not None]
        if not vals:
            return {"mean": None, "std": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
        }

    agg: dict[str, Any] = {
        "n_seeds": len(seed_summaries),
        "seeds": [s["seed"] for s in seed_summaries],
        "v1_test": {k: _agg("v1_test", k) for k in ("mean_pr_auc_pp", "lex2_pr_auc_pp", "eval4_pr_auc_pp", "pos_f1_pp", "brier", "pol_f1_pp", "aurc_pp", "e_aurc_pp", "disagree_auroc_pp")},
        "cp_random": {k: _agg("cp_random", k) for k in ("mean_pr_auc_pp", "lex2_pr_auc_pp", "eval4_pr_auc_pp", "pos_f1_pp", "brier", "pol_f1_pp", "aurc_pp", "e_aurc_pp")},
        "cp_challenge": {k: _agg("cp_challenge", k) for k in ("mean_pr_auc_pp", "lex2_pr_auc_pp", "eval4_pr_auc_pp", "pos_f1_pp", "brier", "pol_f1_pp", "aurc_pp", "e_aurc_pp")},
        "latency_bs1_p50_ms": _agg("latency_bs1", "p50_ms"),
        "latency_bs1_p95_ms": _agg("latency_bs1", "p95_ms"),
        "peak_vram_mib": round(float(max(s["peak_vram_mib"] for s in seed_summaries)), 1),
    }
    return agg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Supervised Qwen2.5-7B-Instruct LoRA Multi-Task OOD Comparator")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train-file", type=Path, default=Path("data_dev/p1_v1_dev/train.jsonl"))
    ap.add_argument("--dev-file", type=Path, default=Path("data_dev/p1_v1_dev/dev.jsonl"))
    ap.add_argument("--data-heldout-dir", type=Path, default=Path("data_heldout"))
    ap.add_argument("--data-external-dir", type=Path, default=Path("data_external"))
    ap.add_argument("--output-dir", type=Path, default=Path("runs_c7/qwen7b_sft"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    ap.add_argument("--max-minutes-per-seed-for-multi", type=float, default=8.5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum-steps", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--head-dropout", type=float, default=0.1)
    ap.add_argument("--no-grad-ckpt", action="store_true", default=False)
    ap.add_argument("--latency-warmup", type=int, default=20)
    ap.add_argument("--latency-samples", type=int, default=100)
    ap.add_argument("--confirm-heldout-eval", action="store_true", default=False)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.confirm_heldout_eval:
        raise PermissionError("Pass --confirm-heldout-eval to evaluate held-out splits.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_records = read_jsonl(args.train_file, confirm_heldout_eval=False)
    dev_records = read_jsonl(args.dev_file, confirm_heldout_eval=False)

    h6_rand = read_jsonl(args.data_heldout_dir / "tier2_h6" / "h6_random_600.jsonl", confirm_heldout_eval=True)
    h6_chal = read_jsonl(args.data_heldout_dir / "tier2_h6" / "h6_challenge_400.jsonl", confirm_heldout_eval=True)
    for r in h6_rand:
        r.setdefault("subset", "random_600")
    for r in h6_chal:
        r.setdefault("subset", "challenge_400")
    h6_records = h6_rand + h6_chal

    v1_test_records = read_jsonl(args.data_heldout_dir / "tier4_v1_test" / "v1_test_full.jsonl", confirm_heldout_eval=True)
    v1_clean_path = args.data_heldout_dir / "tier4_v1_test" / "v1_test_clean.jsonl"
    v1_test_clean_records = read_jsonl(v1_clean_path, confirm_heldout_eval=True) if v1_clean_path.is_file() else None

    viisa_path = args.data_external_dir / "viisa" / "sealed_eval.jsonl"
    viisa_records = read_jsonl(viisa_path, confirm_heldout_eval=True) if viisa_path.is_file() else None

    vsfc_path = args.data_external_dir / "uit_vsfc" / "sealed_test_clean_vs_v1.jsonl"
    vsfc_records = read_jsonl(vsfc_path, confirm_heldout_eval=True) if vsfc_path.is_file() else None

    seed_summaries: list[dict[str, Any]] = []
    for idx, seed in enumerate(args.seeds):
        s_res = run_single_seed(
            seed=seed,
            model_id=args.model_id,
            train_records=train_records,
            dev_records=dev_records,
            h6_records=h6_records,
            v1_test_records=v1_test_records,
            v1_test_clean_records=v1_test_clean_records,
            viisa_records=viisa_records,
            vsfc_records=vsfc_records,
            tokenizer=tokenizer,
            out_dir=args.output_dir,
            args=args,
            device=device,
        )
        seed_summaries.append(s_res)
        if idx == 0 and len(args.seeds) > 1 and s_res["elapsed_minutes"] > args.max_minutes_per_seed_for_multi:
            print(
                f"[ADAPTIVE BUDGET] Seed {seed} took {s_res['elapsed_minutes']:.2f}m > "
                f"{args.max_minutes_per_seed_for_multi:.2f}m; stopping cleanly with S=1.",
                flush=True,
            )
            break

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": args.model_id,
        "config": {
            "epochs": args.epochs,
            "max_length": args.max_length,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "effective_batch_size": args.micro_batch_size * args.grad_accum_steps,
            "lr": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "pragmatic_loss": "AsymmetricLoss(gamma_pos=0.0, gamma_neg=3.0, clip=0.05)",
            "polarity_loss": "CrossEntropyLoss",
            "calibration": "v1/dev frozen 2-param Platt + multiclass temperature (ZERO held-out fitting)",
        },
        "aggregate": aggregate_seeds(seed_summaries),
        "per_seed": seed_summaries,
    }
    write_json(args.output_dir / "qwen7b_lora_summary.json", summary)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
