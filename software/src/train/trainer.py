"""Deterministic PyTorch trainer for PragSplit and all baseline conditions.

Key guarantees:
- Strict zero inference-time leakage: eval passes ONLY (input_ids, attention_mask)
- Non-circular literal anchor interleaving at exact `aux_ratio` (default 0.25, capped <= 1 pass/epoch)
- Threshold-free checkpoint selection on dev Mean PR-AUC (the experimental protocol (README.md))
- Post-hoc per-head temperature scaling + fine 0.01-grid dev thresholding + EM prior adjustment
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from ..constants import POLARITY_LABELS, POLARITY_TO_IDX, PRAG_HEADS
from ..eval.metrics import compute_full_eval_report
from ..models.calibration import (
    apply_binary_platt,
    apply_multiclass_temperature,
    em_prior_shift_binary,
    fit_binary_platt,
    fit_multiclass_temperature,
    oof_binary_platt_probs,
    oof_multiclass_temperature_probs,
    sigmoid_np,
    softmax_np,
    tune_binary_thresholds,
)
from ..models.losses import PragSplitLoss


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    seed: int = 17
    max_length: int = 192
    micro_batch_size: int = 16
    eval_batch_size: int = 32
    grad_accum_steps: int = 2
    backbone_lr: float = 3e-5
    head_lr_mult: float = 5.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    max_epochs: int = 15
    patience: int = 4
    precision: str = "bf16"
    aux_ratio: float = 0.25
    threshold_grid_min: float = 0.05
    threshold_grid_max: float = 0.95
    threshold_grid_step: float = 0.01
    threshold_objective: str = "positive_f1"
    use_temperature_scaling: bool = True
    use_em_prior_shift: bool = True
    use_pcgrad: bool = False
    dev_selection_metric: str = "mean_pr_auc"
    num_workers: int = 0
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _resolve_amp_dtype(precision: str, device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Return (use_amp, amp_dtype, use_grad_scaler)."""
    if device.type != "cuda":
        return False, torch.float32, False
    prec = precision.lower()
    if prec == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if prec == "fp16":
        return True, torch.float16, True
    return False, torch.float32, False


def _extract_gold_arrays(records: Sequence[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    n = len(records)
    y_prag = np.zeros((n, len(PRAG_HEADS)), dtype=np.int64)
    y_pol = np.full((n,), -1, dtype=np.int64)
    for i, rec in enumerate(records):
        lbls = rec["labels"]
        for j, h in enumerate(PRAG_HEADS):
            y_prag[i, j] = int(lbls[h])
        pol_s = lbls.get("polarity_intended")
        if pol_s in POLARITY_TO_IDX:
            y_pol[i] = POLARITY_TO_IDX[pol_s]
    return y_prag, y_pol


class PragSplitTrainer:
    """Clean, reproducible trainer for PragSplit and all 1-factor ablation conditions."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: PragSplitLoss,
        train_config: TrainConfig,
        collator: Any,
        *,
        active_heads: Sequence[str] | None = None,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.cfg = train_config
        self.collator = collator
        self.active_heads = tuple(active_heads) if active_heads is not None else PRAG_HEADS
        self.device = _resolve_device(train_config.device)
        self.use_amp, self.amp_dtype, self.use_scaler = _resolve_amp_dtype(
            train_config.precision, self.device
        )
        self.model.to(self.device)

    @torch.no_grad()
    def predict_logits(self, dataset: Any) -> dict[str, np.ndarray]:
        """Run strictly leak-free inference passing ONLY `input_ids` and `attention_mask`."""
        self.model.eval()
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.eval_batch_size,
            shuffle=False,
            collate_fn=self.collator,
            num_workers=self.cfg.num_workers,
        )

        prag_list: list[np.ndarray] = []
        pol_list: list[np.ndarray] = []
        surf_list: list[np.ndarray] = []

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                # STRICT ZERO-LEAKAGE: ONLY tokenized raw text enters forward()!
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)

            prag_list.append(out["prag_logits"].float().cpu().numpy())
            if "polarity_logits" in out:
                pol_list.append(out["polarity_logits"].float().cpu().numpy())
            if "surface_logits" in out:
                surf_list.append(out["surface_logits"].float().cpu().numpy())

        res: dict[str, np.ndarray] = {
            "prag_logits": np.concatenate(prag_list, axis=0),
        }
        if pol_list:
            res["polarity_logits"] = np.concatenate(pol_list, axis=0)
        if surf_list:
            res["surface_logits"] = np.concatenate(surf_list, axis=0)
        return res

    def _selection_score(
        self,
        dev_records: Sequence[dict[str, Any]],
        dev_logits: dict[str, np.ndarray],
    ) -> tuple[float, dict[str, Any]]:
        prag_probs = sigmoid_np(dev_logits["prag_logits"])
        pol_probs = softmax_np(dev_logits["polarity_logits"], axis=-1) if "polarity_logits" in dev_logits else None
        y_prag, _ = _extract_gold_arrays(dev_records)

        # Quick fine-grid thresholds for epoch diagnostic logging
        taus, _ = tune_binary_thresholds(
            prag_probs,
            y_prag,
            grid_min=self.cfg.threshold_grid_min,
            grid_max=self.cfg.threshold_grid_max,
            step=self.cfg.threshold_grid_step,
            objective=self.cfg.threshold_objective,
        )
        rep = compute_full_eval_report(
            dev_records,
            prag_probs,
            taus,
            pol_probs=pol_probs,
            active_heads=self.active_heads,
        )

        metric_name = self.cfg.dev_selection_metric
        if metric_name == "polarity_macro_f1":
            score = float(rep["polarity"]["overall"]["macro_f1"])
        elif metric_name == "mean_positive_f1":
            score = float(rep["pragmatic_dev_threshold"]["mean_positive_f1"] or 0.0)
        else:
            # Default locked selection metric: threshold-free dev Mean PR-AUC
            score = float(rep["pragmatic_dev_threshold"]["mean_pr_auc"] or 0.0)
        return score, rep

    def fit(
        self,
        train_dataset: Any,
        dev_dataset: Any,
        dev_records: Sequence[dict[str, Any]],
        *,
        aux_literal_dataset: Any | None = None,
    ) -> dict[str, Any]:
        """Train with early stopping on dev and restore best checkpoint weights."""
        set_deterministic_seed(self.cfg.seed)

        head_lr = self.cfg.backbone_lr * self.cfg.head_lr_mult
        if hasattr(self.model, "get_parameter_groups"):
            param_groups = self.model.get_parameter_groups(
                backbone_lr=self.cfg.backbone_lr,
                head_lr=head_lr,
                weight_decay=self.cfg.weight_decay,
            )
        else:
            param_groups = [
                {"params": [p for p in self.model.parameters() if p.requires_grad], "lr": self.cfg.backbone_lr}
            ]

        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.cfg.weight_decay)

        steps_per_epoch = max(
            1, math.ceil(math.ceil(len(train_dataset) / self.cfg.micro_batch_size) / self.cfg.grad_accum_steps)
        )
        total_steps = steps_per_epoch * self.cfg.max_epochs
        warmup_steps = int(round(total_steps * self.cfg.warmup_ratio))
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

        aux_every = int(round(1.0 / self.cfg.aux_ratio)) if (aux_literal_dataset is not None and self.cfg.aux_ratio > 0.0) else 0

        best_score = -1.0
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None
        epochs_no_improve = 0
        history: list[dict[str, Any]] = []

        shared_params = [p for n, p in self.model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        head_params = [p for n, p in self.model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]

        t0_all = time.perf_counter()
        for epoch in range(1, self.cfg.max_epochs + 1):
            t0 = time.perf_counter()
            self.model.train()

            gen = torch.Generator()
            gen.manual_seed(self.cfg.seed + epoch * 1009)
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.cfg.micro_batch_size,
                shuffle=True,
                generator=gen,
                collate_fn=self.collator,
                num_workers=self.cfg.num_workers,
            )

            aux_iter = None
            aux_steps_used = 0
            if aux_every > 0 and aux_literal_dataset is not None:
                aux_gen = torch.Generator()
                aux_gen.manual_seed(self.cfg.seed + epoch * 2027)
                aux_loader = DataLoader(
                    aux_literal_dataset,
                    batch_size=self.cfg.micro_batch_size,
                    shuffle=True,
                    generator=aux_gen,
                    collate_fn=self.collator,
                    num_workers=self.cfg.num_workers,
                )
                aux_iter = iter(aux_loader)

            optimizer.zero_grad(set_to_none=True)
            loss_accum_log: dict[str, float] = {}
            n_micro = 0
            accum_counter = 0

            for step_idx, batch in enumerate(train_loader, start=1):
                batch_dev = {
                    k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    fwd_kwargs: dict[str, Any] = {}
                    if "rationale_input_ids" in batch_dev:
                        fwd_kwargs["rationale_input_ids"] = batch_dev["rationale_input_ids"]
                        fwd_kwargs["rationale_attention_mask"] = batch_dev["rationale_attention_mask"]
                    out = self.model(
                        input_ids=batch_dev["input_ids"],
                        attention_mask=batch_dev["attention_mask"],
                        **fwd_kwargs,
                    )
                    if self.cfg.use_pcgrad:
                        task_losses, stats = self.loss_fn.compute_task_group_losses(out, batch_dev, model=self.model)
                    else:
                        loss, stats = self.loss_fn(out, batch_dev, model=self.model, literal_anchor_only=False)
                        scaled_loss = loss / float(self.cfg.grad_accum_steps)

                if self.cfg.use_pcgrad:
                    inv_accum = 1.0 / float(self.cfg.grad_accum_steps)
                    scaled_tasks = [tl * inv_accum for tl in task_losses]
                    task_grads: list[list[torch.Tensor | None]] = []
                    for idx_t, tl in enumerate(scaled_tasks):
                        need_graph = bool(head_params) or (idx_t < len(scaled_tasks) - 1)
                        g = torch.autograd.grad(tl, shared_params, retain_graph=need_graph, allow_unused=True)
                        task_grads.append(list(g))
                    if head_params:
                        h_sum = scaled_tasks[0]
                        for tl in scaled_tasks[1:]:
                            h_sum = h_sum + tl
                        h_grads = torch.autograd.grad(h_sum, head_params, retain_graph=False, allow_unused=True)
                        for p, hg in zip(head_params, h_grads):
                            if hg is not None:
                                g_h = hg.detach().to(dtype=p.dtype)
                                p.grad = g_h if p.grad is None else p.grad + g_h
                    active_idx = [k for k in range(len(shared_params)) if any(tg[k] is not None for tg in task_grads)]
                    if active_idx:
                        vecs = []
                        for tg in task_grads:
                            parts = [
                                (
                                    tg[k].detach().float().reshape(-1)
                                    if tg[k] is not None
                                    else torch.zeros(shared_params[k].numel(), device=self.device, dtype=torch.float32)
                                )
                                for k in active_idx
                            ]
                            vecs.append(torch.cat(parts))
                        proj = [v.clone() for v in vecs]
                        n_t = len(vecs)
                        for i_t in range(n_t):
                            order = [j_t for j_t in range(n_t) if j_t != i_t]
                            random.shuffle(order)
                            for j_t in order:
                                dot = torch.dot(proj[i_t], vecs[j_t])
                                if float(dot.item()) < 0.0:
                                    denom = torch.dot(vecs[j_t], vecs[j_t]).clamp(min=1e-12)
                                    proj[i_t] = proj[i_t] - (dot / denom) * vecs[j_t]
                        combined = proj[0]
                        for v in proj[1:]:
                            combined = combined + v
                        offset = 0
                        for k in active_idx:
                            p = shared_params[k]
                            n_el = p.numel()
                            g_k = combined[offset : offset + n_el].view_as(p).to(dtype=p.dtype)
                            offset += n_el
                            p.grad = g_k if p.grad is None else p.grad + g_k
                elif self.use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                for k, v in stats.items():
                    loss_accum_log[k] = loss_accum_log.get(k, 0.0) + v
                n_micro += 1
                accum_counter += 1

                # Optional interleaved literal-sentiment anchor step (capped <= 1 pass per epoch!)
                if aux_iter is not None and aux_every > 0 and (step_idx % aux_every == 0):
                    try:
                        aux_batch = next(aux_iter)
                    except StopIteration:
                        # Strictly stop after 1 pass per epoch (ZERO oversampling!)
                        aux_iter = None
                        aux_batch = None
                    if aux_batch is not None:
                        aux_dev = {
                            k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                            for k, v in aux_batch.items()
                        }
                        with torch.amp.autocast(
                            device_type=self.device.type,
                            dtype=self.amp_dtype,
                            enabled=self.use_amp,
                        ):
                            aux_out = self.model(
                                input_ids=aux_dev["input_ids"],
                                attention_mask=aux_dev["attention_mask"],
                                literal_anchor_only=True,
                            )
                            aux_loss, aux_stats = self.loss_fn(
                                aux_out, aux_dev, model=self.model, literal_anchor_only=True
                            )
                            scaled_aux = aux_loss / float(self.cfg.grad_accum_steps)
                        if self.use_scaler:
                            scaler.scale(scaled_aux).backward()
                        else:
                            scaled_aux.backward()
                        aux_steps_used += 1
                        for k, v in aux_stats.items():
                            loss_accum_log[k] = loss_accum_log.get(k, 0.0) + v

                if accum_counter >= self.cfg.grad_accum_steps or step_idx == len(train_loader):
                    if self.use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    if self.use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0

            dev_logits = self.predict_logits(dev_dataset)
            val_score, dev_rep = self._selection_score(dev_records, dev_logits)
            epoch_sec = time.perf_counter() - t0

            avg_losses = {k: round(v / max(1, n_micro), 6) for k, v in loss_accum_log.items()}
            ep_entry = {
                "epoch": epoch,
                "seconds": round(epoch_sec, 2),
                "aux_batches_used": aux_steps_used,
                "train_losses": avg_losses,
                "dev_selection_metric": self.cfg.dev_selection_metric,
                "dev_selection_score": round(val_score, 6),
                "dev_mean_pr_auc": dev_rep["pragmatic_dev_threshold"]["mean_pr_auc"],
                "dev_mean_positive_f1": dev_rep["pragmatic_dev_threshold"]["mean_positive_f1"],
                "dev_macro_pragmatic_f1": dev_rep["pragmatic_dev_threshold"]["macro_pragmatic_f1"],
                "dev_polarity_macro_f1": (
                    dev_rep["polarity"]["overall"]["macro_f1"] if "polarity" in dev_rep else None
                ),
            }
            history.append(ep_entry)
            print(
                f"[epoch {epoch:02d}/{self.cfg.max_epochs}] "
                f"{epoch_sec:5.1f}s | loss={avg_losses.get('loss_total', 0.0):.4f} | "
                f"dev_pr_auc={ep_entry['dev_mean_pr_auc'] or 0.0:.4f} | "
                f"dev_pos_f1={ep_entry['dev_mean_positive_f1'] or 0.0:.4f} | "
                f"dev_pol_f1={ep_entry['dev_polarity_macro_f1'] or 0.0:.4f} | "
                f"sel={val_score:.4f}",
                flush=True,
            )

            if val_score > best_score + 1e-7:
                best_score = val_score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.cfg.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_epoch": best_epoch,
            "best_selection_score": float(best_score),
            "total_train_seconds": round(time.perf_counter() - t0_all, 2),
            "history": history,
        }

    def calibrate_and_evaluate(
        self,
        train_records: Sequence[dict[str, Any]],
        dev_dataset: Any,
        dev_records: Sequence[dict[str, Any]],
        *,
        target_dataset: Any | None = None,
        target_records: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Fit dev calibration (2-param Platt + polarity temp + fine 0.01 thresholds) and evaluate.

        Logs BOTH raw uncalibrated dev metrics (`dev_report_raw`) AND strictly out-of-fold
        5-fold calibrated dev metrics (`dev_report_oof_calibrated`) for EVERY condition so
        C3 calibration comparisons on P1 (v1/dev) are 100% fair and zero-optimism, while
        freezing full-dev Platt params for strictly out-of-sample P2 target_dev + EM shift.
        """
        y_train_prag, _ = _extract_gold_arrays(train_records)
        train_priors = [float(np.mean(y_train_prag[:, j])) for j in range(len(PRAG_HEADS))]

        y_dev_prag, y_dev_pol = _extract_gold_arrays(dev_records)
        dev_priors = [float(np.mean(y_dev_prag[:, j])) for j in range(len(PRAG_HEADS))]
        dev_logits = self.predict_logits(dev_dataset)

        # Always compute raw probabilities & raw dev report for apples-to-apples comparison
        dev_prag_probs_raw = sigmoid_np(dev_logits["prag_logits"])
        dev_pol_probs_raw = (
            softmax_np(dev_logits["polarity_logits"], axis=-1)
            if "polarity_logits" in dev_logits
            else None
        )
        dev_thresholds_raw, dev_best_f1s_raw = tune_binary_thresholds(
            dev_prag_probs_raw,
            y_dev_prag,
            grid_min=self.cfg.threshold_grid_min,
            grid_max=self.cfg.threshold_grid_max,
            step=self.cfg.threshold_grid_step,
            objective=self.cfg.threshold_objective,
        )
        dev_report_raw = compute_full_eval_report(
            dev_records,
            dev_prag_probs_raw,
            dev_thresholds_raw,
            pol_probs=dev_pol_probs_raw,
            active_heads=self.active_heads,
        )

        # Always fit 2-param Platt scaling (slope a > 0 + bias b) and 5-fold OOF Platt on dev
        prag_platt = fit_binary_platt(dev_logits["prag_logits"], y_dev_prag)
        dev_prag_probs_oof = oof_binary_platt_probs(dev_logits["prag_logits"], y_dev_prag, n_splits=5, seed=self.cfg.seed)
        if "polarity_logits" in dev_logits:
            pol_temp = fit_multiclass_temperature(dev_logits["polarity_logits"], y_dev_pol)
            dev_pol_probs_oof = oof_multiclass_temperature_probs(
                dev_logits["polarity_logits"], y_dev_pol, n_splits=5, seed=self.cfg.seed
            )
        else:
            pol_temp = 1.0
            dev_pol_probs_oof = None

        dev_thresholds_oof, dev_best_f1s_oof = tune_binary_thresholds(
            dev_prag_probs_oof,
            y_dev_prag,
            grid_min=self.cfg.threshold_grid_min,
            grid_max=self.cfg.threshold_grid_max,
            step=self.cfg.threshold_grid_step,
            objective=self.cfg.threshold_objective,
        )
        dev_report_oof_calibrated = compute_full_eval_report(
            dev_records,
            dev_prag_probs_oof,
            dev_thresholds_oof,
            pol_probs=dev_pol_probs_oof,
            active_heads=self.active_heads,
        )

        # Primary probabilities/thresholds used for downstream out-of-sample evaluation
        if self.cfg.use_temperature_scaling:
            dev_prag_probs = apply_binary_platt(dev_logits["prag_logits"], prag_platt)
            dev_pol_probs = (
                apply_multiclass_temperature(dev_logits["polarity_logits"], pol_temp)
                if "polarity_logits" in dev_logits
                else None
            )
            dev_thresholds, dev_best_f1s = tune_binary_thresholds(
                dev_prag_probs,
                y_dev_prag,
                grid_min=self.cfg.threshold_grid_min,
                grid_max=self.cfg.threshold_grid_max,
                step=self.cfg.threshold_grid_step,
                objective=self.cfg.threshold_objective,
            )
            # Use OOF calibrated report as primary dev_report to prevent any in-sample calibration optimism!
            dev_report = dev_report_oof_calibrated
            # Exact calibrated source prior (equals dev_priors by Platt NLL first-order optimality!)
            source_cal_priors = [float(np.mean(dev_prag_probs[:, j])) for j in range(len(PRAG_HEADS))]
        else:
            dev_prag_probs = dev_prag_probs_raw
            dev_pol_probs = dev_pol_probs_raw
            dev_thresholds = dev_thresholds_raw
            dev_best_f1s = dev_best_f1s_raw
            dev_report = dev_report_raw
            source_cal_priors = [float(np.mean(dev_prag_probs_raw[:, j])) for j in range(len(PRAG_HEADS))]

        calibration: dict[str, Any] = {
            "train_priors": train_priors,
            "dev_priors": dev_priors,
            "source_cal_priors": source_cal_priors,
            "use_platt_calibration": bool(self.cfg.use_temperature_scaling),
            "prag_platt_params": prag_platt,
            "prag_temperatures": [float(1.0 / p["a"]) for p in prag_platt],
            "polarity_temperature": pol_temp,
            "dev_thresholds_fine_0_01": dev_thresholds,
            "dev_thresholds_raw_0_01": dev_thresholds_raw,
            "dev_thresholds_oof_0_01": dev_thresholds_oof,
            "dev_tuned_head_f1s": dev_best_f1s,
            "dev_tuned_head_f1s_raw": dev_best_f1s_raw,
            "dev_tuned_head_f1s_oof": dev_best_f1s_oof,
        }

        result: dict[str, Any] = {
            "calibration": calibration,
            "dev_report": dev_report,
            "dev_report_raw": dev_report_raw,
            "dev_report_oof_calibrated": dev_report_oof_calibrated,
            "dev_predictions": _format_prediction_rows(
                dev_records,
                dev_prag_probs_oof if self.cfg.use_temperature_scaling else dev_prag_probs_raw,
                dev_pol_probs_oof if self.cfg.use_temperature_scaling else dev_pol_probs_raw,
                dev_logits,
            ),
        }

        if target_dataset is not None and target_records is not None:
            tgt_logits = self.predict_logits(target_dataset)
            if self.cfg.use_temperature_scaling:
                tgt_prag_probs = apply_binary_platt(tgt_logits["prag_logits"], prag_platt)
                tgt_pol_probs = (
                    apply_multiclass_temperature(tgt_logits["polarity_logits"], pol_temp)
                    if "polarity_logits" in tgt_logits
                    else None
                )
            else:
                tgt_prag_probs = sigmoid_np(tgt_logits["prag_logits"])
                tgt_pol_probs = (
                    softmax_np(tgt_logits["polarity_logits"], axis=-1)
                    if "polarity_logits" in tgt_logits
                    else None
                )

            tgt_prag_probs_em: np.ndarray | None = None
            em_estimated_priors: list[float] | None = None
            if self.cfg.use_em_prior_shift:
                # Always run EM on Platt-calibrated target probabilities using exact calibrated source prior!
                tgt_platt_for_em = apply_binary_platt(tgt_logits["prag_logits"], prag_platt)
                platt_src_priors = [
                    float(np.mean(apply_binary_platt(dev_logits["prag_logits"], prag_platt)[:, j]))
                    for j in range(len(PRAG_HEADS))
                ]
                tgt_prag_probs_em = np.zeros_like(tgt_platt_for_em)
                em_estimated_priors = []
                for j in range(len(PRAG_HEADS)):
                    adj_p, est_pi, _ = em_prior_shift_binary(tgt_platt_for_em[:, j], platt_src_priors[j])
                    tgt_prag_probs_em[:, j] = adj_p
                    em_estimated_priors.append(float(est_pi))
                calibration["target_em_estimated_priors"] = em_estimated_priors

            tgt_report = compute_full_eval_report(
                target_records,
                tgt_prag_probs,
                dev_thresholds,
                pol_probs=tgt_pol_probs,
                prag_probs_prior_cal=tgt_prag_probs_em,
                thresholds_prior_cal=dev_thresholds,
                active_heads=self.active_heads,
            )
            result["target_dev_report"] = tgt_report
            result["target_dev_predictions"] = _format_prediction_rows(
                target_records,
                tgt_prag_probs,
                tgt_pol_probs,
                tgt_logits,
                prag_probs_prior_cal=tgt_prag_probs_em,
            )

        return result


def _format_prediction_rows(
    records: Sequence[dict[str, Any]],
    prag_probs: np.ndarray,
    pol_probs: np.ndarray | None,
    raw_logits: dict[str, np.ndarray],
    prag_probs_prior_cal: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        p_prag_row = [float(prag_probs[i, j]) for j in range(len(PRAG_HEADS))]
        probs_compat: list[Any] = [[v] for v in p_prag_row]
        if pol_probs is not None:
            probs_compat.append([float(x) for x in pol_probs[i]])
        row: dict[str, Any] = {
            "example_id": str(rec["example_id"]),
            "dataset": str(rec.get("dataset") or rec.get("source") or "unknown"),
            "probabilities": probs_compat,
            "pragmatic_probs": {h: p_prag_row[j] for j, h in enumerate(PRAG_HEADS)},
            "pragmatic_logits": [float(x) for x in raw_logits["prag_logits"][i]],
        }
        if pol_probs is not None:
            row["polarity_probs"] = [float(x) for x in pol_probs[i]]
            row["polarity_logits"] = [float(x) for x in raw_logits["polarity_logits"][i]]
        if prag_probs_prior_cal is not None:
            row["pragmatic_probs_prior_cal"] = {
                h: float(prag_probs_prior_cal[i, j]) for j, h in enumerate(PRAG_HEADS)
            }
        rows.append(row)
    return rows
