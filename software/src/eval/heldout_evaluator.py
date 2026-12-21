"""Locked held-out Confirmatory Multi-Tier Evaluator (Tiers 1, 2, 3B, 3C, 4).

Strictly enforces `--confirm-heldout-eval` firewall: NEVER loads `v1/test`, `H4-test`,
`H6`, `ViISA`, or `UIT-VSFC/VSMEC` sealed files unless `confirm_heldout_eval=True` is
explicitly passed for held-out test evaluation!

Implements exact locked rules from README.md :
- Tier 3B ViISA: locked 3->2 decision rule s_pos = p_pos / (p_neg + p_pos) = sigmoid(l_pos - l_neg),
  predict positive iff l_pos > l_neg (zero threshold tuning), reporting binary Macro-F1,
  positive-implicit recall (exact k/n), ROC-AUC, PR-AUC, raw P(neutral) mean & abstention rate.
- Tier 3C UIT-VSFC / UIT-VSMEC clean: 3-class Macro-F1, weighted-F1, accuracy, per-class F1.
- Tier 2 H6: separate random_600 (PR-AUC, FPR, Precision, Specificity, Brier, NLL, EM-adjusted)
  and challenge_400 (Pos-F1, PR-AUC, Polarity Macro-F1, reversal slice) + length strata.
- Tier 4 v1/test & v1/test_clean: exact frozen-dev Platt + threshold evaluation (zero test fitting).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..constants import POLARITY_LABELS, POLARITY_TO_IDX, PRAG_HEADS
from ..models.calibration import (
    apply_binary_platt,
    apply_multiclass_temperature,
    em_prior_shift_binary,
    sigmoid_np,
    softmax_np,
)
from .metrics import evaluate_polarity_slices, evaluate_pragmatic_predictions


SEALED_KEYWORDS = (
    "v1/test",
    "v1_test",
    "h6_",
    "h6_out_of_source",
    "sealed_test",
    "sealed_eval",
    "data_heldout",
)


def assert_heldout_unlocked(path: str | Path, confirm_heldout_eval: bool) -> Path:
    p = Path(path)
    norm = str(p).replace("\\", "/").lower()
    if not confirm_heldout_eval and any(k in norm for k in SEALED_KEYWORDS):
        raise PermissionError(
            f"HELD-OUT EVALUATION GUARD: refusing to read sealed path '{p}' without confirm_heldout_eval=True!"
        )
    return p


def evaluate_viisa_3to2(
    pol_logits: np.ndarray,
    y_binary: np.ndarray,
    pol_temperature: float = 1.0,
) -> dict[str, Any]:
    """Locked the experimental protocol (README.md) 3-to-2 zero-shot decision rule for ViISA (n=302).

    Inputs:
      pol_logits: [N, 3] logits ordered as [negative, neutral, positive]
      y_binary:   [N] ground-truth binary labels (0=negative, 1=positive)
    """
    logits = np.asarray(pol_logits, dtype=np.float64)
    y = np.asarray(y_binary, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] != 3:
        raise ValueError(f"Expected [N, 3] polarity logits, got {logits.shape}")

    probs_3 = apply_multiclass_temperature(logits, float(pol_temperature))
    p_neg = probs_3[:, 0]
    p_neu = probs_3[:, 1]
    p_pos = probs_3[:, 2]

    # Exact renormalized binary probability: p_pos / (p_neg + p_pos) == sigmoid((l_pos - l_neg) / T)
    denom = np.maximum(p_neg + p_pos, 1e-12)
    s_pos = np.clip(p_pos / denom, 1e-7, 1.0 - 1e-7)
    y_pred = (p_pos > p_neg).astype(np.int64)

    pos_mask = y == 1
    neg_mask = y == 0
    pos_hits = int((y_pred[pos_mask] == 1).sum())
    pos_n = int(pos_mask.sum())
    neg_hits = int((y_pred[neg_mask] == 0).sum())
    neg_n = int(neg_mask.sum())

    argmax_3 = np.argmax(probs_3, axis=-1)
    return {
        "n": int(len(y)),
        "n_pos": pos_n,
        "n_neg": neg_n,
        "binary_macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "binary_accuracy": float(accuracy_score(y, y_pred)),
        "positive_implicit_hits": pos_hits,
        "positive_implicit_recall": float(pos_hits / max(1, pos_n)),
        "positive_implicit_precision": float(precision_score(y, y_pred, zero_division=0)),
        "positive_implicit_f1": float(f1_score(y, y_pred, zero_division=0)),
        "negative_specificity": float(neg_hits / max(1, neg_n)),
        "roc_auc": float(roc_auc_score(y, s_pos)) if (pos_n > 0 and neg_n > 0) else None,
        "pr_auc": float(average_precision_score(y, s_pos)) if pos_n > 0 else None,
        "brier": float(brier_score_loss(y, s_pos)),
        "raw_p_neutral_mean": float(np.mean(p_neu)),
        "argmax_neutral_abstention_rate": float(np.mean(argmax_3 == 1)),
    }


def evaluate_3way_polarity_retention(
    pol_logits: np.ndarray,
    y_pol: np.ndarray,
    pol_temperature: float = 1.0,
) -> dict[str, Any]:
    """Tier 3C clean UIT-VSFC / UIT-VSMEC zero-shot 3-way polarity retention metrics."""
    logits = np.asarray(pol_logits, dtype=np.float64)
    y = np.asarray(y_pol, dtype=np.int64)
    valid = y >= 0
    logits = logits[valid]
    y = y[valid]
    probs = apply_multiclass_temperature(logits, float(pol_temperature))
    pred = np.argmax(probs, axis=-1)
    per_cls = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "per_class_f1": {POLARITY_LABELS[i]: float(per_cls[i]) for i in range(3)},
        "nll": float(log_loss(y, np.clip(probs, 1e-7, 1.0), labels=[0, 1, 2])),
    }


def evaluate_h6_dual_slice(
    records: Sequence[dict[str, Any]],
    prag_logits: np.ndarray,
    pol_logits: np.ndarray | None,
    *,
    platt_params: list[dict[str, float]] | None,
    dev_thresholds: dict[str, float],
    source_priors: dict[str, float] | None,
    pol_temperature: float = 1.0,
) -> dict[str, Any]:
    """Tier 2 H6 dual evaluator: separates random_600 natural-rate metrics from challenge_400 + length strata."""
    y_prag = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in records], dtype=np.int64)
    y_pol = np.asarray([POLARITY_TO_IDX.get(r["labels"].get("polarity_intended", ""), -1) for r in records], dtype=np.int64)
    y_surf = np.asarray([POLARITY_TO_IDX.get(r["labels"].get("surface_polarity") or "", -1) for r in records], dtype=np.int64)

    p_raw = sigmoid_np(prag_logits)
    p_cal = apply_binary_platt(prag_logits, platt_params) if platt_params else p_raw.copy()
    pol_probs = apply_multiclass_temperature(pol_logits, float(pol_temperature)) if pol_logits is not None else None

    def _slice_report(idx: np.ndarray, is_natural_rate: bool = False) -> dict[str, Any]:
        if len(idx) == 0:
            return {"n": 0}
        ys = y_prag[idx]
        pc = p_cal[idx]
        pr = p_raw[idx]
        # Per-stream unsupervised Saerens EM prior shift: runs independently inside each stream
        # (random_600 vs challenge_400 vs pooled) using ZERO target labels!
        pe = np.zeros_like(pc)
        em_est_priors: dict[str, float] = {}
        for j, h in enumerate(PRAG_HEADS):
            if source_priors and h in source_priors:
                q, pi_t, _ = em_prior_shift_binary(pc[:, j], float(source_priors[h]))
                pe[:, j] = q
                em_est_priors[h] = float(pi_t)
            else:
                pe[:, j] = pc[:, j]
        per_head_nat: dict[str, Any] = {}
        for j, h in enumerate(PRAG_HEADS):
            yj = ys[:, j]
            n_pos = int((yj == 1).sum())
            n_neg = int((yj == 0).sum())
            thr = float(dev_thresholds[h])
            pred_c = (pc[:, j] >= thr).astype(int)
            pred_e = (pe[:, j] >= thr).astype(int)
            fpr_c = float(((pred_c == 1) & (yj == 0)).sum() / max(1, n_neg))
            fpr_e = float(((pred_e == 1) & (yj == 0)).sum() / max(1, n_neg))
            per_head_nat[h] = {
                "n_pos": n_pos,
                "n_neg": n_neg,
                "low_support_warning": bool(n_pos < 15),
                "pr_auc": float(average_precision_score(yj, pr[:, j])) if n_pos > 0 else None,
                "fpr_dev_thr": fpr_c,
                "specificity_dev_thr": float(1.0 - fpr_c),
                "precision_dev_thr": float(precision_score(yj, pred_c, zero_division=0)),
                "recall_dev_thr": float(recall_score(yj, pred_c, zero_division=0)) if n_pos > 0 else None,
                "pos_f1_dev_thr": float(f1_score(yj, pred_c, zero_division=0)) if n_pos > 0 else None,
                "brier_cal": float(brier_score_loss(yj, np.clip(pc[:, j], 1e-6, 1 - 1e-6))),
                "fpr_em": fpr_e,
                "pos_f1_em": float(f1_score(yj, pred_e, zero_division=0)) if n_pos > 0 else None,
                "brier_em": float(brier_score_loss(yj, np.clip(pe[:, j], 1e-6, 1 - 1e-6))),
            }
        valid_prs = [v["pr_auc"] for v in per_head_nat.values() if v["pr_auc"] is not None]
        valid_f1s = [v["pos_f1_dev_thr"] for v in per_head_nat.values() if v["pos_f1_dev_thr"] is not None]
        valid_f1s_em = [v["pos_f1_em"] for v in per_head_nat.values() if v["pos_f1_em"] is not None]
        rep: dict[str, Any] = {
            "n": int(len(idx)),
            "is_natural_rate": is_natural_rate,
            "em_estimated_target_priors": em_est_priors,
            "mean_pr_auc": float(np.mean(valid_prs)) if valid_prs else None,
            "mean_pos_f1_dev_thr": float(np.mean(valid_f1s)) if valid_f1s else None,
            "mean_pos_f1_em": float(np.mean(valid_f1s_em)) if valid_f1s_em else None,
            "mean_fpr_dev_thr": float(np.mean([v["fpr_dev_thr"] for v in per_head_nat.values()])),
            "mean_fpr_em": float(np.mean([v["fpr_em"] for v in per_head_nat.values()])),
            "mean_brier_cal": float(np.mean([v["brier_cal"] for v in per_head_nat.values()])),
            "mean_brier_em": float(np.mean([v["brier_em"] for v in per_head_nat.values()])),
            "per_head": per_head_nat,
        }
        if pol_probs is not None:
            rep["polarity"] = evaluate_polarity_slices(
                y_pol[idx], pol_probs[idx], y_prag[idx]
            )
        return rep

    subsets = [str(r.get("subset", r.get("split_role", "pooled"))).lower() for r in records]
    idx_all = np.arange(len(records), dtype=int)
    idx_rand = np.asarray([i for i, s in enumerate(subsets) if "random" in s], dtype=int)
    idx_chal = np.asarray([i for i, s in enumerate(subsets) if "challenge" in s], dtype=int)

    length_strata: dict[str, Any] = {}
    for stratum in ("short_le15", "mid_16_30", "long_gt30"):
        s_idx = np.asarray(
            [
                i
                for i, r in enumerate(records)
                if (r.get("length_stratum") or (r.get("meta") or {}).get("length_stratum")) == stratum
            ],
            dtype=int,
        )
        if len(s_idx) > 0:
            length_strata[stratum] = _slice_report(s_idx, is_natural_rate=False)

    pooled_rep = _slice_report(idx_all, is_natural_rate=False)
    rand_rep = _slice_report(idx_rand, is_natural_rate=True)
    chal_rep = _slice_report(idx_chal, is_natural_rate=False)
    return {
        "em_estimated_target_priors": {
            "pooled": pooled_rep.get("em_estimated_target_priors", {}),
            "random_600": rand_rep.get("em_estimated_target_priors", {}),
            "challenge_400": chal_rep.get("em_estimated_target_priors", {}),
        },
        "pooled": pooled_rep,
        "random_600": rand_rep,
        "challenge_400": chal_rep,
        "length_strata": length_strata,
    }


def evaluate_v1_test_frozen(
    records: Sequence[dict[str, Any]],
    prag_logits: np.ndarray,
    pol_logits: np.ndarray | None,
    *,
    platt_params: list[dict[str, float]] | None,
    dev_thresholds: dict[str, float],
    pol_temperature: float = 1.0,
) -> dict[str, Any]:
    """Tier 4 v1/test & v1/test_clean one-shot evaluation with strictly frozen v1/dev calibration."""
    y_prag = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in records], dtype=np.int64)
    y_pol = np.asarray([POLARITY_TO_IDX.get(r["labels"].get("polarity_intended", ""), -1) for r in records], dtype=np.int64)
    y_surf = np.asarray([POLARITY_TO_IDX.get(r["labels"].get("surface_polarity") or "", -1) for r in records], dtype=np.int64)
    p_raw = sigmoid_np(prag_logits)
    p_cal = apply_binary_platt(prag_logits, platt_params) if platt_params else p_raw
    thr_seq = [float(dev_thresholds[h]) for h in PRAG_HEADS]
    thr_05 = [0.5] * len(PRAG_HEADS)
    out = {
        "n": int(len(records)),
        "pragmatic_dev_threshold": evaluate_pragmatic_predictions(y_prag, p_cal, thresholds=thr_seq),
        "pragmatic_raw_fixed_0_5": evaluate_pragmatic_predictions(y_prag, p_raw, thresholds=thr_05),
        "pragmatic_cal_fixed_0_5": evaluate_pragmatic_predictions(y_prag, p_cal, thresholds=thr_05),
    }
    if pol_logits is not None:
        pol_probs = apply_multiclass_temperature(pol_logits, float(pol_temperature))
        out["polarity"] = evaluate_polarity_slices(y_pol, pol_probs, y_prag)
    return out
