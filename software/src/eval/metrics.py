"""Exact evaluation metrics for PragSplit (README.md §5.1).

Implements:
- Per-head & Mean PR-AUC (Average Precision), Evaluative-4 & Lexical-2 PR-AUC
- Per-head & Mean Positive-Class F1 (at fine 0.01-grid dev thresholds, fixed 0.5, and prior-calibrated)
- Baseline Binary Macro-F1, FPR, Specificity, Confusion Matrices
- Polarity Intended Macro-F1 across overall, prag==0, prag>=1, prag>=2, and
  gold_pol!=negative evaluative slice (anti-negativity-shortcut check)
- Sarcastic vs. Literal neg->pos Surface-Polarity Trap rates
- Classwise / positive-class ECE (Kull et al., 2019), Brier score, NLL, and top-label ECE
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from ..constants import (
    EVAL_HEADS,
    EVAL_INDICES,
    LEXICAL_HEADS,
    LEXICAL_INDICES,
    POLARITY_LABELS,
    POLARITY_TO_IDX,
    PRAG_HEADS,
)


def binary_classwise_ece(probs_pos: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Positive-class calibration error: bins p(y=1|x) directly in [0, 1].

    Unlike baseline top-label ECE (max(p, 1-p)), this accurately measures calibration
    on rare 5-10% pragmatic positive classes.
    """
    p = np.clip(np.asarray(probs_pos, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    n = len(y)
    if n == 0:
        return 0.0
    bins = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def top_label_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Standard top-label (confidence) ECE across multiclass probabilities [N, K]."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    if n == 0:
        return 0.0
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def multiclass_classwise_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Classwise ECE (Kull et al., 2019): mean positive-class ECE over all K classes."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    k = p.shape[1]
    return float(np.mean([binary_classwise_ece(p[:, c], (y == c).astype(np.float64), n_bins=n_bins) for c in range(k)]))


def binary_brier(probs_pos: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(np.asarray(probs_pos, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def binary_nll(probs_pos: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs_pos, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    onehot = np.eye(p.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def multiclass_nll(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    picked = np.clip(p[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(picked)))


def evaluate_binary_head(
    y_true: np.ndarray,
    probs_pos: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute exact threshold-free, operating-point, and calibration metrics for one head."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs_pos, dtype=np.float64)
    pred = (p >= float(threshold)).astype(np.int64)

    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    neg_total = tn + fp
    fpr = (fp / neg_total) if neg_total > 0 else 0.0
    specificity = (tn / neg_total) if neg_total > 0 else 1.0

    pos_sup = int(sup[1])
    pr_auc = float(average_precision_score(y, p)) if pos_sup > 0 else None

    probs2 = np.stack([1.0 - p, p], axis=1)
    return {
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "positive_f1": float(f1[1]),
        "positive_precision": float(prec[1]),
        "positive_recall": float(rec[1]),
        "positive_support": pos_sup,
        "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
        "fpr": float(fpr),
        "specificity": float(specificity),
        "classwise_ece": binary_classwise_ece(p, y),
        "top_label_ece": top_label_ece(probs2, y),
        "brier": binary_brier(p, y),
        "nll": binary_nll(p, y),
        "confusion": cm.tolist(),
    }


def _safe_mean(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def evaluate_pragmatic_predictions(
    y_prag: np.ndarray,
    prag_probs: np.ndarray,
    thresholds: Sequence[float],
    active_heads: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate all 6 (or subset of) pragmatic heads at a given threshold vector."""
    y = np.asarray(y_prag, dtype=np.int64)
    p = np.asarray(prag_probs, dtype=np.float64)
    heads = tuple(active_heads) if active_heads is not None else PRAG_HEADS

    per_head: dict[str, dict[str, Any]] = {}
    for head in heads:
        idx = PRAG_HEADS.index(head)
        per_head[head] = evaluate_binary_head(y[:, idx], p[:, idx], threshold=thresholds[idx])

    eval_present = [h for h in EVAL_HEADS if h in per_head]
    lex_present = [h for h in LEXICAL_HEADS if h in per_head]

    return {
        "n": int(len(y)),
        "thresholds": [float(t) for t in thresholds],
        "mean_pr_auc": _safe_mean([per_head[h]["pr_auc"] for h in heads]),
        "eval4_mean_pr_auc": _safe_mean([per_head[h]["pr_auc"] for h in eval_present]),
        "lex2_mean_pr_auc": _safe_mean([per_head[h]["pr_auc"] for h in lex_present]),
        "mean_positive_f1": _safe_mean([per_head[h]["positive_f1"] for h in heads]),
        "eval4_mean_positive_f1": _safe_mean([per_head[h]["positive_f1"] for h in eval_present]),
        "lex2_mean_positive_f1": _safe_mean([per_head[h]["positive_f1"] for h in lex_present]),
        "macro_pragmatic_f1": _safe_mean([per_head[h]["macro_f1"] for h in heads]),
        "mean_fpr": _safe_mean([per_head[h]["fpr"] for h in heads]),
        "mean_classwise_ece": _safe_mean([per_head[h]["classwise_ece"] for h in heads]),
        "mean_top_label_ece": _safe_mean([per_head[h]["top_label_ece"] for h in heads]),
        "mean_brier": _safe_mean([per_head[h]["brier"] for h in heads]),
        "mean_nll": _safe_mean([per_head[h]["nll"] for h in heads]),
        "per_head": per_head,
    }


def _polarity_slice_summary(y_pol: np.ndarray, pol_probs: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    idx = np.where(mask)[0]
    n = int(len(idx))
    if n == 0:
        return {"n": 0, "macro_f1": None, "accuracy": None}
    y = y_pol[idx]
    p = pol_probs[idx]
    pred = p.argmax(axis=1)
    # Use present labels for small slices if needed, plus full 3-class macro_f1 for standard slices
    present = sorted(set(int(v) for v in y))
    return {
        "n": n,
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "macro_f1_present_classes": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "accuracy": float(np.mean(pred == y)),
        "neg_pred_rate": float(np.mean(pred == POLARITY_TO_IDX["negative"])),
        "classwise_ece": multiclass_classwise_ece(p, y),
        "top_label_ece": top_label_ece(p, y),
        "brier": multiclass_brier(p, y),
        "nll": multiclass_nll(p, y),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def evaluate_polarity_slices(
    y_pol: np.ndarray,
    pol_probs: np.ndarray,
    y_prag: np.ndarray,
) -> dict[str, Any]:
    """Evaluate polarity_intended overall + C3 pragmatic & anti-negativity-shortcut slices."""
    y_pol = np.asarray(y_pol, dtype=np.int64)
    pol_probs = np.asarray(pol_probs, dtype=np.float64)
    y_prag = np.asarray(y_prag, dtype=np.int64)

    valid = y_pol >= 0
    prag_count = y_prag.sum(axis=1)
    eval_count = y_prag[:, list(EVAL_INDICES)].sum(axis=1)

    neg_idx = POLARITY_TO_IDX["negative"]
    pos_idx = POLARITY_TO_IDX["positive"]
    sarc_idx = PRAG_HEADS.index("sarcasm")
    pred_pol = pol_probs.argmax(axis=1)

    # Surface-polarity trap: among gold-negative errors, fraction predicting positive
    sarc_neg_err = valid & (y_prag[:, sarc_idx] == 1) & (y_pol == neg_idx) & (pred_pol != neg_idx)
    sarc_neg_to_pos = sarc_neg_err & (pred_pol == pos_idx)
    lit_neg_err = valid & (eval_count == 0) & (y_pol == neg_idx) & (pred_pol != neg_idx)
    lit_neg_to_pos = lit_neg_err & (pred_pol == pos_idx)

    sarc_err_n = int(sarc_neg_err.sum())
    lit_err_n = int(lit_neg_err.sum())

    return {
        "overall": _polarity_slice_summary(y_pol, pol_probs, valid),
        "prag_0": _polarity_slice_summary(y_pol, pol_probs, valid & (prag_count == 0)),
        "prag_ge_1": _polarity_slice_summary(y_pol, pol_probs, valid & (prag_count >= 1)),
        "prag_ge_2": _polarity_slice_summary(y_pol, pol_probs, valid & (prag_count >= 2)),
        "eval_ge_1": _polarity_slice_summary(y_pol, pol_probs, valid & (eval_count >= 1)),
        # C3 anti-negativity-shortcut slice (Trap 1 control!)
        "eval_non_negative": _polarity_slice_summary(
            y_pol, pol_probs, valid & (eval_count >= 1) & (y_pol != neg_idx)
        ),
        "surface_polarity_trap": {
            "sarcasm_neg_errors": sarc_err_n,
            "sarcasm_neg_to_pos_errors": int(sarc_neg_to_pos.sum()),
            "sarcasm_neg_to_pos_rate": (int(sarc_neg_to_pos.sum()) / sarc_err_n) if sarc_err_n > 0 else None,
            "literal_neg_errors": lit_err_n,
            "literal_neg_to_pos_errors": int(lit_neg_to_pos.sum()),
            "literal_neg_to_pos_rate": (int(lit_neg_to_pos.sum()) / lit_err_n) if lit_err_n > 0 else None,
        },
    }


def compute_full_eval_report(
    records: Sequence[dict[str, Any]],
    prag_probs: np.ndarray,
    thresholds_dev: Sequence[float],
    *,
    pol_probs: np.ndarray | None = None,
    prag_probs_prior_cal: np.ndarray | None = None,
    thresholds_prior_cal: Sequence[float] | None = None,
    active_heads: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Produce complete protocol-compliant evaluation report across all operating points & slices."""
    n = len(records)
    y_prag = np.zeros((n, len(PRAG_HEADS)), dtype=np.int64)
    y_pol = np.full((n,), -1, dtype=np.int64)
    sources: list[str] = []

    for i, r in enumerate(records):
        lbls = r["labels"]
        for j, h in enumerate(PRAG_HEADS):
            y_prag[i, j] = int(lbls[h])
        pol_str = lbls.get("polarity_intended")
        if pol_str in POLARITY_TO_IDX:
            y_pol[i] = POLARITY_TO_IDX[pol_str]
        sources.append(str(r.get("dataset") or r.get("source") or "unknown"))

    fixed_t = [0.5] * len(PRAG_HEADS)
    report: dict[str, Any] = {
        "n_rows": n,
        "pragmatic_dev_threshold": evaluate_pragmatic_predictions(
            y_prag, prag_probs, thresholds_dev, active_heads=active_heads
        ),
        "pragmatic_fixed_0_5": evaluate_pragmatic_predictions(
            y_prag, prag_probs, fixed_t, active_heads=active_heads
        ),
    }

    if prag_probs_prior_cal is not None:
        t_prior = thresholds_prior_cal if thresholds_prior_cal is not None else thresholds_dev
        report["pragmatic_prior_calibrated"] = evaluate_pragmatic_predictions(
            y_prag, prag_probs_prior_cal, t_prior, active_heads=active_heads
        )

    if pol_probs is not None:
        report["polarity"] = evaluate_polarity_slices(y_pol, pol_probs, y_prag)

    # Overlap slices (0, 1, 2+) — essential for C2 overlap safety check
    prag_count = y_prag.sum(axis=1)
    overlap_defs = {
        "0": prag_count == 0,
        "1": prag_count == 1,
        "2_plus": prag_count >= 2,
    }
    overlap_slices: dict[str, Any] = {}
    for key, mask in overlap_defs.items():
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        overlap_slices[key] = evaluate_pragmatic_predictions(
            y_prag[idx], prag_probs[idx], thresholds_dev, active_heads=active_heads
        )
    report["overlap_slices"] = overlap_slices

    # Source slices
    by_src: dict[str, list[int]] = defaultdict(list)
    for i, src in enumerate(sources):
        by_src[src].append(i)
    source_slices: dict[str, Any] = {}
    for src, idx_list in sorted(by_src.items()):
        idx = np.asarray(idx_list, dtype=np.int64)
        source_slices[src] = evaluate_pragmatic_predictions(
            y_prag[idx], prag_probs[idx], thresholds_dev, active_heads=active_heads
        )
    report["source_slices"] = source_slices

    return report
