"""Evaluation metrics, calibration diagnostics, paired bootstrap, and evaluation checks."""
from .bootstrap import (
    holm_bonferroni,
    paired_bootstrap_metric,
    paired_hierarchical_bootstrap,
)
from .metrics import (
    binary_brier,
    binary_classwise_ece,
    binary_nll,
    compute_full_eval_report,
    evaluate_polarity_slices,
    evaluate_pragmatic_predictions,
    multiclass_brier,
    multiclass_classwise_ece,
    multiclass_nll,
    top_label_ece,
)

__all__ = [
    "binary_brier",
    "binary_classwise_ece",
    "binary_nll",
    "compute_full_eval_report",
    "evaluate_polarity_slices",
    "evaluate_pragmatic_predictions",
    "holm_bonferroni",
    "multiclass_brier",
    "multiclass_classwise_ece",
    "multiclass_nll",
    "paired_bootstrap_metric",
    "paired_hierarchical_bootstrap",
    "top_label_ece",
]
