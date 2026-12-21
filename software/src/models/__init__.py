"""Model architectures, losses, calibration, and baselines for PragSplit."""
from .baselines import TfidfBaselineConfig, TfidfLogisticBaseline, build_condition_config
from .calibration import (
    apply_binary_platt,
    apply_binary_prior_adjustment_logits,
    apply_binary_prior_adjustment_probs,
    apply_binary_temperatures,
    apply_multiclass_temperature,
    em_prior_shift_binary,
    em_prior_shift_multiclass,
    fit_binary_platt,
    fit_binary_temperatures,
    fit_multiclass_temperature,
    oof_binary_platt_probs,
    oof_multiclass_temperature_probs,
    tune_binary_thresholds,
)
from .losses import (
    AsymmetricLoss,
    MaskedSurfacePolarityLoss,
    MaskedTokenCueLoss,
    PragSplitLoss,
    SqrtPosWeightBCELoss,
    compute_sqrt_pos_weights,
)
from .pragsplit import PragSplitConfig, PragSplitModel

__all__ = [
    "AsymmetricLoss",
    "MaskedSurfacePolarityLoss",
    "MaskedTokenCueLoss",
    "PragSplitConfig",
    "PragSplitLoss",
    "PragSplitModel",
    "SqrtPosWeightBCELoss",
    "TfidfBaselineConfig",
    "TfidfLogisticBaseline",
    "apply_binary_prior_adjustment_logits",
    "apply_binary_prior_adjustment_probs",
    "apply_binary_temperatures",
    "apply_multiclass_temperature",
    "build_condition_config",
    "compute_sqrt_pos_weights",
    "em_prior_shift_binary",
    "em_prior_shift_multiclass",
    "fit_binary_temperatures",
    "fit_multiclass_temperature",
    "tune_binary_thresholds",
]
