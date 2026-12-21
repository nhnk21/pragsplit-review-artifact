"""Post-hoc calibration, fine-grid thresholding, and unsupervised EM prior shift."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def logit_np(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def fit_binary_platt(
    logits: np.ndarray,
    targets: np.ndarray,
    min_a: float = 0.05,
    max_a: float = 20.0,
) -> list[dict[str, float]]:
    """Fit 2-parameter Platt scaling `sigmoid(a_j * z + b_j)` (a_j > 0) per binary head.

    Essential for ASL and weighted-BCE models whose raw logits carry a systematic
    intercept shift: optimizing both slope `a` and bias `b` on binary NLL guarantees
    `mean(sigmoid(a * z + b)) == empirical_prior`, making both classwise ECE and
    Saerens EM prior-shift adjustment exact.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[:, None]
        targets = targets[:, None]

    params: list[dict[str, float]] = []
    for j in range(logits.shape[1]):
        valid = targets[:, j] >= 0
        z = logits[valid, j]
        y = targets[valid, j]
        if len(y) == 0 or np.all(y == y[0]):
            params.append({"a": 1.0, "b": 0.0})
            continue

        def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            a = float(theta[0])
            b = float(theta[1])
            s = a * z + b
            # Numerically stable binary cross-entropy: log(1 + exp(s)) - y * s
            loss_vec = np.logaddexp(0.0, s) - y * s
            nll = float(np.mean(loss_vec))
            p = sigmoid_np(s)
            diff = (p - y) / float(len(y))
            ga = float(np.dot(diff, z))
            gb = float(np.sum(diff))
            return nll, np.array([ga, gb], dtype=np.float64)

        init_b = float(logit_np(np.mean(y)) - np.mean(z))
        res = minimize(
            nll_and_grad,
            x0=np.array([1.0, init_b], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=[(min_a, max_a), (-20.0, 20.0)],
            options={"ftol": 1e-12, "gtol": 1e-10},
        )
        if res.success or np.isfinite(res.fun):
            params.append({"a": float(res.x[0]), "b": float(res.x[1])})
        else:
            params.append({"a": 1.0, "b": 0.0})
    return params


def apply_binary_platt(
    logits: np.ndarray,
    platt_params: list[dict[str, float]],
) -> np.ndarray:
    """Apply per-head Platt scaling `sigmoid(a_j * z + b_j)` to binary logits."""
    z = np.asarray(logits, dtype=np.float64)
    a = np.asarray([p["a"] for p in platt_params], dtype=np.float64).reshape(1, -1)
    b = np.asarray([p["b"] for p in platt_params], dtype=np.float64).reshape(1, -1)
    return sigmoid_np(a * z + b)


def oof_binary_platt_probs(
    logits: np.ndarray,
    targets: np.ndarray,
    n_splits: int = 5,
    seed: int = 17,
) -> np.ndarray:
    """Out-of-fold 5-fold stratified Platt calibration on dev for strictly fair in-dev ECE/Brier."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    out = np.zeros_like(logits, dtype=np.float64)
    for j in range(logits.shape[1]):
        y = targets[:, j]
        z = logits[:, j : j + 1]
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        k = min(n_splits, n_pos, n_neg)
        if k < 2:
            out[:, j] = sigmoid_np(logits[:, j])
            continue
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed + j)
        for tr_idx, va_idx in skf.split(z, y):
            p_fit = fit_binary_platt(z[tr_idx], y[tr_idx, None])
            out[va_idx, j] = apply_binary_platt(z[va_idx], p_fit)[:, 0]
    return out


def oof_multiclass_temperature_probs(
    logits: np.ndarray,
    targets: np.ndarray,
    n_splits: int = 5,
    seed: int = 17,
) -> np.ndarray:
    """Out-of-fold 5-fold stratified temperature scaling for multiclass polarity on dev."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    valid = targets >= 0
    if not np.any(valid):
        return softmax_np(logits, axis=-1)
    _, counts = np.unique(targets[valid], return_counts=True)
    k = min(n_splits, int(counts.min()))
    if k < 2:
        return softmax_np(logits, axis=-1)
    out = softmax_np(logits, axis=-1)
    valid_idx = np.where(valid)[0]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr_rel, va_rel in skf.split(logits[valid_idx], targets[valid_idx]):
        tr_i = valid_idx[tr_rel]
        va_i = valid_idx[va_rel]
        t_fold = fit_multiclass_temperature(logits[tr_i], targets[tr_i])
        out[va_i] = apply_multiclass_temperature(logits[va_i], t_fold)
    return out


def fit_binary_temperatures(
    logits: np.ndarray,
    targets: np.ndarray,
    min_t: float = 0.1,
    max_t: float = 10.0,
) -> list[float]:
    """Fit per-head scalar temperature T_j > 0 minimizing binary NLL on dev."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[:, None]
        targets = targets[:, None]

    temps: list[float] = []
    for j in range(logits.shape[1]):
        valid = targets[:, j] >= 0
        z = logits[valid, j]
        y = targets[valid, j]
        if len(y) == 0 or np.all(y == y[0]):
            temps.append(1.0)
            continue

        def nll(t: float) -> float:
            p = np.clip(sigmoid_np(z / t), 1e-12, 1.0 - 1e-12)
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize_scalar(nll, bounds=(min_t, max_t), method="bounded")
        temps.append(float(res.x) if res.success else 1.0)
    return temps


def fit_multiclass_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    min_t: float = 0.1,
    max_t: float = 10.0,
) -> float:
    """Fit scalar temperature T > 0 minimizing multiclass NLL on dev."""
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    valid = targets >= 0
    z = logits[valid]
    y = targets[valid]
    if len(y) == 0:
        return 1.0

    idx = np.arange(len(y))

    def nll(t: float) -> float:
        probs = np.clip(softmax_np(z / t, axis=-1), 1e-12, 1.0)
        return float(-np.mean(np.log(probs[idx, y])))

    res = minimize_scalar(nll, bounds=(min_t, max_t), method="bounded")
    return float(res.x) if res.success else 1.0


def apply_binary_temperatures(logits: np.ndarray, temperatures: list[float]) -> np.ndarray:
    """Apply per-head temperatures to binary logits and return calibrated probabilities."""
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(temperatures, dtype=np.float64).reshape(1, -1)
    return sigmoid_np(z / t)


def apply_multiclass_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature to multiclass logits and return calibrated probabilities."""
    return softmax_np(np.asarray(logits, dtype=np.float64) / float(temperature), axis=-1)


def tune_binary_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    grid_min: float = 0.05,
    grid_max: float = 0.95,
    step: float = 0.01,
    objective: str = "positive_f1",
) -> tuple[list[float], list[float]]:
    """Fine-grid per-head threshold selection on dev (default 0.01 step on [0.05, 0.95]).

    Tie-breaking: closest to 0.5, then smaller threshold (reproducible & deterministic).
    """
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if probs.ndim == 1:
        probs = probs[:, None]
        targets = targets[:, None]

    n_steps = int(round((grid_max - grid_min) / step)) + 1
    grid = [round(grid_min + k * step, 6) for k in range(n_steps)]

    thresholds: list[float] = []
    best_scores: list[float] = []

    for j in range(probs.shape[1]):
        valid = targets[:, j] >= 0
        p = probs[valid, j]
        y = targets[valid, j]
        if len(y) == 0 or int(y.sum()) == 0:
            thresholds.append(0.5)
            best_scores.append(0.0)
            continue

        best_tau = 0.5
        best_val = -1.0
        for tau in grid:
            pred = (p >= tau).astype(np.int64)
            if objective == "positive_f1":
                tp = int(((pred == 1) & (y == 1)).sum())
                fp = int(((pred == 1) & (y == 0)).sum())
                fn = int(((pred == 0) & (y == 1)).sum())
                denom = 2 * tp + fp + fn
                score = (2.0 * tp / denom) if denom > 0 else 0.0
            elif objective == "macro_f1":
                score = float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0))
            else:
                raise ValueError(f"Unsupported threshold objective: {objective}")

            if (
                score > best_val + 1e-12
                or (
                    abs(score - best_val) <= 1e-12
                    and (
                        abs(tau - 0.5) < abs(best_tau - 0.5) - 1e-12
                        or (abs(abs(tau - 0.5) - abs(best_tau - 0.5)) <= 1e-12 and tau < best_tau)
                    )
                )
            ):
                best_val = score
                best_tau = tau

        thresholds.append(float(best_tau))
        best_scores.append(float(best_val))

    return thresholds, best_scores


def apply_binary_prior_adjustment_probs(
    probs: np.ndarray,
    train_prior: float,
    target_prior: float,
    eps: float = 1e-7,
) -> np.ndarray:
    """Exact Bayes prior-shift adjustment on calibrated binary probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    pi_s = float(np.clip(train_prior, eps, 1.0 - eps))
    pi_t = float(np.clip(target_prior, eps, 1.0 - eps))
    num = (pi_t / pi_s) * p
    den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p)
    return np.clip(num / np.maximum(den, eps), eps, 1.0 - eps)


def apply_binary_prior_adjustment_logits(
    logits: np.ndarray,
    train_prior: float,
    target_prior: float,
    eps: float = 1e-7,
) -> np.ndarray:
    """Exact Bayes prior-shift adjustment in logit space."""
    z = np.asarray(logits, dtype=np.float64)
    pi_s = float(np.clip(train_prior, eps, 1.0 - eps))
    pi_t = float(np.clip(target_prior, eps, 1.0 - eps))
    shift = np.log(pi_t / pi_s) - np.log((1.0 - pi_t) / (1.0 - pi_s))
    return z + shift


def em_prior_shift_binary(
    probs_target: np.ndarray,
    train_prior: float,
    max_iter: int = 200,
    tol: float = 1e-7,
    eps: float = 1e-6,
) -> tuple[np.ndarray, float, int]:
    """Unsupervised Saerens et al. (2002) EM prior estimation & posterior adjustment.

    Uses ZERO target labels — operates strictly on unlabeled target probabilities.
    """
    p = np.clip(np.asarray(probs_target, dtype=np.float64), eps, 1.0 - eps)
    pi_s = float(np.clip(train_prior, eps, 1.0 - eps))
    pi_t = float(np.clip(np.mean(p), eps, 1.0 - eps))

    q = p.copy()
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        q = apply_binary_prior_adjustment_probs(p, pi_s, pi_t, eps=eps)
        new_pi_t = float(np.clip(np.mean(q), eps, 1.0 - eps))
        if abs(new_pi_t - pi_t) < tol:
            pi_t = new_pi_t
            q = apply_binary_prior_adjustment_probs(p, pi_s, pi_t, eps=eps)
            break
        pi_t = new_pi_t

    return q, pi_t, iters


def em_prior_shift_multiclass(
    probs_target: np.ndarray,
    train_priors: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Unsupervised K-class Saerens et al. (2002) EM prior shift adjustment."""
    p = np.clip(np.asarray(probs_target, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)

    pi_s = np.clip(np.asarray(train_priors, dtype=np.float64), eps, 1.0)
    pi_s = pi_s / np.sum(pi_s)

    pi_t = np.clip(np.mean(p, axis=0), eps, 1.0)
    pi_t = pi_t / np.sum(pi_t)

    q = p.copy()
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        ratio = pi_t / pi_s
        unnorm = p * ratio[None, :]
        q = unnorm / np.maximum(np.sum(unnorm, axis=1, keepdims=True), eps)
        new_pi_t = np.clip(np.mean(q, axis=0), eps, 1.0)
        new_pi_t = new_pi_t / np.sum(new_pi_t)
        if float(np.max(np.abs(new_pi_t - pi_t))) < tol:
            pi_t = new_pi_t
            break
        pi_t = new_pi_t

    ratio = pi_t / pi_s
    unnorm = p * ratio[None, :]
    q = unnorm / np.maximum(np.sum(unnorm, axis=1, keepdims=True), eps)
    return q, pi_t, iters
