"""Fast 10,000-resample paired & hierarchical bootstrap + Holm-Bonferroni correction."""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def _weighted_average_precision_batch(
    y: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Exact vectorized Average Precision over B bootstrap weight vectors [B, N].

    Matches sklearn.metrics.average_precision_score to machine precision even with ties.
    """
    y = np.asarray(y, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)  # [B, N]

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    w_sorted = weights[:, order]  # [B, N]

    # Collapse exact score ties into groups so tie handling matches sklearn AP exactly
    n = len(s_sorted)
    if n > 1 and np.any(s_sorted[1:] == s_sorted[:-1]):
        distinct_end = np.where(s_sorted[1:] != s_sorted[:-1])[0]
        group_ends = np.append(distinct_end, n - 1)
        # Cumulative sums at each distinct threshold boundary
        cum_w = np.cumsum(w_sorted, axis=1)[:, group_ends]
        cum_tp = np.cumsum(w_sorted * y_sorted[None, :], axis=1)[:, group_ends]
        prev_tp = np.concatenate([np.zeros((weights.shape[0], 1)), cum_tp[:, :-1]], axis=1)
        delta_tp = cum_tp - prev_tp
    else:
        cum_w = np.cumsum(w_sorted, axis=1)
        delta_tp = w_sorted * y_sorted[None, :]
        cum_tp = np.cumsum(delta_tp, axis=1)

    total_pos = cum_tp[:, -1]  # [B]
    prec = np.divide(cum_tp, cum_w, out=np.zeros_like(cum_tp), where=cum_w > 0)
    ap = np.divide(
        np.sum(prec * delta_tp, axis=1),
        total_pos,
        out=np.zeros_like(total_pos),
        where=total_pos > 0,
    )
    return ap


def _weighted_pos_f1_batch(
    y: np.ndarray,
    preds: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Exact vectorized positive-class F1 over B bootstrap weight vectors [B, N]."""
    y = np.asarray(y, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    tp = weights @ ((y == 1) & (preds == 1)).astype(np.float64)
    fp = weights @ ((y == 0) & (preds == 1)).astype(np.float64)
    fn = weights @ ((y == 1) & (preds == 0)).astype(np.float64)
    denom = 2.0 * tp + fp + fn
    return np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def _weighted_binary_macro_f1_batch(
    y: np.ndarray,
    preds: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Exact vectorized binary macro-F1 over B bootstrap weight vectors [B, N]."""
    y = np.asarray(y, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    tp = weights @ ((y == 1) & (preds == 1)).astype(np.float64)
    tn = weights @ ((y == 0) & (preds == 0)).astype(np.float64)
    fp = weights @ ((y == 0) & (preds == 1)).astype(np.float64)
    fn = weights @ ((y == 1) & (preds == 0)).astype(np.float64)
    d1 = 2.0 * tp + fp + fn
    d0 = 2.0 * tn + fp + fn
    f1_pos = np.divide(2.0 * tp, d1, out=np.zeros_like(tp), where=d1 > 0)
    f1_neg = np.divide(2.0 * tn, d0, out=np.zeros_like(tn), where=d0 > 0)
    return 0.5 * (f1_pos + f1_neg)


def _weighted_multiclass_macro_f1_batch(
    y: np.ndarray,
    preds: np.ndarray,
    weights: np.ndarray,
    num_classes: int = 3,
) -> np.ndarray:
    """Exact vectorized multiclass macro-F1 over B bootstrap weight vectors [B, N]."""
    y = np.asarray(y, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    f1_sum = np.zeros(weights.shape[0], dtype=np.float64)
    for c in range(num_classes):
        tp = weights @ ((y == c) & (preds == c)).astype(np.float64)
        fp = weights @ ((y != c) & (preds == c)).astype(np.float64)
        fn = weights @ ((y == c) & (preds != c)).astype(np.float64)
        denom = 2.0 * tp + fp + fn
        f1_sum += np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1_sum / float(num_classes)


def _summarize_bootstrap_deltas(
    observed_delta: float,
    deltas: np.ndarray,
    n_resamples: int,
) -> dict[str, Any]:
    ci_low, ci_high = np.quantile(deltas, [0.025, 0.975])
    # Continuity-corrected empirical bootstrap p-values
    p_le_0 = (int(np.sum(deltas <= 0.0)) + 1) / (n_resamples + 1)
    p_ge_0 = (int(np.sum(deltas >= 0.0)) + 1) / (n_resamples + 1)
    p_two_sided = float(min(1.0, 2.0 * min(p_le_0, p_ge_0)))
    return {
        "n_resamples": int(n_resamples),
        "observed_delta": float(observed_delta),
        "bootstrap_mean": float(np.mean(deltas)),
        "bootstrap_std": float(np.std(deltas, ddof=1)),
        "ci95": [float(ci_low), float(ci_high)],
        "p_value_two_sided": p_two_sided,
        "p_value_one_sided_gt0": float(p_le_0),
        "strictly_positive_ci95": bool(ci_low > 0.0),
    }


def paired_bootstrap_metric(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    metric: str = "mean_pr_auc",
    thresholds_a: Sequence[float] | None = None,
    thresholds_b: Sequence[float] | None = None,
    head_indices: Sequence[int] | None = None,
    n_resamples: int = 10000,
    seed: int = 20261206,
    batch_size: int = 500,
    custom_metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
) -> dict[str, Any]:
    """Single-seed 10,000-resample paired item-level bootstrap (A minus B).

    Supported built-in fast vectorized metrics:
    - "mean_pr_auc": mean AP across selected binary heads
    - "mean_positive_f1": mean positive-class F1 across selected binary heads
    - "macro_pragmatic_f1": mean binary macro-F1 across selected binary heads
    - "polarity_macro_f1": 3-class macro-F1 on predicted class argmax / integer predictions
    - "custom": arbitrary `custom_metric_fn(y_boot, pred_boot)`
    """
    y = np.asarray(y_true)
    a = np.asarray(pred_a)
    b = np.asarray(pred_b)
    n = len(y)
    rng = np.random.default_rng(seed)

    if metric == "custom":
        if custom_metric_fn is None:
            raise ValueError("custom_metric_fn must be provided when metric='custom'.")
        obs = float(custom_metric_fn(y, a) - custom_metric_fn(y, b))
        deltas = np.empty(n_resamples, dtype=np.float64)
        for r in range(n_resamples):
            ix = rng.integers(0, n, size=n)
            deltas[r] = custom_metric_fn(y[ix], a[ix]) - custom_metric_fn(y[ix], b[ix])
        return _summarize_bootstrap_deltas(obs, deltas, n_resamples)

    if metric == "polarity_macro_f1":
        pa = a.argmax(axis=1) if a.ndim == 2 else a.astype(np.int64)
        pb = b.argmax(axis=1) if b.ndim == 2 else b.astype(np.int64)
        yi = y.astype(np.int64)
        obs = float(
            f1_score(yi, pa, labels=[0, 1, 2], average="macro", zero_division=0)
            - f1_score(yi, pb, labels=[0, 1, 2], average="macro", zero_division=0)
        )
        deltas = np.empty(n_resamples, dtype=np.float64)
        probs_unif = np.full(n, 1.0 / n, dtype=np.float64)
        pos = 0
        while pos < n_resamples:
            cur = min(batch_size, n_resamples - pos)
            w = rng.multinomial(n, probs_unif, size=cur).astype(np.float64)
            fa = _weighted_multiclass_macro_f1_batch(yi, pa, w, num_classes=3)
            fb = _weighted_multiclass_macro_f1_batch(yi, pb, w, num_classes=3)
            deltas[pos : pos + cur] = fa - fb
            pos += cur
        return _summarize_bootstrap_deltas(obs, deltas, n_resamples)

    # Multi-head binary metrics
    if y.ndim == 1:
        y = y[:, None]
        a = a[:, None]
        b = b[:, None]
    cols = list(head_indices) if head_indices is not None else list(range(y.shape[1]))
    ta = [0.5] * y.shape[1] if thresholds_a is None else list(thresholds_a)
    tb = [0.5] * y.shape[1] if thresholds_b is None else list(thresholds_b)

    if metric == "mean_pr_auc":
        obs_a = np.mean([average_precision_score(y[:, c], a[:, c]) for c in cols])
        obs_b = np.mean([average_precision_score(y[:, c], b[:, c]) for c in cols])
    elif metric == "mean_positive_f1":
        obs_a = np.mean([f1_score(y[:, c], (a[:, c] >= ta[c]).astype(int), pos_label=1, zero_division=0) for c in cols])
        obs_b = np.mean([f1_score(y[:, c], (b[:, c] >= tb[c]).astype(int), pos_label=1, zero_division=0) for c in cols])
    elif metric == "macro_pragmatic_f1":
        obs_a = np.mean([f1_score(y[:, c], (a[:, c] >= ta[c]).astype(int), labels=[0, 1], average="macro", zero_division=0) for c in cols])
        obs_b = np.mean([f1_score(y[:, c], (b[:, c] >= tb[c]).astype(int), labels=[0, 1], average="macro", zero_division=0) for c in cols])
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    obs = float(obs_a - obs_b)
    bin_a = [(a[:, c] >= ta[c]).astype(np.int64) for c in cols]
    bin_b = [(b[:, c] >= tb[c]).astype(np.int64) for c in cols]

    deltas = np.empty(n_resamples, dtype=np.float64)
    probs_unif = np.full(n, 1.0 / n, dtype=np.float64)
    pos = 0
    while pos < n_resamples:
        cur = min(batch_size, n_resamples - pos)
        w = rng.multinomial(n, probs_unif, size=cur).astype(np.float64)
        score_a = np.zeros(cur, dtype=np.float64)
        score_b = np.zeros(cur, dtype=np.float64)
        for k, c in enumerate(cols):
            if metric == "mean_pr_auc":
                score_a += _weighted_average_precision_batch(y[:, c], a[:, c], w)
                score_b += _weighted_average_precision_batch(y[:, c], b[:, c], w)
            elif metric == "mean_positive_f1":
                score_a += _weighted_pos_f1_batch(y[:, c], bin_a[k], w)
                score_b += _weighted_pos_f1_batch(y[:, c], bin_b[k], w)
            elif metric == "macro_pragmatic_f1":
                score_a += _weighted_binary_macro_f1_batch(y[:, c], bin_a[k], w)
                score_b += _weighted_binary_macro_f1_batch(y[:, c], bin_b[k], w)
        deltas[pos : pos + cur] = (score_a - score_b) / float(len(cols))
        pos += cur

    return _summarize_bootstrap_deltas(obs, deltas, n_resamples)


def paired_hierarchical_bootstrap(
    y_true: np.ndarray,
    preds_a_by_seed: Sequence[np.ndarray],
    preds_b_by_seed: Sequence[np.ndarray],
    *,
    metric: str = "mean_pr_auc",
    thresholds_a_by_seed: Sequence[Sequence[float]] | None = None,
    thresholds_b_by_seed: Sequence[Sequence[float]] | None = None,
    head_indices: Sequence[int] | None = None,
    n_resamples: int = 10000,
    seed: int = 20261206,
    batch_size: int = 250,
) -> dict[str, Any]:
    """Paired hierarchical bootstrap across S matched training seeds x N evaluation items.

    Each of the `n_resamples` replicates resamples S seed indices (with replacement)
    AND N item indices (with replacement) identically for model A and model B, then
    computes the seed-averaged metric difference (A - B).
    """
    n_seeds = len(preds_a_by_seed)
    if n_seeds == 0 or n_seeds != len(preds_b_by_seed):
        raise ValueError(
            f"Matched non-empty seed lists required: got {len(preds_a_by_seed)} vs {len(preds_b_by_seed)}"
        )

    y = np.asarray(y_true)
    n = len(y)
    rng = np.random.default_rng(seed)

    # Pre-compute per-seed observed values and binary predictions
    if metric == "polarity_macro_f1":
        yi = y.astype(np.int64)
        pa_list = [np.asarray(p).argmax(axis=1) if np.asarray(p).ndim == 2 else np.asarray(p, dtype=np.int64) for p in preds_a_by_seed]
        pb_list = [np.asarray(p).argmax(axis=1) if np.asarray(p).ndim == 2 else np.asarray(p, dtype=np.int64) for p in preds_b_by_seed]
        obs_a = [float(f1_score(yi, pa, labels=[0, 1, 2], average="macro", zero_division=0)) for pa in pa_list]
        obs_b = [float(f1_score(yi, pb, labels=[0, 1, 2], average="macro", zero_division=0)) for pb in pb_list]
    else:
        if y.ndim == 1:
            y = y[:, None]
        cols = list(head_indices) if head_indices is not None else list(range(y.shape[1]))
        pa_arrs = [np.asarray(p, dtype=np.float64) for p in preds_a_by_seed]
        pb_arrs = [np.asarray(p, dtype=np.float64) for p in preds_b_by_seed]
        ta_list = [[0.5] * y.shape[1] for _ in range(n_seeds)] if thresholds_a_by_seed is None else [list(t) for t in thresholds_a_by_seed]
        tb_list = [[0.5] * y.shape[1] for _ in range(n_seeds)] if thresholds_b_by_seed is None else [list(t) for t in thresholds_b_by_seed]

        obs_a = []
        obs_b = []
        bin_a_seeds = []
        bin_b_seeds = []
        for s in range(n_seeds):
            ba = [(pa_arrs[s][:, c] >= ta_list[s][c]).astype(np.int64) for c in cols]
            bb = [(pb_arrs[s][:, c] >= tb_list[s][c]).astype(np.int64) for c in cols]
            bin_a_seeds.append(ba)
            bin_b_seeds.append(bb)
            if metric == "mean_pr_auc":
                obs_a.append(float(np.mean([average_precision_score(y[:, c], pa_arrs[s][:, c]) for c in cols])))
                obs_b.append(float(np.mean([average_precision_score(y[:, c], pb_arrs[s][:, c]) for c in cols])))
            elif metric == "mean_positive_f1":
                obs_a.append(float(np.mean([f1_score(y[:, c], ba[k], pos_label=1, zero_division=0) for k, c in enumerate(cols)])))
                obs_b.append(float(np.mean([f1_score(y[:, c], bb[k], pos_label=1, zero_division=0) for k, c in enumerate(cols)])))
            elif metric == "macro_pragmatic_f1":
                obs_a.append(float(np.mean([f1_score(y[:, c], ba[k], labels=[0, 1], average="macro", zero_division=0) for k, c in enumerate(cols)])))
                obs_b.append(float(np.mean([f1_score(y[:, c], bb[k], labels=[0, 1], average="macro", zero_division=0) for k, c in enumerate(cols)])))
            else:
                raise ValueError(f"Unsupported metric: {metric}")

    obs_delta = float(np.mean(obs_a) - np.mean(obs_b))
    deltas = np.empty(n_resamples, dtype=np.float64)
    probs_unif = np.full(n, 1.0 / n, dtype=np.float64)
    seed_probs = np.full(n_seeds, 1.0 / n_seeds, dtype=np.float64)

    pos = 0
    while pos < n_resamples:
        cur = min(batch_size, n_resamples - pos)
        w_items = rng.multinomial(n, probs_unif, size=cur).astype(np.float64)       # [cur, N]
        w_seeds = rng.multinomial(n_seeds, seed_probs, size=cur).astype(np.float64) / float(n_seeds)  # [cur, S]

        per_seed_diff = np.empty((cur, n_seeds), dtype=np.float64)
        for s in range(n_seeds):
            if metric == "polarity_macro_f1":
                sa = _weighted_multiclass_macro_f1_batch(yi, pa_list[s], w_items, num_classes=3)
                sb = _weighted_multiclass_macro_f1_batch(yi, pb_list[s], w_items, num_classes=3)
                per_seed_diff[:, s] = sa - sb
            else:
                sa = np.zeros(cur, dtype=np.float64)
                sb = np.zeros(cur, dtype=np.float64)
                for k, c in enumerate(cols):
                    if metric == "mean_pr_auc":
                        sa += _weighted_average_precision_batch(y[:, c], pa_arrs[s][:, c], w_items)
                        sb += _weighted_average_precision_batch(y[:, c], pb_arrs[s][:, c], w_items)
                    elif metric == "mean_positive_f1":
                        sa += _weighted_pos_f1_batch(y[:, c], bin_a_seeds[s][k], w_items)
                        sb += _weighted_pos_f1_batch(y[:, c], bin_b_seeds[s][k], w_items)
                    elif metric == "macro_pragmatic_f1":
                        sa += _weighted_binary_macro_f1_batch(y[:, c], bin_a_seeds[s][k], w_items)
                        sb += _weighted_binary_macro_f1_batch(y[:, c], bin_b_seeds[s][k], w_items)
                per_seed_diff[:, s] = (sa - sb) / float(len(cols))

        deltas[pos : pos + cur] = np.sum(per_seed_diff * w_seeds, axis=1)
        pos += cur

    res = _summarize_bootstrap_deltas(obs_delta, deltas, n_resamples)
    res["n_seeds"] = n_seeds
    res["per_seed_a"] = [float(v) for v in obs_a]
    res["per_seed_b"] = [float(v) for v in obs_b]
    res["per_seed_deltas"] = [float(a_i - b_i) for a_i, b_i in zip(obs_a, obs_b)]
    return res


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Exact step-down Holm-Bonferroni family-wise p-value adjustment."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, raw_p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(raw_p))
        running_max = max(running_max, adj)
        adjusted[key] = float(running_max)
    return {k: adjusted[k] for k in p_values}
