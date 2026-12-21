#!/usr/bin/env python3
"""Independent CPU replay of frozen primary and control contrasts from PragSplit_Data.zip.

Reads ONLY the license-safe, ID-only numeric prediction replay archive
(`PragSplit_Data.zip/predictions_replay/*.npz`, `allow_pickle=False`, zero raw text)
and independently recomputes from scratch on CPU:
  1. 18-cell Lex-2 PR-AUC & 18-cell Eval-4 PR-AUC (4 v1/test + 6 CrossSource + 8 CrossPlatform, S=5, Holm-Bonferroni)
  2. 8-cell CrossPlatform Platt-calibrated Brier (4 backbones x {CP-Random, CP-Challenge}, S=5, Holm-Bonferroni)
  3. Selective polarity AURC & E-AURC on v1/test, CP-Random, and CP-Challenge (4-way Holm per split, S=5)
  4. Cross-lingual English BESSTIE (in_mixture, google_to_reddit, reddit_to_google, S=5, 3-way Holm)
  5. Held-out post-freeze controls in `controls_b1_and_mdeberta.npz` (B1, B1+ASL+PoolMid with m=6 & m=24 BH-FDR,
     mDeBERTa Flat+PoolMid S=5, Branch-Adapter+Cue S=5, P5_NO_GSCALE S=3)
  6. Optional dev-frozen selective polarity threshold transport (`frozen_v1_dev_pol_s5.npz`, when present)
  7. Optional extended controls & 7B LoRA comparator (`controls_s10_and_qwen7b.npz`, when present):
     1-factor `P6_V2_NO_GSCALE` (`S=3`), paired `S=10` `mDeBERTa` stability (`3.42x` SD ratio, Brown-Forsythe,
     Fligner-Killeen), and `Qwen2.5-7B-Instruct` supervised LoRA OOD vs all 4 `PragSplit` encoders (`12/12` `Lex-2`).

When `--summary-dir` is supplied, cross-checks >=50 (145 on full release, including 36 transported
v1/dev-frozen threshold checks and 35 S=10/gscale/Qwen7B checks) independently recomputed point estimates against
`results_summary/{test_bootstrap_summary,mechanistic_controls_and_efficiency,calibration_parity_and_em}.json`
and fails fast (exit code 2) if fewer than 40 comparisons match or any contrast exceeds tolerance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import fligner, levene
from sklearn.metrics import average_precision_score, roc_auc_score

for _cand in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if (_cand / "src").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from src.eval.bootstrap import holm_bonferroni, paired_hierarchical_bootstrap

EXPECTED_HEADLINE_COUNTS_10K: dict[str, str] = {
    "lex2_18cell_holm_sig": "14/18",
    "eval4_18cell_holm_sig": "0/18",
    "cp_brier_8cell_holm_sig": "5/8",
    "v1_test_aurc_4way_holm_sig": "3/4",
    "cp_random_aurc_4way_holm_sig": "0/4",
    "cp_challenge_aurc_4way_holm_sig": "1/4",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_manifest(replay_dir: Path) -> dict[str, Any]:
    man_path = replay_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {replay_dir}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for fname, meta in (man.get("files") or {}).items():
        rel = meta.get("filename") or meta.get("file") or (fname if fname.endswith(".npz") else f"{fname}.npz")
        fp = replay_dir / Path(rel).name
        if not fp.is_file():
            raise FileNotFoundError(f"Missing replay file listed in manifest: {fp}")
        if "sha256" in meta:
            actual = _sha256_file(fp)
            if actual != meta["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual}")
    return man


def _bh_fdr_dict(pvals: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg step-up FDR q-values."""
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    out: dict[str, float] = {}
    running_min = 1.0
    for rank in range(m, 0, -1):
        k, p = items[rank - 1]
        q = min(running_min, float(p) * float(m) / float(rank))
        running_min = q
        out[k] = round(min(1.0, q), 5)
    return out


def _brier_hierarchical_bootstrap(
    y: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired hierarchical (item+seed) bootstrap for mean binary Brier score (A - B; negative = A better)."""
    s_cnt, n = probs_a.shape[0], y.shape[0]
    y_f = y.astype(np.float64)
    if probs_a.ndim == 2:
        err_a = (probs_a.astype(np.float64) - y_f[None, :]) ** 2  # [S, N]
        err_b = (probs_b.astype(np.float64) - y_f[None, :]) ** 2
    else:
        err_a = np.mean((probs_a.astype(np.float64) - y_f[None, :, :]) ** 2, axis=2)  # [S, N]
        err_b = np.mean((probs_b.astype(np.float64) - y_f[None, :, :]) ** 2, axis=2)
    diff_sn = err_a - err_b  # [S, N]
    obs_a = float(err_a.mean())
    obs_b = float(err_b.mean())
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    probs_n = np.full(n, 1.0 / n, dtype=np.float64)
    probs_s = np.full(s_cnt, 1.0 / s_cnt, dtype=np.float64)
    deltas = np.empty(n_resamples, dtype=np.float64)
    batch = 500
    pos = 0
    while pos < n_resamples:
        cur = min(batch, n_resamples - pos)
        w_n = rng.multinomial(n, probs_n, size=cur).astype(np.float64) / float(n)  # [B, N]
        w_s = rng.multinomial(s_cnt, probs_s, size=cur).astype(np.float64) / float(s_cnt)  # [B, S]
        per_s = w_n @ diff_sn.T  # [B, S]
        deltas[pos : pos + cur] = np.sum(per_s * w_s, axis=1)
        pos += cur

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_pos = (1.0 + float(np.sum(deltas >= 0.0))) / (n_resamples + 1.0)
    p_neg = (1.0 + float(np.sum(deltas <= 0.0))) / (n_resamples + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean_a": round(obs_a, 5),
        "mean_b": round(obs_b, 5),
        "delta": round(obs_delta, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_two_sided": round(p_two, 5),
    }


def _weighted_aurc_eaurc_batch(
    confs: np.ndarray,
    errs: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized selective risk AURC & Excess-AURC over bootstrap item weight matrix [B, N]."""
    order = np.argsort(-confs, kind="mergesort")
    e_s = errs[order]
    w_s = weights[:, order]  # [B, N]
    cum_w = np.cumsum(w_s, axis=1)
    cum_e = np.cumsum(w_s * e_s[None, :], axis=1)
    total_w = cum_w[:, -1]
    risk_at_k = np.divide(cum_e, cum_w, out=np.zeros_like(cum_e), where=cum_w > 0)
    aurc = np.divide(np.sum(risk_at_k * w_s, axis=1), total_w, out=np.zeros_like(total_w), where=total_w > 0)
    err_rate = np.divide(cum_e[:, -1], total_w, out=np.zeros_like(total_w), where=total_w > 0)
    opt_aurc = np.where(err_rate > 1e-12, err_rate + (1.0 - err_rate) * np.log(np.clip(1.0 - err_rate, 1e-12, 1.0)), 0.0)
    return aurc, aurc - opt_aurc


def _aurc_hierarchical_bootstrap(
    y_pol: np.ndarray,
    pol_probs_a: np.ndarray,
    pol_probs_b: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired hierarchical (item+seed) bootstrap for polarity AURC and E-AURC (in pp; negative = A better)."""
    s_cnt, n = pol_probs_a.shape[0], len(y_pol)
    yi = y_pol.astype(np.int64)
    confs_a = [pol_probs_a[s].max(axis=1).astype(np.float64) for s in range(s_cnt)]
    errs_a = [(pol_probs_a[s].argmax(axis=1) != yi).astype(np.float64) for s in range(s_cnt)]
    confs_b = [pol_probs_b[s].max(axis=1).astype(np.float64) for s in range(s_cnt)]
    errs_b = [(pol_probs_b[s].argmax(axis=1) != yi).astype(np.float64) for s in range(s_cnt)]

    ones = np.ones((1, n), dtype=np.float64)
    obs_aurc_a, obs_eaurc_a, obs_aurc_b, obs_eaurc_b = [], [], [], []
    for s in range(s_cnt):
        aa, ea = _weighted_aurc_eaurc_batch(confs_a[s], errs_a[s], ones)
        ab, eb = _weighted_aurc_eaurc_batch(confs_b[s], errs_b[s], ones)
        obs_aurc_a.append(float(aa[0]) * 100.0)
        obs_eaurc_a.append(float(ea[0]) * 100.0)
        obs_aurc_b.append(float(ab[0]) * 100.0)
        obs_eaurc_b.append(float(eb[0]) * 100.0)

    rng = np.random.default_rng(seed)
    probs_n = np.full(n, 1.0 / n, dtype=np.float64)
    probs_s = np.full(s_cnt, 1.0 / s_cnt, dtype=np.float64)
    d_aurc = np.empty(n_resamples, dtype=np.float64)
    d_eaurc = np.empty(n_resamples, dtype=np.float64)
    batch = 250
    pos = 0
    while pos < n_resamples:
        cur = min(batch, n_resamples - pos)
        w_n = rng.multinomial(n, probs_n, size=cur).astype(np.float64)
        w_s = rng.multinomial(s_cnt, probs_s, size=cur).astype(np.float64) / float(s_cnt)
        sa = np.zeros(cur, dtype=np.float64)
        se = np.zeros(cur, dtype=np.float64)
        for s in range(s_cnt):
            aa, ea = _weighted_aurc_eaurc_batch(confs_a[s], errs_a[s], w_n)
            ab, eb = _weighted_aurc_eaurc_batch(confs_b[s], errs_b[s], w_n)
            sa += w_s[:, s] * (aa - ab) * 100.0
            se += w_s[:, s] * (ea - eb) * 100.0
        d_aurc[pos : pos + cur] = sa
        d_eaurc[pos : pos + cur] = se
        pos += cur

    def _pack(oa: list[float], ob: list[float], ds: np.ndarray) -> dict[str, Any]:
        lo, hi = np.percentile(ds, [2.5, 97.5])
        p_pos = (1.0 + float(np.sum(ds >= 0.0))) / (n_resamples + 1.0)
        p_neg = (1.0 + float(np.sum(ds <= 0.0))) / (n_resamples + 1.0)
        return {
            "mean_a_pp": round(float(np.mean(oa)), 2),
            "mean_b_pp": round(float(np.mean(ob)), 2),
            "delta_pp": round(float(np.mean(oa) - np.mean(ob)), 2),
            "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
            "p_two_sided": round(float(min(1.0, 2.0 * min(p_pos, p_neg))), 5),
        }

    return {
        "aurc": _pack(obs_aurc_a, obs_aurc_b, d_aurc),
        "e_aurc": _pack(obs_eaurc_a, obs_eaurc_b, d_eaurc),
    }


def _replay_dev_threshold_transport(
    dev_npz: Any,
    v1: Any,
    cp: Any,
    bb4: list[str],
    target_coverages: tuple[float, ...] = (0.70, 0.80, 0.90),
) -> dict[str, Any]:
    """Replay zero-retuning v1/dev-frozen confidence threshold transport to v1/test, CP-Random, CP-Challenge."""
    out: dict[str, Any] = {"target_coverages": [round(c * 100.0, 1) for c in target_coverages], "backbones": {}}
    split_specs = [
        ("v1_test", v1["y_pol"], lambda b, m: v1[f"{b}__{m}__pol_probs_temp"]),
        ("cp_random", cp["cp_random__y_pol"], lambda b, m: cp[f"cp_random__{b}__{m}__pol_probs_temp"]),
        ("cp_challenge", cp["cp_challenge__y_pol"], lambda b, m: cp[f"cp_challenge__{b}__{m}__pol_probs_temp"]),
    ]
    for bb in bb4:
        k_a = f"{bb}__p6_v2__pol_probs_temp"
        k_b = f"{bb}__b2__pol_probs_temp"
        if k_a not in dev_npz.files or k_b not in dev_npz.files:
            continue
        dev_a = dev_npz[k_a]
        dev_b = dev_npz[k_b]
        s_cnt = dev_a.shape[0]
        bb_res: dict[str, Any] = {}
        for cov in target_coverages:
            cov_key = f"cov_{int(round(cov * 100))}"
            q = 1.0 - cov
            taus_a = [float(np.quantile(dev_a[s].max(axis=1).astype(np.float64), q)) for s in range(s_cnt)]
            taus_b = [float(np.quantile(dev_b[s].max(axis=1).astype(np.float64), q)) for s in range(s_cnt)]
            split_out: dict[str, Any] = {
                "tau_dev_ps_mean": round(float(np.mean(taus_a)), 4),
                "tau_dev_b2_mean": round(float(np.mean(taus_b)), 4),
            }
            for sname, y_pol, loader in split_specs:
                pa = loader(bb, "p6_v2")
                pb = loader(bb, "b2")
                yi = y_pol.astype(np.int64)
                cov_a, err_a, cov_b, err_b = [], [], [], []
                for s in range(s_cnt):
                    ca = pa[s].max(axis=1).astype(np.float64) >= taus_a[s]
                    cb = pb[s].max(axis=1).astype(np.float64) >= taus_b[s]
                    cov_a.append(float(np.mean(ca)) * 100.0)
                    cov_b.append(float(np.mean(cb)) * 100.0)
                    ea = float(np.mean(pa[s].argmax(axis=1)[ca] != yi[ca])) * 100.0 if np.any(ca) else 0.0
                    eb = float(np.mean(pb[s].argmax(axis=1)[cb] != yi[cb])) * 100.0 if np.any(cb) else 0.0
                    err_a.append(ea)
                    err_b.append(eb)
                split_out[sname] = {
                    "ps_realized_cov_pp": round(float(np.mean(cov_a)), 2),
                    "b2_realized_cov_pp": round(float(np.mean(cov_b)), 2),
                    "ps_selective_err_pp": round(float(np.mean(err_a)), 2),
                    "b2_selective_err_pp": round(float(np.mean(err_b)), 2),
                    "delta_selective_err_pp": round(float(np.mean(err_a) - np.mean(err_b)), 2),
                }
            bb_res[cov_key] = split_out
        out["backbones"][bb] = bb_res
    return out


def _replay_s10_and_qwen7b(
    s10_npz: Any,
    v1: Any,
    cp: Any,
    bb4: list[str],
    lex2_idx: list[int],
    eval4_idx: list[int],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Replay 1-factor P6_V2_NO_GSCALE (S=3), paired S=10 mDeBERTa stability, and Qwen2.5-7B LoRA OOD (S=1)."""
    out: dict[str, Any] = {}
    splits_prag = [
        ("v1_test", v1["y_prag"], v1["y_pol"], lambda b: v1[f"{b}__p6_v2__prag_logits"], lambda b: v1[f"{b}__p6_v2__pol_probs_temp"]),
        ("cp_random", cp["cp_random__y_prag"], cp["cp_random__y_pol"], lambda b: cp[f"cp_random__{b}__p6_v2__prag_logits"], lambda b: cp[f"cp_random__{b}__p6_v2__pol_probs_temp"]),
        ("cp_challenge", cp["cp_challenge__y_prag"], cp["cp_challenge__y_pol"], lambda b: cp[f"cp_challenge__{b}__p6_v2__prag_logits"], lambda b: cp[f"cp_challenge__{b}__p6_v2__pol_probs_temp"]),
    ]

    # A. Exact 1-factor P6_V2 (eta=0.5) vs P6_V2_NO_GSCALE (eta=1.0), mDeBERTa S=3
    if "v1_test__mdeberta_p6_v2_no_gscale_s3__prag_logits" in s10_npz.files:
        ng_out: dict[str, Any] = {}
        for skey, y_prag, y_pol, get_ps, get_ps_pol in splits_prag:
            k_p = f"{skey}__mdeberta_p6_v2_no_gscale_s3__prag_logits"
            if k_p not in s10_npz.files:
                continue
            ref_a = get_ps("mdeberta_v3_base")[:3]
            ctrl_b = s10_npz[k_p]
            r_all = paired_hierarchical_bootstrap(y_prag, [ref_a[i] for i in range(3)], [ctrl_b[i] for i in range(3)], metric="mean_pr_auc", n_resamples=n_resamples, seed=seed, batch_size=500)
            r_lex = paired_hierarchical_bootstrap(y_prag, [ref_a[i] for i in range(3)], [ctrl_b[i] for i in range(3)], metric="mean_pr_auc", head_indices=lex2_idx, n_resamples=n_resamples, seed=seed, batch_size=500)
            ng_out[skey] = {
                "mean_pr_auc_delta_pp": round(float(r_all["observed_delta"]) * 100.0, 2),
                "lex2_pr_auc_delta_pp": round(float(r_lex["observed_delta"]) * 100.0, 2),
                "lex2_p_two_sided": round(float(r_lex["p_value_two_sided"]), 5),
            }
            if skey == "v1_test" and "v1_test__mdeberta_p6_v2_no_gscale_s3__pol_probs_temp" in s10_npz.files:
                ng_out["v1_test_aurc"] = _aurc_hierarchical_bootstrap(
                    y_pol, get_ps_pol("mdeberta_v3_base")[:3], s10_npz["v1_test__mdeberta_p6_v2_no_gscale_s3__pol_probs_temp"], n_resamples=n_resamples, seed=seed
                )["aurc"]
        out["mdeberta_p6_v2_vs_p6_v2_no_gscale_s3"] = ng_out

    # B. Paired S=10 mDeBERTa PragSplit vs Branch-Adapter+Cue (means + formal variance stability)
    if "v1_test__mdeberta_p6_v2_s10__prag_logits" in s10_npz.files and "v1_test__mdeberta_p4_adapter_cue_s10__prag_logits" in s10_npz.files:
        s10_out: dict[str, Any] = {}
        for skey, y_prag, y_pol, _, _ in splits_prag:
            la = s10_npz[f"{skey}__mdeberta_p6_v2_s10__prag_logits"]
            lb = s10_npz[f"{skey}__mdeberta_p4_adapter_cue_s10__prag_logits"]
            n_s = la.shape[0]
            # Fast exact observed per-seed mean PR-AUC delta (avoids extra 10-seed bootstrap overhead while keeping exact point match)
            sa = [float(np.mean([average_precision_score(y_prag[:, j], la[i, :, j]) for j in range(y_prag.shape[1])])) * 100.0 for i in range(n_s)]
            sb = [float(np.mean([average_precision_score(y_prag[:, j], lb[i, :, j]) for j in range(y_prag.shape[1])])) * 100.0 for i in range(n_s)]
            la_l2 = [float(np.mean([average_precision_score(y_prag[:, j], la[i, :, j]) for j in lex2_idx])) * 100.0 for i in range(n_s)]
            lb_l2 = [float(np.mean([average_precision_score(y_prag[:, j], lb[i, :, j]) for j in lex2_idx])) * 100.0 for i in range(n_s)]
            s10_out[skey] = {
                "n_seeds": int(n_s),
                "ps_mean_pr_pp": round(float(np.mean(sa)), 2),
                "adp_mean_pr_pp": round(float(np.mean(sb)), 2),
                "mean_pr_auc_delta_pp": round(float(np.mean(sa) - np.mean(sb)), 2),
                "lex2_pr_auc_delta_pp": round(float(np.mean(la_l2) - np.mean(lb_l2)), 2),
            }
        # Exact S=10 v1/test AURC + SD ratio + Brown-Forsythe + Fligner-Killeen
        pa_s10 = s10_npz["v1_test__mdeberta_p6_v2_s10__pol_probs_temp"]
        pb_s10 = s10_npz["v1_test__mdeberta_p4_adapter_cue_s10__pol_probs_temp"]
        yi = v1["y_pol"].astype(np.int64)
        ones = np.ones((1, len(yi)), dtype=np.float64)
        aurc_a = np.array([
            float(_weighted_aurc_eaurc_batch(pa_s10[i].max(axis=1).astype(np.float64), (pa_s10[i].argmax(axis=1) != yi).astype(np.float64), ones)[0][0]) * 100.0
            for i in range(pa_s10.shape[0])
        ], dtype=np.float64)
        aurc_b = np.array([
            float(_weighted_aurc_eaurc_batch(pb_s10[i].max(axis=1).astype(np.float64), (pb_s10[i].argmax(axis=1) != yi).astype(np.float64), ones)[0][0]) * 100.0
            for i in range(pb_s10.shape[0])
        ], dtype=np.float64)
        sd_a = float(np.std(aurc_a, ddof=1))
        sd_b = float(np.std(aurc_b, ddof=1))
        sd_ratio = sd_b / max(sd_a, 1e-12)
        rng_v = np.random.default_rng(seed)
        idx_b = rng_v.integers(0, len(aurc_a), size=(n_resamples, len(aurc_a)))
        bs_sd_a = np.std(aurc_a[idx_b], axis=1, ddof=1)
        bs_sd_b = np.std(aurc_b[idx_b], axis=1, ddof=1)
        bs_ratios = np.divide(bs_sd_b, np.maximum(bs_sd_a, 1e-12))
        bs_diffs = bs_sd_b - bs_sd_a
        p_pos = (1.0 + float(np.sum(bs_diffs >= 0.0))) / (n_resamples + 1.0)
        p_neg = (1.0 + float(np.sum(bs_diffs <= 0.0))) / (n_resamples + 1.0)
        bf_p = float(levene(aurc_a, aurc_b, center="median").pvalue)
        fk_p = float(fligner(aurc_a, aurc_b).pvalue)
        s10_out["v1_test_aurc_stability"] = {
            "n_seeds": int(len(aurc_a)),
            "pragsplit_mean_pp": round(float(np.mean(aurc_a)), 2),
            "pragsplit_sd_pp": round(sd_a, 3),
            "adapter_cue_mean_pp": round(float(np.mean(aurc_b)), 2),
            "adapter_cue_sd_pp": round(sd_b, 3),
            "mean_delta_pp": round(float(np.mean(aurc_a) - np.mean(aurc_b)), 2),
            "sd_ratio_b_over_a": round(sd_ratio, 3),
            "sd_ratio_ci95": [round(float(np.percentile(bs_ratios, 2.5)), 2), round(float(np.percentile(bs_ratios, 97.5)), 2)],
            "p_boot_sd_diff_two_sided": round(float(min(1.0, 2.0 * min(p_pos, p_neg))), 5),
            "brown_forsythe_p": round(bf_p, 5),
            "fligner_killeen_p": round(fk_p, 5),
        }
        out["mdeberta_s10_stability"] = s10_out

    # C. Supervised Qwen2.5-7B-Instruct LoRA OOD (S=1) vs all 4 PragSplit encoders (S=5 mean)
    if "v1_test__qwen25_7b_lora_ood_s1__prag_logits" in s10_npz.files:
        qw_out: dict[str, Any] = {}
        for bb in bb4:
            bb_d: dict[str, Any] = {}
            for skey, y_prag, y_pol, get_ps, get_ps_pol in splits_prag:
                ql = s10_npz[f"{skey}__qwen25_7b_lora_ood_s1__prag_logits"][0]
                ps_l = get_ps(bb)
                q_all = float(np.mean([average_precision_score(y_prag[:, j], ql[:, j]) for j in range(y_prag.shape[1])])) * 100.0
                q_l2 = float(np.mean([average_precision_score(y_prag[:, j], ql[:, j]) for j in lex2_idx])) * 100.0
                q_e4 = float(np.mean([average_precision_score(y_prag[:, j], ql[:, j]) for j in eval4_idx])) * 100.0
                ps_all = float(np.mean([[average_precision_score(y_prag[:, j], ps_l[s, :, j]) for j in range(y_prag.shape[1])] for s in range(ps_l.shape[0])])) * 100.0
                ps_l2 = float(np.mean([[average_precision_score(y_prag[:, j], ps_l[s, :, j]) for j in lex2_idx] for s in range(ps_l.shape[0])])) * 100.0
                ps_e4 = float(np.mean([[average_precision_score(y_prag[:, j], ps_l[s, :, j]) for j in eval4_idx] for s in range(ps_l.shape[0])])) * 100.0
                bb_d[skey] = {
                    "ps_all6_pp": round(ps_all, 2),
                    "qwen_all6_pp": round(q_all, 2),
                    "all6_delta_pp": round(ps_all - q_all, 2),
                    "ps_lex2_pp": round(ps_l2, 2),
                    "qwen_lex2_pp": round(q_l2, 2),
                    "lex2_delta_pp": round(ps_l2 - q_l2, 2),
                    "eval4_delta_pp": round(ps_e4 - q_e4, 2),
                }
            qw_out[bb] = bb_d
        out["qwen25_7b_lora_s1_vs_pragsplit_s5"] = qw_out
    return out


def _apply_holm_dict(entries: dict[str, dict[str, Any]], p_key: str = "p_two_sided") -> int:
    keys = list(entries.keys())
    adj = holm_bonferroni({k: float(entries[k][p_key]) for k in keys})
    n_sig = 0
    for k in keys:
        entries[k]["holm_p"] = round(float(adj[k]), 5)
        if adj[k] < 0.05:
            n_sig += 1
    return n_sig


def replay_all(
    replay_dir: Path,
    *,
    summary_dir: Path | None = None,
    n_resamples: int = 10000,
    seed: int = 20261206,
    min_comparisons: int = 40,
    tol_pp: float = 0.05,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    man = _verify_manifest(replay_dir)
    eval4_idx = list(man["eval4_indices"])
    lex2_idx = list(man["lex2_indices"])
    bb4 = list(man["backbones_4"])
    bb3 = list(man["backbones_3_cross_source"])

    v1 = np.load(replay_dir / "frozen_v1_test_s5.npz", allow_pickle=False)
    cp = np.load(replay_dir / "frozen_cp_h6_s5.npz", allow_pickle=False)
    cs = np.load(replay_dir / "frozen_cs_h4_s5.npz", allow_pickle=False)
    bes = np.load(replay_dir / "frozen_besstie_s5.npz", allow_pickle=False)
    ctrls = np.load(replay_dir / "controls_b1_and_mdeberta.npz", allow_pickle=False)

    # 1. 18-cell Lex-2 & Eval-4 PR-AUC (S=5, exact per-split Holm families: 4 + 6 + 4 + 4 = 18)
    lex2_families: dict[str, dict[str, dict[str, Any]]] = {
        "v1_test_4way_holm": {},
        "cs_h4_6way_holm": {},
        "cp_random_4way_holm": {},
        "cp_challenge_4way_holm": {},
    }
    eval4_families: dict[str, dict[str, dict[str, Any]]] = {
        "v1_test_4way_holm": {},
        "cs_h4_6way_holm": {},
        "cp_random_4way_holm": {},
        "cp_challenge_4way_holm": {},
    }

    def _add_branch_cell(fam: str, cell_id: str, y: np.ndarray, la: np.ndarray, lb: np.ndarray) -> None:
        sa = [la[i] for i in range(la.shape[0])]
        sb = [lb[i] for i in range(lb.shape[0])]
        r_lex = paired_hierarchical_bootstrap(y, sa, sb, metric="mean_pr_auc", head_indices=lex2_idx, n_resamples=n_resamples, seed=seed, batch_size=500)
        r_ev = paired_hierarchical_bootstrap(y, sa, sb, metric="mean_pr_auc", head_indices=eval4_idx, n_resamples=n_resamples, seed=seed, batch_size=500)
        lex2_families[fam][cell_id] = {
            "mean_a_pp": round(float(np.mean(r_lex["per_seed_a"])) * 100.0, 2),
            "mean_b_pp": round(float(np.mean(r_lex["per_seed_b"])) * 100.0, 2),
            "delta_pp": round(float(r_lex["observed_delta"]) * 100.0, 2),
            "ci95_pp": [round(float(r_lex["ci95"][0]) * 100.0, 2), round(float(r_lex["ci95"][1]) * 100.0, 2)],
            "p_two_sided": round(float(r_lex["p_value_two_sided"]), 5),
        }
        eval4_families[fam][cell_id] = {
            "mean_a_pp": round(float(np.mean(r_ev["per_seed_a"])) * 100.0, 2),
            "mean_b_pp": round(float(np.mean(r_ev["per_seed_b"])) * 100.0, 2),
            "delta_pp": round(float(r_ev["observed_delta"]) * 100.0, 2),
            "ci95_pp": [round(float(r_ev["ci95"][0]) * 100.0, 2), round(float(r_ev["ci95"][1]) * 100.0, 2)],
            "p_two_sided": round(float(r_ev["p_value_two_sided"]), 5),
        }

    for bb in bb4:
        _add_branch_cell("v1_test_4way_holm", f"v1_test::{bb}", v1["y_prag"], v1[f"{bb}__p6_v2__prag_logits"], v1[f"{bb}__b2__prag_logits"])
    for bb in bb3:
        for dkey in ("vigo_to_vsmec", "vsmec_to_vigo"):
            _add_branch_cell("cs_h4_6way_holm", f"cs_{dkey}::{bb}", cs[f"{dkey}__y_prag"], cs[f"{dkey}__{bb}__p6_v2__prag_logits"], cs[f"{dkey}__{bb}__b2__prag_logits"])
    for bb in bb4:
        _add_branch_cell("cp_random_4way_holm", f"cp_random::{bb}", cp["cp_random__y_prag"], cp[f"cp_random__{bb}__p6_v2__prag_logits"], cp[f"cp_random__{bb}__b2__prag_logits"])
        _add_branch_cell("cp_challenge_4way_holm", f"cp_challenge::{bb}", cp["cp_challenge__y_prag"], cp[f"cp_challenge__{bb}__p6_v2__prag_logits"], cp[f"cp_challenge__{bb}__b2__prag_logits"])

    lex2_sig = sum(_apply_holm_dict(fam_d) for fam_d in lex2_families.values())
    eval4_sig = sum(_apply_holm_dict(fam_d) for fam_d in eval4_families.values())
    lex2_18 = {cid: row for fam_d in lex2_families.values() for cid, row in fam_d.items()}
    eval4_18 = {cid: row for fam_d in eval4_families.values() for cid, row in fam_d.items()}

    # 2. 8-cell CrossPlatform Platt Brier (S=5, 4-way Holm per CP split)
    cp_brier_fams: dict[str, dict[str, dict[str, Any]]] = {"cp_random_4way_holm": {}, "cp_challenge_4way_holm": {}}
    for skey, fam in (("cp_random", "cp_random_4way_holm"), ("cp_challenge", "cp_challenge_4way_holm")):
        y_cp = cp[f"{skey}__y_prag"]
        for bb in bb4:
            cp_brier_fams[fam][f"{skey}::{bb}"] = _brier_hierarchical_bootstrap(
                y_cp,
                cp[f"{skey}__{bb}__p6_v2__prag_probs_platt"],
                cp[f"{skey}__{bb}__b2__prag_probs_platt"],
                n_resamples=n_resamples,
                seed=seed,
            )
    cp_brier_sig = sum(_apply_holm_dict(fam_d) for fam_d in cp_brier_fams.values())
    cp_brier_8 = {cid: row for fam_d in cp_brier_fams.values() for cid, row in fam_d.items()}

    # 3. Selective Polarity AURC & E-AURC (v1/test, CP-Random, CP-Challenge; 4-way Holm per split)
    aurc_splits: dict[str, dict[str, Any]] = {}
    for split_name, y_pol, loader in [
        ("v1_test", v1["y_pol"], lambda b, m: v1[f"{b}__{m}__pol_probs_temp"]),
        ("cp_random", cp["cp_random__y_pol"], lambda b, m: cp[f"cp_random__{b}__{m}__pol_probs_temp"]),
        ("cp_challenge", cp["cp_challenge__y_pol"], lambda b, m: cp[f"cp_challenge__{b}__{m}__pol_probs_temp"]),
    ]:
        aurc_d, eaurc_d = {}, {}
        for bb in bb4:
            res_a = _aurc_hierarchical_bootstrap(y_pol, loader(bb, "p6_v2"), loader(bb, "b2"), n_resamples=n_resamples, seed=seed)
            aurc_d[bb] = res_a["aurc"]
            eaurc_d[bb] = res_a["e_aurc"]
        a_sig = _apply_holm_dict(aurc_d)
        e_sig = _apply_holm_dict(eaurc_d)
        aurc_splits[split_name] = {"aurc_4way_holm_sig": a_sig, "e_aurc_4way_holm_sig": e_sig, "aurc": aurc_d, "e_aurc": eaurc_d}

    # 4. English BESSTIE (S=5, 3-way Holm across in_mixture, google_to_reddit, reddit_to_google)
    bes_pr, bes_f1, bes_br = {}, {}, {}
    for mode in ("in_mixture", "google_to_reddit", "reddit_to_google"):
        ys = bes[f"{mode}__y_sarc"]
        la = [bes[f"{mode}__pragsplit_besstie__sarc_logits"][i][:, None] for i in range(5)]
        lb = [bes[f"{mode}__b2_besstie__sarc_logits"][i][:, None] for i in range(5)]
        pa = [bes[f"{mode}__pragsplit_besstie__sarc_probs_platt"][i][:, None] for i in range(5)]
        pb = [bes[f"{mode}__b2_besstie__sarc_probs_platt"][i][:, None] for i in range(5)]
        ta = [[float(t)] for t in bes[f"{mode}__pragsplit_besstie__sarc_thrs"]]
        tb = [[float(t)] for t in bes[f"{mode}__b2_besstie__sarc_thrs"]]
        r_pr = paired_hierarchical_bootstrap(ys, la, lb, metric="mean_pr_auc", n_resamples=n_resamples, seed=seed)
        r_f1 = paired_hierarchical_bootstrap(ys, pa, pb, metric="mean_positive_f1", thresholds_a_by_seed=ta, thresholds_b_by_seed=tb, n_resamples=n_resamples, seed=seed)
        bes_pr[mode] = {
            "mean_a_pp": round(float(np.mean(r_pr["per_seed_a"])) * 100.0, 2),
            "mean_b_pp": round(float(np.mean(r_pr["per_seed_b"])) * 100.0, 2),
            "delta_pp": round(float(r_pr["observed_delta"]) * 100.0, 2),
            "ci95_pp": [round(float(r_pr["ci95"][0]) * 100.0, 2), round(float(r_pr["ci95"][1]) * 100.0, 2)],
            "p_two_sided": round(float(r_pr["p_value_two_sided"]), 5),
        }
        bes_f1[mode] = {
            "mean_a_pp": round(float(np.mean(r_f1["per_seed_a"])) * 100.0, 2),
            "mean_b_pp": round(float(np.mean(r_f1["per_seed_b"])) * 100.0, 2),
            "delta_pp": round(float(r_f1["observed_delta"]) * 100.0, 2),
            "ci95_pp": [round(float(r_f1["ci95"][0]) * 100.0, 2), round(float(r_f1["ci95"][1]) * 100.0, 2)],
            "p_two_sided": round(float(r_f1["p_value_two_sided"]), 5),
        }
        bes_br[mode] = _brier_hierarchical_bootstrap(
            ys,
            bes[f"{mode}__pragsplit_besstie__sarc_probs_platt"],
            bes[f"{mode}__b2_besstie__sarc_probs_platt"],
            n_resamples=n_resamples,
            seed=seed,
        )
    _apply_holm_dict(bes_pr)
    _apply_holm_dict(bes_f1)
    _apply_holm_dict(bes_br)

    # 5. Dynamic Controls Replay (B1, B1+ASL+PoolMid, mDeBERTa Flat+PoolMid / Adapter+Cue / P5_NO_GSCALE)
    controls_out: dict[str, Any] = {}
    ctrl_names = sorted({k.split("__")[1] for k in ctrls.files if "__" in k})
    for cname in ctrl_names:
        bb = "phobert_base_v2" if cname.startswith("phobert_") else "mdeberta_v3_base"
        c_res: dict[str, Any] = {}
        for skey, y_prag, ref_logits, y_pol, ref_pol in [
            ("v1_test", v1["y_prag"], v1[f"{bb}__p6_v2__prag_logits"], v1["y_pol"], v1[f"{bb}__p6_v2__pol_probs_temp"]),
            ("cp_random", cp["cp_random__y_prag"], cp[f"cp_random__{bb}__p6_v2__prag_logits"], cp["cp_random__y_pol"], cp[f"cp_random__{bb}__p6_v2__pol_probs_temp"]),
            ("cp_challenge", cp["cp_challenge__y_prag"], cp[f"cp_challenge__{bb}__p6_v2__prag_logits"], cp["cp_challenge__y_pol"], cp[f"cp_challenge__{bb}__p6_v2__pol_probs_temp"]),
        ]:
            lex_k = f"{skey}__{cname}__lex2_logits"
            prag_k = f"{skey}__{cname}__prag_logits"
            pol_k = f"{skey}__{cname}__pol_probs_temp"
            if lex_k in ctrls.files:
                c_arr = ctrls[lex_k]
                k_s = c_arr.shape[0]
                ref_lex = ref_logits[:k_s, :, lex2_idx]
                r = paired_hierarchical_bootstrap(
                    y_prag[:, lex2_idx],
                    [ref_lex[i] for i in range(k_s)],
                    [c_arr[i] for i in range(k_s)],
                    metric="mean_pr_auc",
                    n_resamples=n_resamples,
                    seed=seed,
                )
                c_res[f"{skey}__ps_minus_ctrl_lex2"] = {
                    "n_seeds": int(k_s),
                    "ps_mean_pp": round(float(np.mean(r["per_seed_a"])) * 100.0, 2),
                    "ctrl_mean_pp": round(float(np.mean(r["per_seed_b"])) * 100.0, 2),
                    "delta_pp": round(float(r["observed_delta"]) * 100.0, 2),
                    "ci95_pp": [round(float(r["ci95"][0]) * 100.0, 2), round(float(r["ci95"][1]) * 100.0, 2)],
                    "p_two_sided": round(float(r["p_value_two_sided"]), 5),
                }
            elif prag_k in ctrls.files:
                c_arr = ctrls[prag_k]
                k_s = c_arr.shape[0]
                r_pr = paired_hierarchical_bootstrap(
                    y_prag,
                    [ref_logits[i] for i in range(k_s)],
                    [c_arr[i] for i in range(k_s)],
                    metric="mean_pr_auc",
                    n_resamples=n_resamples,
                    seed=seed,
                )
                c_res[f"{skey}__ps_minus_ctrl_mean_pr"] = {
                    "n_seeds": int(k_s),
                    "ps_mean_pp": round(float(np.mean(r_pr["per_seed_a"])) * 100.0, 2),
                    "ctrl_mean_pp": round(float(np.mean(r_pr["per_seed_b"])) * 100.0, 2),
                    "delta_pp": round(float(r_pr["observed_delta"]) * 100.0, 2),
                    "ci95_pp": [round(float(r_pr["ci95"][0]) * 100.0, 2), round(float(r_pr["ci95"][1]) * 100.0, 2)],
                    "p_two_sided": round(float(r_pr["p_value_two_sided"]), 5),
                }
            if pol_k in ctrls.files and skey == "v1_test":
                c_pol = ctrls[pol_k]
                k_s = c_pol.shape[0]
                c_res["v1_test__ps_minus_ctrl_aurc"] = _aurc_hierarchical_bootstrap(
                    y_pol, ref_pol[:k_s], c_pol, n_resamples=n_resamples, seed=seed
                )["aurc"]
                is_dis = v1["is_dis_pol"].astype(np.int64)
                ab_ps, ab_ct = [], []
                for i in range(k_s):
                    p1 = np.clip(ref_pol[i].astype(np.float64), 1e-12, 1.0)
                    p2 = np.clip(c_pol[i].astype(np.float64), 1e-12, 1.0)
                    ab_ps.append(float(roc_auc_score(is_dis, -np.sum(p1 * np.log(p1), axis=1))) * 100.0)
                    ab_ct.append(float(roc_auc_score(is_dis, -np.sum(p2 * np.log(p2), axis=1))) * 100.0)
                c_res["v1_test__ps_vs_ctrl_ab_auroc_pp"] = {
                    "n_seeds": int(k_s),
                    "ps_mean_pp": round(float(np.mean(ab_ps)), 2),
                    "ctrl_mean_pp": round(float(np.mean(ab_ct)), 2),
                    "delta_pp": round(float(np.mean(ab_ps) - np.mean(ab_ct)), 2),
                }
        controls_out[cname] = c_res

    # 5b. BH-FDR q-values for B1+ASL+PoolMid matched-specialist family (m=6 replayed directly; m=24 when summary present)
    b1_asl_p6_pvals: dict[str, float] = {}
    b1_asl_p6_deltas: dict[str, float] = {}
    for cname, bb in (("phobert_b1_asl_poolmid_s3", "phobert_base_v2"), ("mdeberta_b1_asl_poolmid_s3", "mdeberta_v3_base")):
        if cname not in controls_out:
            continue
        for skey in ("v1_test", "cp_random", "cp_challenge"):
            rec = controls_out[cname].get(f"{skey}__ps_minus_ctrl_lex2")
            if rec is not None:
                cid = f"{bb}::{skey}::p6_v2_vs_b1_asl_poolmid"
                b1_asl_p6_pvals[cid] = float(rec["p_two_sided"])
                b1_asl_p6_deltas[cid] = float(rec["delta_pp"])
    q_m6 = _bh_fdr_dict(b1_asl_p6_pvals)
    b1_asl_fdr: dict[str, Any] = {
        "m6_replayed_p6_vs_b1_asl": {
            "m": len(q_m6),
            "n_q_lt_005": sum(1 for q in q_m6.values() if q < 0.05),
            "cells": {
                k: {
                    "delta_pp": b1_asl_p6_deltas[k],
                    "p_two_sided": b1_asl_p6_pvals[k],
                    "bh_fdr_q": q_m6[k],
                }
                for k in sorted(q_m6.keys())
            },
        }
    }

    # 6. Optional v1/dev-frozen confidence threshold transport replay (when frozen_v1_dev_pol_s5.npz is present)
    dev_pol_path = replay_dir / "frozen_v1_dev_pol_s5.npz"
    dev_transport: dict[str, Any] | None = None
    if dev_pol_path.is_file():
        dev_npz = np.load(dev_pol_path, allow_pickle=False)
        dev_transport = _replay_dev_threshold_transport(dev_npz, v1, cp, bb4)

    # 6b. Optional S=10 mDeBERTa stability, P6_V2_NO_GSCALE S=3, and Qwen2.5-7B LoRA OOD replay
    s10_qwen_path = replay_dir / "controls_s10_and_qwen7b.npz"
    s10_qwen_replay: dict[str, Any] | None = None
    if s10_qwen_path.is_file():
        s10_npz = np.load(s10_qwen_path, allow_pickle=False)
        s10_qwen_replay = _replay_s10_and_qwen7b(
            s10_npz, v1, cp, bb4, lex2_idx, eval4_idx, n_resamples=n_resamples, seed=seed
        )

    headline_counts = {
        "lex2_18cell_holm_sig": f"{lex2_sig}/18",
        "eval4_18cell_holm_sig": f"{eval4_sig}/18",
        "cp_brier_8cell_holm_sig": f"{cp_brier_sig}/8",
        "v1_test_aurc_4way_holm_sig": f"{aurc_splits['v1_test']['aurc_4way_holm_sig']}/4",
        "cp_random_aurc_4way_holm_sig": f"{aurc_splits['cp_random']['aurc_4way_holm_sig']}/4",
        "cp_challenge_aurc_4way_holm_sig": f"{aurc_splits['cp_challenge']['aurc_4way_holm_sig']}/4",
        "besstie_g2r_sarc_pr_delta_pp": bes_pr["google_to_reddit"]["delta_pp"],
        "besstie_g2r_sarc_pr_holm_p": bes_pr["google_to_reddit"]["holm_p"],
    }

    resolution_warning: str | None = None
    if n_resamples < 5000:
        resolution_warning = (
            f"n_resamples={n_resamples} < 5000 (coarse smoke mode; min p-value = 1/{n_resamples + 1}). "
            "Run with --n-resamples 10000 to verify exact Holm-Bonferroni significance counts."
        )

    # 7. Full cross-check against results_summary/ (>=40 required; 74 on complete release)
    cross_check: dict[str, Any] = {"checked": False}
    headline_assertions: dict[str, Any] = {"checked": False}
    if summary_dir is not None and (summary_dir / "test_bootstrap_summary.json").is_file():
        tb = json.loads((summary_dir / "test_bootstrap_summary.json").read_text(encoding="utf-8"))
        diffs: list[dict[str, Any]] = []
        by_family: dict[str, int] = {}

        def _add_cmp(family: str, metric: str, replayed_val: float, summary_val: float, unit: str = "pp", scale: float = 1.0) -> None:
            abs_diff_pp = round(abs(float(replayed_val) - float(summary_val)) * scale, 4)
            entry: dict[str, Any] = {
                "family": family,
                "metric": metric,
                "unit": unit,
                "replayed": round(float(replayed_val), 5 if unit == "brier" else 2),
                "summary": round(float(summary_val), 5 if unit == "brier" else 2),
                "abs_diff_pp": abs_diff_pp,
            }
            if unit == "brier":
                entry["abs_diff_brier"] = round(abs(float(replayed_val) - float(summary_val)), 5)
            diffs.append(entry)
            by_family[family] = by_family.get(family, 0) + 1

        # 7a. 18-cell Lex-2 & 18-cell Eval-4 PR-AUC deltas (36 comparisons)
        ev_lex_root = tb.get("eval4_vs_lex2_separate_holm") or {}
        for fam_tb, split_prefix, items_iter in [
            ("v1_test_4way_holm", "v1_test", [(bb, bb) for bb in bb4]),
            ("h6_random_4way_holm", "cp_random", [(bb, bb) for bb in bb4]),
            ("h6_challenge_4way_holm", "cp_challenge", [(bb, bb) for bb in bb4]),
            (
                "h4_6way_holm",
                None,
                [(f"{bb}::tier1_h4_{dkey}", f"cs_{dkey}::{bb}") for bb in bb3 for dkey in ("vigo_to_vsmec", "vsmec_to_vigo")],
            ),
        ]:
            fam_node = ev_lex_root.get(fam_tb) or {}
            for tb_key, rep_key_raw in items_iter:
                rep_key = f"{split_prefix}::{rep_key_raw}" if split_prefix is not None else rep_key_raw
                cell_node = fam_node.get(tb_key) or {}
                ref_lex = (cell_node.get("lex2_pr_auc") or {}).get("delta_pp")
                if ref_lex is not None and rep_key in lex2_18:
                    _add_cmp("lex2_18cell", f"lex2::{rep_key}", lex2_18[rep_key]["delta_pp"], float(ref_lex))
                ref_ev = (cell_node.get("eval4_pr_auc") or {}).get("delta_pp")
                if ref_ev is not None and rep_key in eval4_18:
                    _add_cmp("eval4_18cell", f"eval4::{rep_key}", eval4_18[rep_key]["delta_pp"], float(ref_ev))

        # 7b. 8-cell CrossPlatform Platt Brier deltas (8 comparisons, pp-equivalent = Brier * 100)
        brier_root = tb.get("matched_platt_brier_bootstraps_14_ood_plus_4_v1test") or {}
        for skey, fam_tb in (("cp_random", "cp_random_4way_holm"), ("cp_challenge", "cp_challenge_4way_holm")):
            fam_node = brier_root.get(fam_tb) or {}
            for bb in bb4:
                ref_br = (fam_node.get(bb) or {}).get("delta_brier")
                rep_key = f"{skey}::{bb}"
                if ref_br is not None and rep_key in cp_brier_8:
                    _add_cmp("cp_brier_8cell", f"cp_brier::{rep_key}", cp_brier_8[rep_key]["delta"], float(ref_br), unit="brier", scale=100.0)

        # 7c. 12-cell Selective Polarity AURC deltas across v1_test, cp_random, cp_challenge (12 comparisons)
        aurc_root = tb.get("selective_polarity_aurc_eaurc_4way_holm") or {}
        for skey, tb_split in (("v1_test", "v1_test"), ("cp_random", "cp_random_600"), ("cp_challenge", "cp_challenge_400")):
            bb_node = ((aurc_root.get(tb_split) or {}).get("backbones")) or {}
            for bb in bb4:
                ref_a = (bb_node.get(bb) or {}).get("aurc_pp", {}).get("delta")
                if ref_a is not None and bb in aurc_splits[skey]["aurc"]:
                    _add_cmp("aurc_12cell", f"aurc::{skey}::{bb}", aurc_splits[skey]["aurc"][bb]["delta_pp"], float(ref_a))

        # 7d. 3-cell English BESSTIE S=5 sarcasm PR-AUC deltas (3 comparisons)
        bes_root = tb.get("besstie_english") or {}
        for mode in ("in_mixture", "google_to_reddit", "reddit_to_google"):
            ref_b = (bes_root.get(mode) or {}).get("sarcasm_pr_auc_pp", {}).get("delta")
            if ref_b is not None and mode in bes_pr:
                _add_cmp("besstie_3cell", f"besstie_sarc_pr::{mode}", bes_pr[mode]["delta_pp"], float(ref_b))

        # 7e. Post-freeze Controls + m=24 BH-FDR family (15 comparisons when mechanistic_controls_and_efficiency.json present)
        mc_path = summary_dir / "mechanistic_controls_and_efficiency.json"
        if mc_path.is_file():
            mc = json.loads(mc_path.read_text(encoding="utf-8"))
            ctrl_root = mc.get("matched_b1_asl_poolmid_and_mdeberta_s5_controls") or {}

            # B1+ASL+PoolMid (6 comparisons + m=24 BH-FDR family)
            b1_root = ctrl_root.get("b1_asl_poolmid_s3") or {}
            m24_pvals: dict[str, float] = {}
            for cname, bb in (("phobert_b1_asl_poolmid_s3", "phobert_base_v2"), ("mdeberta_b1_asl_poolmid_s3", "mdeberta_v3_base")):
                for skey in ("v1_test", "cp_random", "cp_challenge"):
                    sp_node = (b1_root.get(bb) or {}).get(skey) or {}
                    ref_d = ((sp_node.get("p6_v2_vs_b1_asl_poolmid") or {}).get("lex2_pr_auc_pp") or {}).get("delta")
                    rep_rec = (controls_out.get(cname) or {}).get(f"{skey}__ps_minus_ctrl_lex2")
                    if ref_d is not None and rep_rec is not None:
                        _add_cmp("controls_b1_asl", f"ctrl::{cname}::{skey}", rep_rec["delta_pp"], float(ref_d))
                    for model_c in ("p6_v2_vs_b1_asl_poolmid", "p5_v2_vs_b1_asl_poolmid", "p4_adapter_cue_vs_b1_asl_poolmid", "p4_flat_pool_mid_vs_b1_asl_poolmid"):
                        cid = f"{bb}::{skey}::{model_c}"
                        if model_c == "p6_v2_vs_b1_asl_poolmid" and cid in b1_asl_p6_pvals:
                            m24_pvals[cid] = b1_asl_p6_pvals[cid]
                        else:
                            pv = ((sp_node.get(model_c) or {}).get("lex2_pr_auc_pp") or {}).get("p_two_sided")
                            if pv is not None:
                                m24_pvals[cid] = float(pv)
            if len(m24_pvals) == 24:
                q_m24 = _bh_fdr_dict(m24_pvals)
                p6_keys = sorted(k for k in q_m24 if k.endswith("::p6_v2_vs_b1_asl_poolmid"))
                b1_asl_fdr["m24_four_model_family"] = {
                    "m": 24,
                    "n_p6_q_lt_005": sum(1 for k in p6_keys if q_m24[k] < 0.05),
                    "p6_vs_b1_asl_cells": {
                        k: {
                            "delta_pp": b1_asl_p6_deltas.get(k),
                            "p_two_sided": m24_pvals[k],
                            "bh_fdr_q": q_m24[k],
                        }
                        for k in p6_keys
                    },
                }

            # mDeBERTa S=5 & S=3 controls (9 comparisons)
            mdeb_s5 = ctrl_root.get("mdeberta_s5_controls") or {}
            mdeb_ng = ctrl_root.get("mdeberta_p5_no_gscale_s3") or {}
            for cname, node in [
                ("mdeberta_p4_flat_pool_mid_s5", mdeb_s5.get("p6_v2_vs_p4_flat_pool_mid_s5") or {}),
                ("mdeberta_p4_adapter_cue_s5", mdeb_s5.get("p6_v2_vs_p4_adapter_cue_s5") or {}),
                ("mdeberta_p5_no_gscale_s3", mdeb_ng.get("p6_v2_vs_p5_no_gscale") or {}),
            ]:
                for skey in ("v1_test", "cp_random", "cp_challenge"):
                    ref_m = ((node.get(skey) or {}).get("mean_pr_auc_pp") or {}).get("delta")
                    rep_rec = (controls_out.get(cname) or {}).get(f"{skey}__ps_minus_ctrl_mean_pr")
                    if ref_m is not None and rep_rec is not None:
                        _add_cmp("controls_mdeberta", f"ctrl::{cname}::{skey}", rep_rec["delta_pp"], float(ref_m))

            # 7e-bis. Extended S=10 stability, 1-factor P6_V2_NO_GSCALE S=3, and Qwen2.5-7B LoRA OOD (35 comparisons when present)
            ext_root = mc.get("mdeberta_gscale_1factor_s10_stability_and_qwen7b_lora_ood") or {}
            if s10_qwen_replay is not None and ext_root:
                ng_ref = ((ext_root.get("mdeberta_p6_v2_no_gscale_s3") or {}).get("p6_v2_vs_p6_v2_no_gscale")) or {}
                ng_rep = s10_qwen_replay.get("mdeberta_p6_v2_vs_p6_v2_no_gscale_s3") or {}
                for skey in ("v1_test", "cp_random", "cp_challenge"):
                    if skey in ng_rep and skey in ng_ref:
                        rm = (ng_ref[skey].get("mean_pr_auc_pp") or {}).get("delta")
                        rl = (ng_ref[skey].get("lex2_pr_auc_pp") or {}).get("delta")
                        if rm is not None:
                            _add_cmp("controls_gscale_1factor", f"p6_v2_vs_no_gscale::all6::{skey}", ng_rep[skey]["mean_pr_auc_delta_pp"], float(rm))
                        if rl is not None:
                            _add_cmp("controls_gscale_1factor", f"p6_v2_vs_no_gscale::lex2::{skey}", ng_rep[skey]["lex2_pr_auc_delta_pp"], float(rl))

                s10_ref = ((ext_root.get("mdeberta_s10_stability") or {}).get("p6_v2_vs_p4_adapter_cue_s10")) or {}
                s10_rep = s10_qwen_replay.get("mdeberta_s10_stability") or {}
                for skey in ("v1_test", "cp_random", "cp_challenge"):
                    rm = ((s10_ref.get(skey) or {}).get("mean_pr_auc_pp") or {}).get("delta")
                    if rm is not None and skey in s10_rep:
                        _add_cmp("controls_s10_stability", f"s10_ps_vs_adp::all6::{skey}", s10_rep[skey]["mean_pr_auc_delta_pp"], float(rm))
                ref_s10_aurc = (((s10_ref.get("v1_test_selective_polarity") or {}).get("polarity_aurc_pp")) or {}).get("delta")
                ref_s10_ratio = (((s10_ref.get("variance_stability_s10") or {}).get("v1_test_aurc_pp")) or {}).get("sd_ratio_b_over_a")
                rep_stab = s10_rep.get("v1_test_aurc_stability") or {}
                if ref_s10_aurc is not None and "mean_delta_pp" in rep_stab:
                    _add_cmp("controls_s10_stability", "s10_ps_vs_adp::v1_test_aurc_delta", rep_stab["mean_delta_pp"], float(ref_s10_aurc))
                if ref_s10_ratio is not None and "sd_ratio_b_over_a" in rep_stab:
                    _add_cmp("controls_s10_stability", "s10_ps_vs_adp::v1_test_aurc_sd_ratio", rep_stab["sd_ratio_b_over_a"], float(ref_s10_ratio), unit="ratio")

                qw_ref = ((ext_root.get("qwen25_7b_lora_ood") or {}).get("contrasts_s5_mean_vs_qwen_s1")) or {}
                qw_rep = s10_qwen_replay.get("qwen25_7b_lora_s1_vs_pragsplit_s5") or {}
                for bb in bb4:
                    qnode = qw_ref.get(f"{bb}_p6_v2_s5_vs_qwen25_7b_lora_s1") or {}
                    rnode = qw_rep.get(bb) or {}
                    for skey in ("v1_test", "cp_random", "cp_challenge"):
                        ra = ((qnode.get(skey) or {}).get("mean_pr_auc_pp") or {}).get("delta")
                        rl = ((qnode.get(skey) or {}).get("lex2_pr_auc_pp") or {}).get("delta")
                        if ra is not None and skey in rnode:
                            _add_cmp("qwen7b_lora_ood_24cell", f"ps_vs_qwen7b::all6::{bb}::{skey}", rnode[skey]["all6_delta_pp"], float(ra))
                        if rl is not None and skey in rnode:
                            _add_cmp("qwen7b_lora_ood_24cell", f"ps_vs_qwen7b::lex2::{bb}::{skey}", rnode[skey]["lex2_delta_pp"], float(rl))

        # 7f. Transported v1/dev-frozen confidence threshold selective error deltas (36 comparisons when calibration_parity_and_em.json & dev NPZ present)
        cal_path = summary_dir / "calibration_parity_and_em.json"
        if dev_transport is not None and cal_path.is_file():
            cal_json = json.loads(cal_path.read_text(encoding="utf-8"))
            dt_splits = ((cal_json.get("dev_threshold_transport_s5") or {}).get("splits")) or {}
            for skey in ("v1_test", "cp_random", "cp_challenge"):
                sp_bbs = (dt_splits.get(skey) or {}).get("backbones") or {}
                for bb in bb4:
                    for cov_k in ("cov_70", "cov_80", "cov_90"):
                        ref_err = (((sp_bbs.get(bb) or {}).get(cov_k) or {}).get("realized_selective_error") or {}).get("delta_pp")
                        rep_err = ((((dev_transport.get("backbones") or {}).get(bb) or {}).get(cov_k) or {}).get(skey) or {}).get("delta_selective_err_pp")
                        if ref_err is not None and rep_err is not None:
                            _add_cmp("dev_threshold_transport_36cell", f"dev_thresh::{skey}::{bb}::{cov_k}", float(rep_err), float(ref_err))

        max_diff = max((d["abs_diff_pp"] for d in diffs), default=float("inf"))
        mismatches = [d for d in diffs if d["abs_diff_pp"] > tol_pp]
        worst_5 = sorted(diffs, key=lambda d: -d["abs_diff_pp"])[:5]
        enough = len(diffs) >= int(min_comparisons)
        cc_pass = bool(enough and len(mismatches) == 0 and max_diff <= tol_pp)
        cross_check = {
            "checked": True,
            "n_comparisons": len(diffs),
            "min_required_comparisons": int(min_comparisons),
            "tol_pp": float(tol_pp),
            "max_abs_diff_pp": round(max_diff, 4) if diffs else None,
            "n_mismatches": len(mismatches),
            "pass": cc_pass,
            "by_family_counts": by_family,
            "mismatches": mismatches,
            "worst_5_items": worst_5,
            "items": diffs,
        }

        if n_resamples >= 5000 and str(man.get("schema_version", "")).startswith("synthetic") is False:
            failed_counts = {
                k: {"expected": exp, "replayed": headline_counts[k]}
                for k, exp in EXPECTED_HEADLINE_COUNTS_10K.items()
                if headline_counts.get(k) != exp
            }
            headline_assertions = {
                "checked": True,
                "pass": len(failed_counts) == 0,
                "expected": EXPECTED_HEADLINE_COUNTS_10K,
                "mismatches": failed_counts,
            }
        else:
            headline_assertions = {
                "checked": False,
                "reason": resolution_warning or "Skipped on synthetic manifest.",
            }

    recomputed_block: dict[str, Any] = {
        "headline_counts": headline_counts,
        "lex2_18cell": lex2_18,
        "eval4_18cell": eval4_18,
        "cp_brier_8cell": cp_brier_8,
        "selective_polarity_aurc_eaurc": aurc_splits,
        "besstie_s5": {"sarcasm_pr_auc_pp": bes_pr, "sarcasm_pos_f1_pp": bes_f1, "sarcasm_brier": bes_br},
        "controls_replay": controls_out,
        "b1_asl_poolmid_bh_fdr": b1_asl_fdr,
    }
    if dev_transport is not None:
        recomputed_block["dev_threshold_transport"] = dev_transport
    if s10_qwen_replay is not None:
        recomputed_block["s10_gscale_and_qwen7b_replay"] = s10_qwen_replay

    matched_block: dict[str, Any] = {
        "summary_cross_check": cross_check,
        "headline_count_assertions": headline_assertions,
    }

    return {
        "schema_version": man.get("schema_version"),
        "n_resamples": int(n_resamples),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "resolution_warning": resolution_warning,
        "recomputed": recomputed_block,
        "matched_to_published_values": matched_block,
        # Top-level compatibility aliases
        "headline_counts": headline_counts,
        "lex2_18cell": lex2_18,
        "eval4_18cell": eval4_18,
        "cp_brier_8cell": cp_brier_8,
        "selective_polarity_aurc_eaurc": aurc_splits,
        "besstie_s5": recomputed_block["besstie_s5"],
        "controls_replay": controls_out,
        "b1_asl_poolmid_bh_fdr": b1_asl_fdr,
        "summary_cross_check": cross_check,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Independently replay frozen primary and control contrasts from ID-only predictions_replay/.")
    ap.add_argument("--replay-dir", type=Path, required=True, help="Path to PragSplit_Data/predictions_replay directory.")
    ap.add_argument("--summary-dir", type=Path, default=None, help="Optional path to PragSplit_Data/results_summary for cross-checking.")
    ap.add_argument("--n-resamples", type=int, default=10000, help="Number of hierarchical bootstrap resamples (default: 10000).")
    ap.add_argument("--seed", type=int, default=20261206, help="RNG seed (default: 20261206).")
    ap.add_argument("--min-comparisons", type=int, default=40, help="Minimum required cross-check comparisons when --summary-dir is given (default: 40).")
    ap.add_argument("--tol-pp", type=float, default=0.05, help="Maximum allowed absolute difference in pp (default: 0.05).")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write full JSON replay report.")
    args = ap.parse_args()

    res = replay_all(
        args.replay_dir,
        summary_dir=args.summary_dir,
        n_resamples=args.n_resamples,
        seed=args.seed,
        min_comparisons=args.min_comparisons,
        tol_pp=args.tol_pp,
    )
    cc_compact = {k: v for k, v in res["summary_cross_check"].items() if k != "items"}
    summary_stdout = {
        "n_resamples": res["n_resamples"],
        "elapsed_sec": res["elapsed_sec"],
        "resolution_warning": res["resolution_warning"],
        "recomputed": {
            "headline_counts": res["headline_counts"],
            "b1_asl_poolmid_bh_fdr": res["b1_asl_poolmid_bh_fdr"],
            "dev_threshold_transport_replayed": "dev_threshold_transport" in res["recomputed"],
            "s10_gscale_and_qwen7b_replayed": "s10_gscale_and_qwen7b_replay" in res["recomputed"],
            "s10_aurc_stability_summary": ((res["recomputed"].get("s10_gscale_and_qwen7b_replay") or {}).get("mdeberta_s10_stability") or {}).get("v1_test_aurc_stability"),
        },
        "matched_to_published_values": {
            "summary_cross_check": cc_compact,
            "headline_count_assertions": res["matched_to_published_values"]["headline_count_assertions"],
        },
        "summary_cross_check": cc_compact,
    }
    print(json.dumps(summary_stdout, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote full replay report to {args.out_json}")
    if res["summary_cross_check"].get("checked") and not res["summary_cross_check"].get("pass"):
        raise SystemExit(2)
    ha = res["matched_to_published_values"]["headline_count_assertions"]
    if ha.get("checked") and not ha.get("pass"):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
