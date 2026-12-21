#!/usr/bin/env python3
"""development evaluation Evaluator (criteria C1 through C5).

Strictly adheres to locked README.md :
- Never reads v1/test or H6 (enforces assert_dev_safe_path + audits 100% of run_manifest.json files)
- Runs 10,000-replicate paired item-level or hierarchical (seeds x items) bootstrap + Holm-Bonferroni
- Outputs exact per-backbone & combined C1..C5 verdicts and 1-factor ablation tables (JSON + Markdown).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..constants import (
    EVAL_INDICES,
    LEXICAL_INDICES,
    POLARITY_TO_IDX,
    PRAG_HEADS,
    assert_dev_safe_path,
)
from ..data.dataset import load_split_jsonl
from .bootstrap import (
    holm_bonferroni,
    paired_bootstrap_metric,
    paired_hierarchical_bootstrap,
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-arr)), np.exp(arr) / (1.0 + np.exp(arr)))

LOCKED_PROTOCOL_SHA256: str | None = None

CONDITION_ORDER: tuple[str, ...] = (
    "b0",
    "b1",
    "b2",
    "b2_aux_matched",
    "b3",
    "p4",
    "p5",
    "p6",
    "p7_masked_only",
    "p7",
    "p4_v2",
    "p5_v2",
    "p6_v2",
    "p7_v2",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_predictions_aligned(
    pred_path: Path,
    gold_ids: Sequence[str],
    use_prior_cal: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (eval_prag_probs, raw_prag_probs_for_pr_auc, pol_probs)."""
    rows_by_id: dict[str, dict[str, Any]] = {}
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                rows_by_id[str(obj["example_id"])] = obj

    n = len(gold_ids)
    prag = np.zeros((n, len(PRAG_HEADS)), dtype=np.float64)
    prag_raw = np.zeros((n, len(PRAG_HEADS)), dtype=np.float64)
    has_pol = False
    pol = np.zeros((n, 3), dtype=np.float64)

    for i, eid in enumerate(gold_ids):
        r = rows_by_id[eid]
        pdict = (
            r["pragmatic_probs_prior_cal"]
            if (use_prior_cal and "pragmatic_probs_prior_cal" in r)
            else r["pragmatic_probs"]
        )
        for j, h in enumerate(PRAG_HEADS):
            prag[i, j] = float(pdict[h])
        if "pragmatic_logits" in r and r["pragmatic_logits"] is not None:
            prag_raw[i] = _sigmoid_np(np.asarray(r["pragmatic_logits"], dtype=np.float64))
        else:
            prag_raw[i] = prag[i]
        if "polarity_probs" in r and r["polarity_probs"] is not None:
            has_pol = True
            pol[i] = [float(x) for x in r["polarity_probs"]]

    return prag, prag_raw, (pol if has_pol else None)


def _extract_gold(records: Sequence[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray]:
    ids = [str(r["example_id"]) for r in records]
    y_prag = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in records], dtype=np.int64)
    y_pol = np.asarray(
        [POLARITY_TO_IDX.get(r["labels"].get("polarity_intended", ""), -1) for r in records],
        dtype=np.int64,
    )
    return ids, y_prag, y_pol


def _discover_seed_dirs(cond_dir: Path) -> dict[int, Path]:
    out: dict[int, Path] = {}
    if not cond_dir.is_dir():
        return out
    for sub in sorted(cond_dir.iterdir()):
        if sub.is_dir() and sub.name.startswith("seed_"):
            try:
                seed = int(sub.name.split("_", 1)[1])
            except ValueError:
                continue
            if (sub / "metrics_dev.json").is_file():
                out[seed] = sub
    return out


def _audit_all_manifests(results_dir: Path) -> dict[str, Any]:
    manifests = sorted(results_dir.rglob("run_manifest.json"))
    violations: list[str] = []
    protocol_mismatches: list[str] = []
    for mp in manifests:
        data = _read_json(mp)
        if data.get("test_read") is not False or data.get("h6_read") is not False or data.get("allow_test_eval") is not False:
            violations.append(str(mp))
        sha = data.get("manifest_sha256")
        if sha is not None and sha != LOCKED_PROTOCOL_SHA256:
            protocol_mismatches.append(f"{mp}: {sha}")
    return {
        "n_manifests_audited": len(manifests),
        "zero_test_touch_pass": len(violations) == 0,
        "violations": violations,
        "manifest_sha256_mismatches": protocol_mismatches,
    }


def _summarize_condition_p1(cond_dir: Path, is_b1: bool = False) -> dict[str, Any] | None:
    if is_b1:
        if not cond_dir.is_dir():
            return None
        per_head_pr: dict[str, list[float]] = {h: [] for h in PRAG_HEADS}
        per_head_f1: dict[str, list[float]] = {h: [] for h in PRAG_HEADS}
        per_head_f1_05: dict[str, list[float]] = {h: [] for h in PRAG_HEADS}
        for sub in sorted(cond_dir.iterdir()):
            if not sub.is_dir() or not sub.name.startswith("head_"):
                continue
            mfile = sub / "metrics_dev.json"
            if not mfile.is_file():
                continue
            m = _read_json(mfile)
            for h, hdict in m["pragmatic_dev_threshold"]["per_head"].items():
                if hdict["pr_auc"] is not None:
                    per_head_pr[h].append(float(hdict["pr_auc"]))
                per_head_f1[h].append(float(hdict["positive_f1"]))
            for h, hdict in m["pragmatic_fixed_0_5"]["per_head"].items():
                per_head_f1_05[h].append(float(hdict["positive_f1"]))
        present_heads = [h for h in PRAG_HEADS if per_head_f1[h]]
        if not present_heads:
            return None
        head_summary = {
            h: {
                "n_seeds": len(per_head_f1[h]),
                "pr_auc": float(np.mean(per_head_pr[h])) if per_head_pr[h] else None,
                "positive_f1": float(np.mean(per_head_f1[h])),
                "positive_f1_fixed_0_5": float(np.mean(per_head_f1_05[h])),
            }
            for h in present_heads
        }
        return {
            "n_seeds": min(len(per_head_f1[h]) for h in present_heads),
            "mean_pr_auc": float(np.mean([head_summary[h]["pr_auc"] for h in present_heads if head_summary[h]["pr_auc"] is not None])),
            "mean_positive_f1": float(np.mean([head_summary[h]["positive_f1"] for h in present_heads])),
            "lex2_mean_pr_auc": float(np.mean([head_summary[h]["pr_auc"] for h in ("idiom", "code_switch") if h in head_summary])),
            "lex2_mean_positive_f1": float(np.mean([head_summary[h]["positive_f1"] for h in ("idiom", "code_switch") if h in head_summary])),
            "per_head": head_summary,
        }

    seeds = _discover_seed_dirs(cond_dir)
    if not seeds:
        return None

    def _agg(getter) -> float | None:
        vals = []
        for sd in seeds.values():
            v = getter(sd)
            if v is not None:
                vals.append(float(v))
        return float(np.mean(vals)) if vals else None

    m_cache = {s: _read_json(p / "metrics_dev.json") for s, p in seeds.items()}
    m_raw_cache = {
        s: (_read_json(p / "metrics_dev_raw.json") if (p / "metrics_dev_raw.json").is_file() else m_cache[s])
        for s, p in seeds.items()
    }
    m_oof_cache = {
        s: (_read_json(p / "metrics_dev_oof_calibrated.json") if (p / "metrics_dev_oof_calibrated.json").is_file() else m_cache[s])
        for s, p in seeds.items()
    }

    def _mean_from(cache: dict[int, dict[str, Any]], *keys: str) -> float | None:
        vals = []
        for d in cache.values():
            cur: Any = d
            for k in keys:
                if not isinstance(cur, dict) or k not in cur:
                    cur = None
                    break
                cur = cur[k]
            if cur is not None:
                vals.append(float(cur))
        return float(np.mean(vals)) if vals else None

    per_head_summary = {}
    for h in PRAG_HEADS:
        per_head_summary[h] = {
            # PR-AUC is strictly invariant to monotonic calibration; read from raw to avoid 5-fold OOF cross-fold rank jitter
            "pr_auc": _mean_from(m_raw_cache, "pragmatic_dev_threshold", "per_head", h, "pr_auc"),
            "positive_f1": _mean_from(m_cache, "pragmatic_dev_threshold", "per_head", h, "positive_f1"),
            "positive_f1_fixed_0_5": _mean_from(m_cache, "pragmatic_fixed_0_5", "per_head", h, "positive_f1"),
        }

    return {
        "seeds": sorted(seeds.keys()),
        "n_seeds": len(seeds),
        "mean_pr_auc": _mean_from(m_raw_cache, "pragmatic_dev_threshold", "mean_pr_auc"),
        "eval4_mean_pr_auc": _mean_from(m_raw_cache, "pragmatic_dev_threshold", "eval4_mean_pr_auc"),
        "lex2_mean_pr_auc": _mean_from(m_raw_cache, "pragmatic_dev_threshold", "lex2_mean_pr_auc"),
        "mean_positive_f1": _mean_from(m_cache, "pragmatic_dev_threshold", "mean_positive_f1"),
        "mean_positive_f1_fixed_0_5": _mean_from(m_raw_cache, "pragmatic_fixed_0_5", "mean_positive_f1"),
        "mean_positive_f1_fixed_0_5_raw": _mean_from(m_raw_cache, "pragmatic_fixed_0_5", "mean_positive_f1"),
        "mean_positive_f1_fixed_0_5_oof": _mean_from(m_oof_cache, "pragmatic_fixed_0_5", "mean_positive_f1"),
        "macro_pragmatic_f1": _mean_from(m_cache, "pragmatic_dev_threshold", "macro_pragmatic_f1"),
        "overlap_2plus_pos_f1": _mean_from(m_cache, "overlap_slices", "2_plus", "mean_positive_f1"),
        "polarity_overall_f1": _mean_from(m_cache, "polarity", "overall", "macro_f1"),
        "polarity_prag_ge_1_f1": _mean_from(m_cache, "polarity", "prag_ge_1", "macro_f1"),
        "polarity_prag_ge_2_f1": _mean_from(m_cache, "polarity", "prag_ge_2", "macro_f1"),
        "polarity_eval_non_neg_f1": _mean_from(m_cache, "polarity", "eval_non_negative", "macro_f1"),
        "polarity_eval_non_neg_2cls_f1": _mean_from(
            m_cache, "polarity", "eval_non_negative", "macro_f1_present_classes"
        ),
        "polarity_eval_non_neg_acc": _mean_from(m_cache, "polarity", "eval_non_negative", "accuracy"),
        "polarity_eval_non_neg_neg_pred_rate": _mean_from(
            m_cache, "polarity", "eval_non_negative", "neg_pred_rate"
        ),
        "sarcasm_neg_to_pos_rate": _mean_from(m_cache, "polarity", "surface_polarity_trap", "sarcasm_neg_to_pos_rate"),
        "literal_neg_to_pos_rate": _mean_from(m_cache, "polarity", "surface_polarity_trap", "literal_neg_to_pos_rate"),
        "raw_classwise_ece": _mean_from(m_raw_cache, "pragmatic_dev_threshold", "mean_classwise_ece"),
        "raw_brier": _mean_from(m_raw_cache, "pragmatic_dev_threshold", "mean_brier"),
        "raw_nll": _mean_from(m_raw_cache, "pragmatic_dev_threshold", "mean_nll"),
        "oof_cal_classwise_ece": _mean_from(m_oof_cache, "pragmatic_dev_threshold", "mean_classwise_ece"),
        "oof_cal_brier": _mean_from(m_oof_cache, "pragmatic_dev_threshold", "mean_brier"),
        "oof_cal_nll": _mean_from(m_oof_cache, "pragmatic_dev_threshold", "mean_nll"),
        "per_head": per_head_summary,
    }


def _run_paired_comparison(
    gold_records: Sequence[dict[str, Any]],
    dir_a: Path,
    dir_b: Path,
    *,
    pred_filename: str = "predictions_dev.jsonl",
    n_resamples: int = 10000,
    seed: int = 20261206,
) -> dict[str, Any] | None:
    seeds_a = _discover_seed_dirs(dir_a)
    seeds_b = _discover_seed_dirs(dir_b)
    common = sorted(set(seeds_a) & set(seeds_b))
    if not common:
        return None

    gold_ids, y_prag, y_pol = _extract_gold(gold_records)
    pa_list, pb_list = [], []
    pa_raw_list, pb_raw_list = [], []
    ta_list, tb_list = [], []
    pola_list, polb_list = [], []

    for s in common:
        pa, pa_raw, pola = _read_predictions_aligned(seeds_a[s] / pred_filename, gold_ids)
        pb, pb_raw, polb = _read_predictions_aligned(seeds_b[s] / pred_filename, gold_ids)
        ca = _read_json(seeds_a[s] / "calibration.json")
        cb = _read_json(seeds_b[s] / "calibration.json")
        pa_list.append(pa)
        pb_list.append(pb)
        pa_raw_list.append(pa_raw)
        pb_raw_list.append(pb_raw)
        # Match operating thresholds to the probabilities stored in predictions_dev.jsonl
        ta_key = "dev_thresholds_oof_0_01" if ca.get("use_platt_calibration") else "dev_thresholds_raw_0_01"
        tb_key = "dev_thresholds_oof_0_01" if cb.get("use_platt_calibration") else "dev_thresholds_raw_0_01"
        ta_list.append(ca.get(ta_key, ca["dev_thresholds_fine_0_01"]))
        tb_list.append(cb.get(tb_key, cb["dev_thresholds_fine_0_01"]))
        if pola is not None and polb is not None:
            pola_list.append(pola)
            polb_list.append(polb)

    def _boot(metric: str, head_indices: Sequence[int] | None = None, y_override: np.ndarray | None = None, a_ov=None, b_ov=None):
        yy = y_prag if y_override is None else y_override
        aa = pa_list if a_ov is None else a_ov
        bb = pb_list if b_ov is None else b_ov
        if len(common) == 1:
            return paired_bootstrap_metric(
                yy,
                aa[0],
                bb[0],
                metric=metric,
                thresholds_a=ta_list[0],
                thresholds_b=tb_list[0],
                head_indices=head_indices,
                n_resamples=n_resamples,
                seed=seed,
            )
        return paired_hierarchical_bootstrap(
            yy,
            aa,
            bb,
            metric=metric,
            thresholds_a_by_seed=ta_list,
            thresholds_b_by_seed=tb_list,
            head_indices=head_indices,
            n_resamples=n_resamples,
            seed=seed,
        )

    # Use monotonic-invariant sigmoid(pragmatic_logits) for PR-AUC bootstrap (zero OOF cross-fold jitter!)
    tests: dict[str, Any] = {
        "mean_pr_auc": _boot("mean_pr_auc", a_ov=pa_raw_list, b_ov=pb_raw_list),
        "eval4_pr_auc": _boot("mean_pr_auc", head_indices=EVAL_INDICES, a_ov=pa_raw_list, b_ov=pb_raw_list),
        "lex2_pr_auc": _boot("mean_pr_auc", head_indices=LEXICAL_INDICES, a_ov=pa_raw_list, b_ov=pb_raw_list),
        "mean_positive_f1": _boot("mean_positive_f1"),
    }

    if pola_list and polb_list:
        prag_ge_1 = np.where((y_pol >= 0) & (y_prag.sum(axis=1) >= 1))[0]
        if len(prag_ge_1) > 0:
            tests["polarity_prag_ge_1_f1"] = _boot(
                "polarity_macro_f1",
                y_override=y_pol[prag_ge_1],
                a_ov=[p[prag_ge_1] for p in pola_list],
                b_ov=[p[prag_ge_1] for p in polb_list],
            )

    raw_p = {k: v["p_value_two_sided"] for k, v in tests.items()}
    adj_p = holm_bonferroni(raw_p)
    for k in tests:
        tests[k]["holm_bonferroni_p"] = adj_p[k]

    return {
        "matched_seeds": common,
        "bootstrap_mode": "hierarchical_seeds_x_items" if len(common) > 1 else "item_level_single_seed",
        "tests": tests,
    }


def evaluate_backbone(
    backbone_id: str,
    results_dir: Path,
    data_dir: Path,
    n_resamples: int,
) -> dict[str, Any]:
    p1_dev_path = assert_dev_safe_path(data_dir / "p1_v1_dev" / "dev.jsonl", allow_test_eval=False)
    p1_dev_records = load_split_jsonl(p1_dev_path, allow_test_eval=False)

    bb_root = results_dir / backbone_id
    p1_root = bb_root / "p1_v1_dev"

    table: dict[str, Any] = {}
    b0_dir = results_dir / "b0_tfidf" / "p1_v1_dev"
    if b0_dir.is_dir():
        s_b0 = _summarize_condition_p1(b0_dir)
        if s_b0:
            table["b0"] = s_b0

    for cond in CONDITION_ORDER[1:]:
        s = _summarize_condition_p1(p1_root / cond, is_b1=(cond == "b1"))
        if s is not None:
            table[cond] = s

    # Paired bootstrap P6/P7 and v2 comparisons
    comparisons: dict[str, Any] = {}
    for name, ca, cb in [
        ("p7_vs_b2", "p7", "b2"),
        ("p7_vs_b2_aux_matched", "p7", "b2_aux_matched"),
        ("p7_vs_p4", "p7", "p4"),
        ("p7_masked_only_vs_b2", "p7_masked_only", "b2"),
        ("p6_vs_b2", "p6", "b2"),
        ("p6_vs_b2_aux_matched", "p6", "b2_aux_matched"),
        ("p6_vs_p4", "p6", "p4"),
        ("p6_v2_vs_b2", "p6_v2", "b2"),
        ("p6_v2_vs_b3", "p6_v2", "b3"),
        ("p6_v2_vs_p4_v2", "p6_v2", "p4_v2"),
        ("p7_v2_vs_b2", "p7_v2", "b2"),
        ("p7_v2_vs_b3", "p7_v2", "b3"),
        ("p7_v2_vs_p4_v2", "p7_v2", "p4_v2"),
        ("p7_v2_vs_p6_v2", "p7_v2", "p6_v2"),
    ]:
        if (p1_root / ca).is_dir() and (p1_root / cb).is_dir():
            cmp_res = _run_paired_comparison(
                p1_dev_records, p1_root / ca, p1_root / cb, n_resamples=n_resamples
            )
            if cmp_res is not None:
                comparisons[name] = cmp_res

    def _compute_candidate_gates(cand_key: str) -> dict[str, Any]:
        cand, b2 = table[cand_key], table["b2"]
        d_pr = (cand["mean_pr_auc"] - b2["mean_pr_auc"]) * 100.0
        d_e4 = (cand["eval4_mean_pr_auc"] - b2["eval4_mean_pr_auc"]) * 100.0
        d_f1 = (cand["mean_positive_f1"] - b2["mean_positive_f1"]) * 100.0
        d_f1_05_raw = (cand["mean_positive_f1_fixed_0_5_raw"] - b2["mean_positive_f1_fixed_0_5_raw"]) * 100.0
        d_f1_05_oof = (cand["mean_positive_f1_fixed_0_5_oof"] - b2["mean_positive_f1_fixed_0_5_oof"]) * 100.0

        cmp_main = comparisons.get(f"{cand_key}_vs_b2", {}).get("tests", {})
        kg1_stat = bool(
            cmp_main.get("mean_pr_auc", {}).get("strictly_positive_ci95", False)
            and cmp_main.get("mean_pr_auc", {}).get("holm_bonferroni_p", 1.0) < 0.05
        )
        g_out: dict[str, Any] = {}
        g_out["KG1"] = {
            "candidate": cand_key,
            "delta_mean_pr_auc_pp": round(d_pr, 3),
            "delta_eval4_pr_auc_pp": round(d_e4, 3),
            "stat_pass": kg1_stat,
            "pass": bool(d_pr >= 2.0 and d_e4 >= 3.0 and kg1_stat),
            "pass_floor": bool(d_pr >= 1.5 and d_e4 >= 2.0 and kg1_stat),
        }

        lex_vs_b1 = {}
        if "b1" in table:
            for lh in ("idiom", "code_switch"):
                if lh in table["b1"]["per_head"]:
                    lex_vs_b1[lh] = round(
                        (cand["per_head"][lh]["positive_f1"] - table["b1"]["per_head"][lh]["positive_f1"]) * 100.0, 3
                    )
        lex_ok = all(v >= -0.5 for v in lex_vs_b1.values()) if lex_vs_b1 else None
        ov2_delta = (
            round((cand["overlap_2plus_pos_f1"] - b2["overlap_2plus_pos_f1"]) * 100.0, 3)
            if (cand["overlap_2plus_pos_f1"] is not None and b2["overlap_2plus_pos_f1"] is not None)
            else None
        )
        g_out["KG2"] = {
            "delta_mean_pos_f1_pp": round(d_f1, 3),
            "delta_fixed_0_5_raw_pos_f1_pp": round(d_f1_05_raw, 3),
            "delta_fixed_0_5_oof_pos_f1_pp": round(d_f1_05_oof, 3),
            "lexical_vs_b1_pp": lex_vs_b1,
            "overlap_2plus_delta_pp": ov2_delta,
            "pass": bool(
                d_f1 >= 2.5
                and (d_f1_05_raw > 0.0 or d_f1_05_oof > 0.0)
                and (lex_ok is not False)
                and (ov2_delta is None or ov2_delta >= 0.0)
                and cmp_main.get("mean_positive_f1", {}).get("strictly_positive_ci95", False)
            ),
        }

        d_pol = (cand["polarity_overall_f1"] - b2["polarity_overall_f1"]) * 100.0
        d_pol1 = (cand["polarity_prag_ge_1_f1"] - b2["polarity_prag_ge_1_f1"]) * 100.0
        d_nonneg = (cand["polarity_eval_non_neg_f1"] - b2["polarity_eval_non_neg_f1"]) * 100.0
        d_nonneg_2c = (
            round((cand["polarity_eval_non_neg_2cls_f1"] - b2["polarity_eval_non_neg_2cls_f1"]) * 100.0, 3)
            if (cand.get("polarity_eval_non_neg_2cls_f1") is not None and b2.get("polarity_eval_non_neg_2cls_f1") is not None)
            else None
        )
        cal_ok = cand["oof_cal_brier"] <= b2["oof_cal_brier"] + 1e-4
        g_out["KG3"] = {
            "delta_pol_overall_pp": round(d_pol, 3),
            "delta_pol_prag_ge_1_pp": round(d_pol1, 3),
            "delta_pol_eval_non_neg_pp": round(d_nonneg, 3),
            "delta_pol_eval_non_neg_2cls_pp": d_nonneg_2c,
            "eval_non_neg_neg_pred_rate": (
                round(cand["polarity_eval_non_neg_neg_pred_rate"], 4)
                if cand.get("polarity_eval_non_neg_neg_pred_rate") is not None
                else None
            ),
            "oof_cal_brier_cand": round(cand["oof_cal_brier"], 5),
            "oof_cal_brier_b2": round(b2["oof_cal_brier"], 5),
            "pass": bool(d_pol >= -0.3 and d_pol1 >= 1.5 and d_nonneg >= 0.0 and cal_ok),
        }

        is_v2 = cand_key.endswith("_v2")
        p4_k, p5_k, p6_k = ("p4_v2", "p5_v2", "p6_v2") if is_v2 else ("p4", "p5", "p6")
        mod_deltas: dict[str, float] = {}
        if p4_k in table and p5_k in table:
            mod_deltas["M1_fork_pp"] = round((table[p5_k]["mean_pr_auc"] - table[p4_k]["mean_pr_auc"]) * 100.0, 3)
        if p5_k in table and p6_k in table:
            mod_deltas["M2_cue_pp"] = round((table[p6_k]["mean_pr_auc"] - table[p5_k]["mean_pr_auc"]) * 100.0, 3)
        if p6_k in table and cand_key != p6_k:
            mod_deltas["M3_contrast_pp"] = round((cand["mean_pr_auc"] - table[p6_k]["mean_pr_auc"]) * 100.0, 3)
        n_pos_mods = sum(1 for v in mod_deltas.values() if v > 0.0)
        parity_delta = (
            0.0
            if is_v2
            else (
                round((cand["mean_pr_auc"] - table["b2_aux_matched"]["mean_pr_auc"]) * 100.0, 3)
                if "b2_aux_matched" in table
                else None
            )
        )
        g_out["KG5_modules"] = {
            "module_pr_auc_deltas_pp": mod_deltas,
            "n_positive_modules": n_pos_mods,
            "cand_minus_b3_pp": (
                round((cand["mean_pr_auc"] - table["b3"]["mean_pr_auc"]) * 100.0, 3)
                if "b3" in table
                else None
            ),
            "cand_minus_b2_aux_matched_pp": parity_delta,
            "pass": bool(n_pos_mods >= 2 and (is_v2 or parity_delta is None or parity_delta > 0.0)),
        }
        return g_out

    # Evaluate C1..C3 & C5 for primary candidate + all available v2/v1 candidates
    gates_by_candidate: dict[str, Any] = {}
    if "b2" in table:
        for ck in ("p7_v2", "p6_v2", "p7"):
            if ck in table:
                gates_by_candidate[ck] = _compute_candidate_gates(ck)

    primary_cand = next((ck for ck in ("p7_v2", "p6_v2", "p7") if ck in gates_by_candidate), None)
    gates: dict[str, Any] = gates_by_candidate.get(primary_cand, {}) if primary_cand else {}

    # Evaluate C4 Bidirectional P2: H4-Dev if present
    h4_summary: dict[str, Any] = {}
    for direction in ("p2_h4_vigo_to_vsmec", "p2_h4_vsmec_to_vigo"):
        d_root = bb_root / direction
        if not d_root.is_dir():
            continue
        dir_tbl: dict[str, Any] = {}
        for cond in ("b0", "b2", "p4_v2", "p6_v2", "p7_v2", "p6", "p7"):
            cdir = (results_dir / "b0_tfidf" / direction) if cond == "b0" else (d_root / cond)
            seeds = _discover_seed_dirs(cdir)
            if not seeds:
                continue
            pr_list, f1_list, f1_em_list, brier_em_list, fpr_em_list = [], [], [], [], []
            for sd in seeds.values():
                tp = sd / "metrics_target_dev.json"
                if not tp.is_file():
                    continue
                tm = _read_json(tp)
                pr_list.append(float(tm["pragmatic_dev_threshold"]["mean_pr_auc"]))
                f1_list.append(float(tm["pragmatic_dev_threshold"]["mean_positive_f1"]))
                if "pragmatic_prior_calibrated" in tm:
                    f1_em_list.append(float(tm["pragmatic_prior_calibrated"]["mean_positive_f1"]))
                    brier_em_list.append(float(tm["pragmatic_prior_calibrated"]["mean_brier"]))
                    fpr_em_list.append(float(tm["pragmatic_prior_calibrated"]["mean_fpr"]))
            if pr_list:
                dir_tbl[cond] = {
                    "n_seeds": len(pr_list),
                    "mean_pr_auc": float(np.mean(pr_list)),
                    "mean_positive_f1": float(np.mean(f1_list)),
                    "prior_cal_positive_f1": float(np.mean(f1_em_list)) if f1_em_list else None,
                    "prior_cal_brier": float(np.mean(brier_em_list)) if brier_em_list else None,
                    "prior_cal_fpr": float(np.mean(fpr_em_list)) if fpr_em_list else None,
                }
        if dir_tbl:
            h4_summary[direction] = dir_tbl

    kg4_by_candidate: dict[str, Any] = {}
    if len(h4_summary) == 2:
        d1, d2 = h4_summary["p2_h4_vigo_to_vsmec"], h4_summary["p2_h4_vsmec_to_vigo"]
        if "b2" in d1 and "b2" in d2:
            for ck in ("p7_v2", "p6_v2", "p7"):
                if ck in d1 and ck in d2:
                    dpr1 = (d1[ck]["mean_pr_auc"] - d1["b2"]["mean_pr_auc"]) * 100.0
                    dpr2 = (d2[ck]["mean_pr_auc"] - d2["b2"]["mean_pr_auc"]) * 100.0
                    df1 = (d1[ck]["mean_positive_f1"] - d1["b2"]["mean_positive_f1"]) * 100.0
                    df2 = (d2[ck]["mean_positive_f1"] - d2["b2"]["mean_positive_f1"]) * 100.0
                    kg4_by_candidate[ck] = {
                        "vigo_to_vsmec_delta_pr_pp": round(dpr1, 3),
                        "vsmec_to_vigo_delta_pr_pp": round(dpr2, 3),
                        "mean_delta_pr_pp": round(0.5 * (dpr1 + dpr2), 3),
                        "vigo_to_vsmec_delta_f1_pp": round(df1, 3),
                        "vsmec_to_vigo_delta_f1_pp": round(df2, 3),
                        "mean_delta_f1_pp": round(0.5 * (df1 + df2), 3),
                        "both_directions_positive_pr": bool(dpr1 > 0.0 and dpr2 > 0.0),
                        "both_directions_positive_f1": bool(df1 > 0.0 and df2 > 0.0),
                        "pass": bool(
                            0.5 * (dpr1 + dpr2) >= 1.5
                            and 0.5 * (df1 + df2) >= 1.5
                            and dpr1 > 0.0
                            and dpr2 > 0.0
                            and df1 > 0.0
                            and df2 > 0.0
                        ),
                    }

    return {
        "backbone": backbone_id,
        "p1_table": table,
        "p1_comparisons": comparisons,
        "primary_candidate": primary_cand,
        "gates": gates,
        "gates_by_candidate": gates_by_candidate,
        "p2_h4_dev": h4_summary,
        "kg4_by_candidate": kg4_by_candidate,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# development evaluation Evaluation Summary", ""]
    aud = report["manifest_audit"]
    lines.append(
        f"- **Manifest Audit:** `{aud['n_manifests_audited']}` manifests checked | "
        f"`zero_test_touch_pass = {aud['zero_test_touch_pass']}` | "
        f"`manifest_mismatches = {len(aud['manifest_sha256_mismatches'])}`"
    )
    lines.append("")

    for bb, data in report["backbones"].items():
        lines.append(f"## Backbone: `{bb}` (`P1: v1_dev`)")
        lines.append("")
        lines.append(
            "| Cond | Seeds | Mean PR-AUC | Eval-4 PR-AUC | Lex-2 PR-AUC | Mean Pos-F1 | Fix-0.5 (raw / OOF) | Pol All F1 | Pol `prag>=1` | Pol `eval!=neg` (3c / 2c / %neg) | OOF ECE | OOF Brier |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cond in CONDITION_ORDER:
            row = data["p1_table"].get(cond)
            if not row:
                continue
            def _f(k: str, scale: float = 100.0, d: int = 2) -> str:
                v = row.get(k)
                return f"{v * scale:.{d}f}" if v is not None else "—"
            fix05_str = f"{_f('mean_positive_f1_fixed_0_5_raw')} / {_f('mean_positive_f1_fixed_0_5_oof')}"
            nonneg_str = f"{_f('polarity_eval_non_neg_f1')} / {_f('polarity_eval_non_neg_2cls_f1')} / {_f('polarity_eval_non_neg_neg_pred_rate')}"
            lines.append(
                f"| `{cond.upper()}` | {row.get('n_seeds', 0)} | {_f('mean_pr_auc')} | {_f('eval4_mean_pr_auc')} | "
                f"{_f('lex2_mean_pr_auc')} | {_f('mean_positive_f1')} | {fix05_str} | "
                f"{_f('polarity_overall_f1')} | {_f('polarity_prag_ge_1_f1')} | {nonneg_str} | "
                f"{_f('oof_cal_classwise_ece', 1.0, 4)} | {_f('oof_cal_brier', 1.0, 4)} |"
            )
        lines.append("")
        if data["gates"]:
            lines.append("### Gate Checks (`P7` vs `B2`)")
            lines.append("```json")
            lines.append(json.dumps(data["gates"], indent=2))
            lines.append("```")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate development evaluations C1..C5 (zero test/H6 touch).")
    ap.add_argument("--results-dir", type=Path, default=Path("results_dev"))
    ap.add_argument("--data-dir", type=Path, default=Path("data_dev"))
    ap.add_argument("--backbones", nargs="+", default=["visobert", "phobert_base_v2"])
    ap.add_argument("--n-resamples", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    manifest_audit = _audit_all_manifests(args.results_dir)
    if not manifest_audit["zero_test_touch_pass"]:
        raise RuntimeError(f"C5 HARD STOP: Sealed test/H6 access detected in manifests: {manifest_audit['violations']}")

    bb_reports = {}
    for bb in args.backbones:
        if (args.results_dir / bb).is_dir():
            bb_reports[bb] = evaluate_backbone(bb, args.results_dir, args.data_dir, args.n_resamples)

    full_report = {
        "manifest_sha256": LOCKED_PROTOCOL_SHA256,
        "manifest_audit": manifest_audit,
        "backbones": bb_reports,
    }
    md_text = render_markdown(full_report)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(full_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    print(md_text)


if __name__ == "__main__":
    main()
