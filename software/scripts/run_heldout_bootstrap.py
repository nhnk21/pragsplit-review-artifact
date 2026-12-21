#!/usr/bin/env python3
"""Master 10,000-Resample Hierarchical Paired Bootstrap Suite for All held-out Confirmatory Tiers.

Computes exact paired item x seed hierarchical bootstrap (10,000 resamples) + Holm-Bonferroni
adjustment for LOCKED PRIMARY `P6_V2` vs `B2` (and `PRAGSPLIT_BESSTIE` vs `B2_BESSTIE`) across:
- Tier 1: Bidirectional Sealed `H4-Test` (PhoBERT, ViSoBERT, mDeBERTa; S=5)
- Tier 2: Untouched `H6` `random_600` & `challenge_400` (all 4 backbones including XLM-R-large; S=5)
- Tier 3A: English `BESSTIE` (`in_mixture` S=5, `google_to_reddit` S=5, `reddit_to_google` S=5)
- Tier 3B: Zero-Shot `ViISA` (`n=302`, locked 3->2 rule, all 4 backbones; S=5)
- Tier 3C: Zero-Shot `UIT-VSFC clean` (`n=3,164`, all 4 backbones; S=5)
- Tier 4: One-Shot `v1/test` (`2,106`) & `v1_test_clean` (`2,047`, all 4 backbones; S=5)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import POLARITY_TO_IDX, PRAG_HEADS
from src.eval.bootstrap import holm_bonferroni, paired_hierarchical_bootstrap

N_RESAMPLES = 10000
SEED = 20261206


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _eval_p1_root(bb: str) -> Path:
    canonical = REPO_ROOT / "results_heldout" / "eval_p1" / bb
    if canonical.is_dir() or bb != "visobert":
        return canonical
    fallback = REPO_ROOT / "results_heldout" / "visobert"
    return fallback if fallback.is_dir() else canonical


def _compact(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "n_seeds": int(res["n_seeds"]),
        "delta_pp": round(float(res["observed_delta"]) * 100.0, 3),
        "ci95_low_pp": round(float(res["ci95"][0]) * 100.0, 3),
        "ci95_high_pp": round(float(res["ci95"][1]) * 100.0, 3),
        "p_two_sided": round(float(res["p_value_two_sided"]), 5),
        "strictly_positive_ci95": bool(res["strictly_positive_ci95"]),
        "seeds_positive": int(sum(1 for d in res["per_seed_deltas"] if d > 0)),
        "mean_a_pp": round(float(np.mean(res["per_seed_a"])) * 100.0, 2),
        "mean_b_pp": round(float(np.mean(res["per_seed_b"])) * 100.0, 2),
    }


def _apply_holm(entries: dict[str, dict[str, Any]]) -> None:
    adj = holm_bonferroni({k: float(v["p_two_sided"]) for k, v in entries.items()})
    for k, hp in adj.items():
        entries[k]["holm_p"] = round(float(hp), 5)


def run_tier1_h4() -> dict[str, Any]:
    out: dict[str, Any] = {}
    p_family: dict[str, dict[str, Any]] = {}
    for bb in ("phobert_base_v2", "visobert", "mdeberta_v3_base"):
        out[bb] = {}
        for sb, sub in [
            ("tier1_h4_vigo_to_vsmec", "vigo_to_vsmec"),
            ("tier1_h4_vsmec_to_vigo", "vsmec_to_vigo"),
        ]:
            gold = _read_jsonl(REPO_ROOT / "data_heldout" / "tier1_h4_test" / sub / "test.jsonl")
            y_prag = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in gold], dtype=np.int64)
            seeds = [17, 29, 43, 59, 71]
            pa_raw, pb_raw, pa_cal, pb_cal, ta, tb = [], [], [], [], [], []
            for s in seeds:
                da = REPO_ROOT / "results_heldout" / "tier1_h4" / bb / sb / "p6_v2" / f"seed_{s}"
                db = REPO_ROOT / "results_heldout" / "tier1_h4" / bb / sb / "b2" / f"seed_{s}"
                ra = _read_jsonl(da / "predictions_target_dev.jsonl")
                rb = _read_jsonl(db / "predictions_target_dev.jsonl")
                pa_raw.append(_sigmoid(np.asarray([[r["pragmatic_logits"][h] for h in PRAG_HEADS] if isinstance(r["pragmatic_logits"], dict) else r["pragmatic_logits"] for r in ra], dtype=np.float64)))
                pb_raw.append(_sigmoid(np.asarray([[r["pragmatic_logits"][h] for h in PRAG_HEADS] if isinstance(r["pragmatic_logits"], dict) else r["pragmatic_logits"] for r in rb], dtype=np.float64)))
                pa_cal.append(np.asarray([[r["pragmatic_probs"][h] for h in PRAG_HEADS] if isinstance(r["pragmatic_probs"], dict) else r["pragmatic_probs"] for r in ra], dtype=np.float64))
                pb_cal.append(np.asarray([[r["pragmatic_probs"][h] for h in PRAG_HEADS] if isinstance(r["pragmatic_probs"], dict) else r["pragmatic_probs"] for r in rb], dtype=np.float64))
                ca = json.loads((da / "calibration.json").read_text(encoding="utf-8"))["dev_thresholds_fine_0_01"]
                cb = json.loads((db / "calibration.json").read_text(encoding="utf-8"))["dev_thresholds_fine_0_01"]
                ta.append([float(x) for x in ca] if isinstance(ca, list) else [float(ca[h]) for h in PRAG_HEADS])
                tb.append([float(x) for x in cb] if isinstance(cb, list) else [float(cb[h]) for h in PRAG_HEADS])

            r_pr = _compact(paired_hierarchical_bootstrap(y_prag, pa_raw, pb_raw, metric="mean_pr_auc", n_resamples=N_RESAMPLES, seed=SEED))
            r_f1 = _compact(
                paired_hierarchical_bootstrap(
                    y_prag, pa_cal, pb_cal, metric="mean_positive_f1", thresholds_a_by_seed=ta, thresholds_b_by_seed=tb, n_resamples=N_RESAMPLES, seed=SEED
                )
            )
            out[bb][sb] = {"mean_pr_auc": r_pr, "mean_positive_f1": r_f1}
            p_family[f"{bb}:{sb}:pr"] = r_pr
    _apply_holm(p_family)
    return out


def run_tiers_2_3bc_4() -> dict[str, Any]:
    h6_rand = _read_jsonl(REPO_ROOT / "data_heldout" / "tier2_h6" / "h6_random_600.jsonl")
    h6_chal = _read_jsonl(REPO_ROOT / "data_heldout" / "tier2_h6" / "h6_challenge_400.jsonl")
    n_rand = len(h6_rand)
    y_h6_r = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in h6_rand], dtype=np.int64)
    y_h6_c = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in h6_chal], dtype=np.int64)

    viisa = _read_jsonl(REPO_ROOT / "data_external" / "viisa" / "sealed_eval.jsonl")
    y_viisa = np.asarray([1 if str(r["labels"]["polarity_binary"]).lower() == "positive" else 0 for r in viisa], dtype=np.int64)

    vsfc = _read_jsonl(REPO_ROOT / "data_external" / "uit_vsfc" / "sealed_test_clean_vs_v1.jsonl")
    y_vsfc = np.asarray([POLARITY_TO_IDX[str(r["labels"]["polarity_intended"]).lower()] for r in vsfc], dtype=np.int64)

    v1_full = _read_jsonl(REPO_ROOT / "data_heldout" / "tier4_v1_test" / "v1_test_full.jsonl")
    v1_clean = _read_jsonl(REPO_ROOT / "data_heldout" / "tier4_v1_test" / "v1_test_clean.jsonl")
    y_v1_prag = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in v1_full], dtype=np.int64)
    y_v1_pol = np.asarray([POLARITY_TO_IDX[str(r["labels"]["polarity_intended"]).lower()] for r in v1_full], dtype=np.int64)
    y_v1c_prag = np.asarray([[int(r["labels"][h]) for h in PRAG_HEADS] for r in v1_clean], dtype=np.int64)

    out: dict[str, Any] = {}
    holm_h6r, holm_h6c, holm_v1t = {}, {}, {}

    for bb in ("phobert_base_v2", "visobert", "mdeberta_v3_base", "xlm_roberta_large"):
        root = _eval_p1_root(bb)
        seeds = [17, 29, 43, 59, 71]
        h6r_a, h6r_b, h6c_a, h6c_b, h6c_cal_a, h6c_cal_b = [], [], [], [], [], []
        ta_list, tb_list = [], []
        viisa_a, viisa_b = [], []
        vsfc_a, vsfc_b = [], []
        v1_a, v1_b, v1_cal_a, v1_cal_b, v1_pol_a, v1_pol_b = [], [], [], [], [], []
        v1c_a, v1c_b = [], []

        for s in seeds:
            da = root / "p6_v2" / f"seed_{s}"
            db = root / "b2" / f"seed_{s}"
            thr_a = json.loads((da / "metrics_v1_test.json").read_text(encoding="utf-8"))["pragmatic_dev_threshold"]["thresholds"]
            thr_b = json.loads((db / "metrics_v1_test.json").read_text(encoding="utf-8"))["pragmatic_dev_threshold"]["thresholds"]
            ta_list.append([float(x) for x in thr_a])
            tb_list.append([float(x) for x in thr_b])

            ph6_a = _read_jsonl(da / "predictions_h6.jsonl")
            ph6_b = _read_jsonl(db / "predictions_h6.jsonl")
            h6_raw_a = np.asarray([r["prag_probs_raw"] for r in ph6_a], dtype=np.float64)
            h6_raw_b = np.asarray([r["prag_probs_raw"] for r in ph6_b], dtype=np.float64)
            h6_cal_a = np.asarray([r["prag_probs_cal"] for r in ph6_a], dtype=np.float64)
            h6_cal_b = np.asarray([r["prag_probs_cal"] for r in ph6_b], dtype=np.float64)
            h6r_a.append(h6_raw_a[:n_rand])
            h6r_b.append(h6_raw_b[:n_rand])
            h6c_a.append(h6_raw_a[n_rand:])
            h6c_b.append(h6_raw_b[n_rand:])
            h6c_cal_a.append(h6_cal_a[n_rand:])
            h6c_cal_b.append(h6_cal_b[n_rand:])

            pv_a = _read_jsonl(da / "predictions_viisa.jsonl")
            pv_b = _read_jsonl(db / "predictions_viisa.jsonl")
            # Locked 3->2 rule: positive iff p_pos > p_neg
            viisa_a.append(np.asarray([1 if r["polarity_probs"][2] > r["polarity_probs"][0] else 0 for r in pv_a], dtype=np.float64)[:, None])
            viisa_b.append(np.asarray([1 if r["polarity_probs"][2] > r["polarity_probs"][0] else 0 for r in pv_b], dtype=np.float64)[:, None])

            pu_a = _read_jsonl(da / "predictions_uit_vsfc_clean.jsonl")
            pu_b = _read_jsonl(db / "predictions_uit_vsfc_clean.jsonl")
            vsfc_a.append(np.asarray([r["polarity_probs"] for r in pu_a], dtype=np.float64))
            vsfc_b.append(np.asarray([r["polarity_probs"] for r in pu_b], dtype=np.float64))

            pt_a = _read_jsonl(da / "predictions_v1_test.jsonl")
            pt_b = _read_jsonl(db / "predictions_v1_test.jsonl")
            v1_a.append(_raw_probs(pt_a))
            v1_b.append(_raw_probs(pt_b))
            v1_cal_a.append(np.asarray([r["prag_probs_cal"] for r in pt_a], dtype=np.float64))
            v1_cal_b.append(np.asarray([r["prag_probs_cal"] for r in pt_b], dtype=np.float64))
            v1_pol_a.append(np.asarray([r["polarity_probs"] for r in pt_a], dtype=np.float64))
            v1_pol_b.append(np.asarray([r["polarity_probs"] for r in pt_b], dtype=np.float64))

            ptc_a = _read_jsonl(da / "predictions_v1_test_clean.jsonl")
            ptc_b = _read_jsonl(db / "predictions_v1_test_clean.jsonl")
            v1c_a.append(_raw_probs(ptc_a))
            v1c_b.append(_raw_probs(ptc_b))

        r_h6r = _compact(paired_hierarchical_bootstrap(y_h6_r, h6r_a, h6r_b, metric="mean_pr_auc", n_resamples=N_RESAMPLES, seed=SEED))
        r_h6c_pr = _compact(paired_hierarchical_bootstrap(y_h6_c, h6c_a, h6c_b, metric="mean_pr_auc", n_resamples=N_RESAMPLES, seed=SEED))
        r_h6c_f1 = _compact(
            paired_hierarchical_bootstrap(
                y_h6_c, h6c_cal_a, h6c_cal_b, metric="mean_positive_f1", thresholds_a_by_seed=ta_list, thresholds_b_by_seed=tb_list, n_resamples=N_RESAMPLES, seed=SEED
            )
        )
        r_viisa = _compact(paired_hierarchical_bootstrap(y_viisa, viisa_a, viisa_b, metric="macro_pragmatic_f1", n_resamples=N_RESAMPLES, seed=SEED))
        r_vsfc = _compact(paired_hierarchical_bootstrap(y_vsfc, vsfc_a, vsfc_b, metric="polarity_macro_f1", n_resamples=N_RESAMPLES, seed=SEED))
        r_v1_pr = _compact(paired_hierarchical_bootstrap(y_v1_prag, v1_a, v1_b, metric="mean_pr_auc", n_resamples=N_RESAMPLES, seed=SEED))
        r_v1_f1 = _compact(
            paired_hierarchical_bootstrap(
                y_v1_prag, v1_cal_a, v1_cal_b, metric="mean_positive_f1", thresholds_a_by_seed=ta_list, thresholds_b_by_seed=tb_list, n_resamples=N_RESAMPLES, seed=SEED
            )
        )
        r_v1_pol = _compact(paired_hierarchical_bootstrap(y_v1_pol, v1_pol_a, v1_pol_b, metric="polarity_macro_f1", n_resamples=N_RESAMPLES, seed=SEED))
        r_v1c_pr = _compact(paired_hierarchical_bootstrap(y_v1c_prag, v1c_a, v1c_b, metric="mean_pr_auc", n_resamples=N_RESAMPLES, seed=SEED))

        out[bb] = {
            "h6_random_600_pr_auc": r_h6r,
            "h6_challenge_400_pr_auc": r_h6c_pr,
            "h6_challenge_400_pos_f1": r_h6c_f1,
            "viisa_3to2_macro_f1": r_viisa,
            "uit_vsfc_clean_macro_f1": r_vsfc,
            "v1_test_pr_auc": r_v1_pr,
            "v1_test_pos_f1": r_v1_f1,
            "v1_test_pol_f1": r_v1_pol,
            "v1_test_clean_pr_auc": r_v1c_pr,
        }
        holm_h6r[bb] = r_h6r
        holm_h6c[bb] = r_h6c_pr
        holm_v1t[bb] = r_v1_pr

    _apply_holm(holm_h6r)
    _apply_holm(holm_h6c)
    _apply_holm(holm_v1t)
    return out


def _raw_probs(rows: list[dict[str, Any]]) -> np.ndarray:
    """Compute full-precision sigmoid probabilities from prag_logits when present (avoids 5-dp tie saturation)."""
    if rows and "prag_logits" in rows[0] and rows[0]["prag_logits"] is not None:
        z = np.asarray([r["prag_logits"] for r in rows], dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    return np.asarray([r["prag_probs_raw"] for r in rows], dtype=np.float64)


def run_tier3a_besstie() -> dict[str, Any]:
    gold_all = _read_jsonl(REPO_ROOT / "data_external" / "besstie" / "sealed_test.jsonl")
    by_id = {r["example_id"]: r for r in gold_all}
    out: dict[str, Any] = {}
    for split, seeds in [
        ("in_mixture", [17, 29, 43, 59, 71]),
        ("google_to_reddit", [17, 29, 43, 59, 71]),
        ("reddit_to_google", [17, 29, 43, 59, 71]),
    ]:
        pa_raw, pb_raw, pa_pl, pb_pl, ta_raw, tb_raw, ta_pl, tb_pl, sa, sb = [], [], [], [], [], [], [], [], [], []
        y_sarc = None
        y_sent = None
        for s in seeds:
            da = REPO_ROOT / "results_heldout" / "besstie" / split / "pragsplit_besstie" / f"seed_{s}"
            db = REPO_ROOT / "results_heldout" / "besstie" / split / "b2_besstie" / f"seed_{s}"
            ra = _read_jsonl(da / "predictions_sealed_test.jsonl")
            rb = _read_jsonl(db / "predictions_sealed_test.jsonl")
            if y_sarc is None:
                y_sarc = np.asarray([int(by_id[r["example_id"]]["labels"]["sarcasm"]) for r in ra], dtype=np.int64)
                y_sent = np.asarray([int(by_id[r["example_id"]]["labels"]["sentiment"]) for r in ra], dtype=np.int64)
            pa_raw.append(np.asarray([r["sarcasm_prob_raw"] for r in ra], dtype=np.float64)[:, None])
            pb_raw.append(np.asarray([r["sarcasm_prob_raw"] for r in rb], dtype=np.float64)[:, None])
            pa_pl.append(np.asarray([r["sarcasm_prob_platt"] for r in ra], dtype=np.float64)[:, None])
            pb_pl.append(np.asarray([r["sarcasm_prob_platt"] for r in rb], dtype=np.float64)[:, None])
            ma = json.loads((da / "metrics_sealed_test.json").read_text(encoding="utf-8"))
            mb = json.loads((db / "metrics_sealed_test.json").read_text(encoding="utf-8"))
            ta_raw.append([float(ma["raw"]["threshold"])])
            tb_raw.append([float(mb["raw"]["threshold"])])
            ta_pl.append([float(ma["platt"]["threshold"])])
            tb_pl.append([float(mb["platt"]["threshold"])])
            sa.append(np.asarray([1 if r["sentiment_logits"][1] > r["sentiment_logits"][0] else 0 for r in ra], dtype=np.float64)[:, None])
            sb.append(np.asarray([1 if r["sentiment_logits"][1] > r["sentiment_logits"][0] else 0 for r in rb], dtype=np.float64)[:, None])

        assert y_sarc is not None and y_sent is not None
        out[split] = {
            "sarcasm_pr_auc": _compact(paired_hierarchical_bootstrap(y_sarc, pa_raw, pb_raw, metric="mean_pr_auc", n_resamples=N_RESAMPLES, seed=SEED)),
            "sarcasm_pos_f1_raw": _compact(
                paired_hierarchical_bootstrap(y_sarc, pa_raw, pb_raw, metric="mean_positive_f1", thresholds_a_by_seed=ta_raw, thresholds_b_by_seed=tb_raw, n_resamples=N_RESAMPLES, seed=SEED)
            ),
            "sarcasm_pos_f1_platt": _compact(
                paired_hierarchical_bootstrap(y_sarc, pa_pl, pb_pl, metric="mean_positive_f1", thresholds_a_by_seed=ta_pl, thresholds_b_by_seed=tb_pl, n_resamples=N_RESAMPLES, seed=SEED)
            ),
            "sentiment_macro_f1": _compact(paired_hierarchical_bootstrap(y_sent, sa, sb, metric="macro_pragmatic_f1", n_resamples=N_RESAMPLES, seed=SEED)),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    global N_RESAMPLES, SEED
    ap = argparse.ArgumentParser(
        description="10,000-resample hierarchical (item + seed) paired bootstrap + Holm-Bonferroni suite."
    )
    ap.add_argument("--n-resamples", type=int, default=N_RESAMPLES, help="Number of paired bootstrap resamples (default: 10000)")
    ap.add_argument("--seed", type=int, default=SEED, help="RNG seed for deterministic bootstrap resampling")
    ap.add_argument("--output-json", type=Path, default=REPO_ROOT / "results_heldout" / "heldout_master_bootstrap_summary.json")
    ap.add_argument("--output-md", type=Path, default=REPO_ROOT / "results_heldout" / "heldout_master_bootstrap_summary.md")
    args = ap.parse_args(argv)
    N_RESAMPLES = int(args.n_resamples)
    SEED = int(args.seed)

    print("Running Tier 1 H4-Test 10k hierarchical bootstrap...", flush=True)
    t1 = run_tier1_h4()
    print("Running Tiers 2/3B/3C/4 10k hierarchical bootstrap...", flush=True)
    t234 = run_tiers_2_3bc_4()
    print("Running Tier 3A BESSTIE 10k hierarchical bootstrap...", flush=True)
    t3a = run_tier3a_besstie()

    payload = {
        "n_resamples": N_RESAMPLES,
        "seed": SEED,
        "primary_contrast": "P6_V2 vs B2 (PRAGSPLIT_BESSTIE vs B2_BESSTIE)",
        "tier1_h4_test": t1,
        "tiers_2_3bc_4": t234,
        "tier3a_besstie": t3a,
    }
    out_json = args.output_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = ["# held-out Master 10,000-Resample Hierarchical Paired Bootstrap (`P6_V2 [PRIMARY]` vs `B2`)\n"]
    lines.append("## Tier 1: Bidirectional Sealed `H4-Test` (`S=5`)\n")
    lines.append("| Backbone | Direction | `B2` PR | `P6_V2` PR | `ΔPR` (95% CI) | `p` / `Holm` | `ΔPos-F1` (95% CI, `p`) |")
    lines.append("|---|---|---:|---:|---|---|---|")
    for bb, dirs in t1.items():
        for sb, m in dirs.items():
            pr, f1 = m["mean_pr_auc"], m["mean_positive_f1"]
            lines.append(
                f"| `{bb}` | `{sb}` | {pr['mean_b_pp']:.2f} | **{pr['mean_a_pp']:.2f}** | "
                f"**{pr['delta_pp']:+.2f}** `[{pr['ci95_low_pp']:+.2f}, {pr['ci95_high_pp']:+.2f}]` | "
                f"`{pr['p_two_sided']:.4f}` / `{pr.get('holm_p', 0):.4f}` | "
                f"**{f1['delta_pp']:+.2f}** `[{f1['ci95_low_pp']:+.2f}, {f1['ci95_high_pp']:+.2f}]` (`p={f1['p_two_sided']:.4f}`) |"
            )

    lines.append("\n## Tiers 2 / 3B / 3C / 4 (`S=5` Across All 4 Backbones `97M → 559M`)\n")
    lines.append("| Backbone | `H6 r600 ΔPR` (`p / Holm`) | `H6 c400 ΔPR` (`p / Holm`) | `ViISA ΔF1` (`p`) | `VSFC ΔF1` (`p`) | `v1/test ΔPR` (`p / Holm`) | `v1/test ΔF1` (`p`) |")
    lines.append("|---|---|---|---|---|---|---|")
    for bb, m in t234.items():
        r, c, vi, vs, v1p, v1f = (
            m["h6_random_600_pr_auc"],
            m["h6_challenge_400_pr_auc"],
            m["viisa_3to2_macro_f1"],
            m["uit_vsfc_clean_macro_f1"],
            m["v1_test_pr_auc"],
            m["v1_test_pos_f1"],
        )
        lines.append(
            f"| `{bb}` | **{r['delta_pp']:+.2f}** (`{r['p_two_sided']:.4f}`/`{r.get('holm_p',0):.4f}`) | "
            f"**{c['delta_pp']:+.2f}** (`{c['p_two_sided']:.4f}`/`{c.get('holm_p',0):.4f}`) | "
            f"{vi['delta_pp']:+.2f} (`{vi['p_two_sided']:.4f}`) | "
            f"{vs['delta_pp']:+.2f} (`{vs['p_two_sided']:.4f}`) | "
            f"**{v1p['delta_pp']:+.2f}** (`{v1p['p_two_sided']:.4f}`/`{v1p.get('holm_p',0):.4f}`) | "
            f"**{v1f['delta_pp']:+.2f}** (`{v1f['p_two_sided']:.4f}`) |"
        )

    lines.append("\n## Tier 3A: English `BESSTIE` (`PRAGSPLIT_BESSTIE` vs `B2_BESSTIE`)\n")
    lines.append("| Split | `ΔSarc PR` (`95% CI`, `p`) | `ΔSarc F1 Raw` (`p`) | `ΔSarc F1 Platt` (`p`) | `ΔSent Macro-F1` (`p`) |")
    lines.append("|---|---|---|---|---|")
    for sp, m in t3a.items():
        pr, fr, fp, sf = m["sarcasm_pr_auc"], m["sarcasm_pos_f1_raw"], m["sarcasm_pos_f1_platt"], m["sentiment_macro_f1"]
        lines.append(
            f"| `{sp}` | **{pr['delta_pp']:+.2f}** `[{pr['ci95_low_pp']:+.2f}, {pr['ci95_high_pp']:+.2f}]` (`{pr['p_two_sided']:.4f}`) | "
            f"{fr['delta_pp']:+.2f} (`{fr['p_two_sided']:.4f}`) | "
            f"**{fp['delta_pp']:+.2f}** (`{fp['p_two_sided']:.4f}`) | "
            f"{sf['delta_pp']:+.2f} (`{sf['p_two_sided']:.4f}`) |"
        )

    md_text = "\n".join(lines) + "\n"
    out_md = args.output_md
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
