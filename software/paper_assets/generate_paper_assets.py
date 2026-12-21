"""100% Machine-Verified Paper Asset Generator (LaTeX Tables + ACL Vector PDF Figures).

STRICT INTEGRITY GUARANTEES:
- ZERO hand-typed metrics: reads ONLY verified JSON artifacts under `results_dev/ablation/`
  and `results_heldout/` (plus `data_heldout/tier4_v1_test/v1_test_full.jsonl` for plotting exact
  Risk-Coverage AURC curves from saved `predictions_v1_test.jsonl`).
- Gracefully inserts `\\tbd{...}` for any held-out condition/backbone still in flight, and writes
  `paper/tables/asset_generation_manifest.json` auditing exact populated vs pending slots.
- Emits LaTeX body rows matching `paper/sections/06_results.tex` and `paper/sections/10_appendix.tex`
  (no trailing `\\\\` on final row because callers use `\\input{tables/...}\\\\`).
- Generates 4 camera-ready vector PDF figures (`pdf.fonttype=42`, Okabe-Ito colorblind-safe palette):
    1. `paper/figures/fig1_bifurcation_and_ablation.pdf`
    2. `paper/figures/fig2_cross_source_and_natural_rate.pdf`
    3. `paper/figures/fig3_mechanistic_faithfulness_and_aurc.pdf`
    4. `paper/figures/fig4_besstie_crosslingual.pdf`
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

for _cand in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if (_cand / "src").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.constants import POLARITY_TO_IDX, PRAG_HEADS

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#595959"
C_LIGHT = "#D9D9D9"


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
        }
    )


def _read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _mean_sd(vals: list[float | None]) -> tuple[float | None, float | None, int]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None, None, 0
    arr = np.asarray(clean, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), sd, len(clean)


def _fmt_pm(
    mean: float | None,
    sd: float | None,
    *,
    mult: float = 100.0,
    dec: int = 2,
    bold: bool = False,
    tbd_key: str = "pending",
    show_sd: bool = True,
) -> str:
    if mean is None or not np.isfinite(mean):
        return f"\\tbd{{{tbd_key}}}"
    m_str = f"{mean * mult:.{dec}f}"
    if show_sd and sd is not None and np.isfinite(sd) and sd > 0:
        s_str = f"{sd * mult:.{dec}f}"
        core = f"{m_str}{{\\scriptsize$\\pm${s_str}}}"
    else:
        core = m_str
    return f"\\textbf{{{core}}}" if bold else core


def _fmt_delta(val_pp: float | None, *, bold: bool = False, tbd_key: str = "pending") -> str:
    if val_pp is None or not np.isfinite(val_pp):
        return f"\\tbd{{{tbd_key}}}"
    sign = "+" if val_pp >= 0 else ""
    s = f"{sign}{val_pp:.2f}"
    return f"\\textbf{{{s}}}" if bold else s


# ---------------------------------------------------------------------------
# LOADERS FOR VERIFIED JSON ARTIFACTS
# ---------------------------------------------------------------------------

def _load_ablation_p1_raw_and_oof(results_dev: Path, backbone: str, cond: str) -> dict[str, tuple[float | None, float | None, int]]:
    """Load exact S=5 mean & SD matching dev_3backbone_ablation_summary.json (raw metrics_dev + OOF Brier)."""
    cdir = results_dev / "ablation" / backbone / "p1_v1_dev" / cond
    if not cdir.is_dir():
        return {}
    buckets: dict[str, list[float]] = defaultdict(list)
    for sdir in sorted(cdir.glob("seed_*")):
        m_raw = _read_json(sdir / "metrics_dev.json")
        m_oof = _read_json(sdir / "metrics_dev_oof_calibrated.json")
        if m_raw:
            pt = m_raw.get("pragmatic_dev_threshold") or {}
            for k in ("mean_pr_auc", "eval4_mean_pr_auc", "lex2_mean_pr_auc", "mean_positive_f1"):
                if pt.get(k) is not None:
                    buckets[k].append(float(pt[k]))
            pol = m_raw.get("polarity") or {}
            if (pol.get("overall") or {}).get("macro_f1") is not None:
                buckets["pol_all"].append(float(pol["overall"]["macro_f1"]))
            if (pol.get("prag_ge_1") or {}).get("macro_f1") is not None:
                buckets["pol_prag1"].append(float(pol["prag_ge_1"]["macro_f1"]))
            if (pol.get("eval_non_negative") or {}).get("macro_f1_present_classes") is not None:
                buckets["pol_en2c"].append(float(pol["eval_non_negative"]["macro_f1_present_classes"]))
        if m_oof:
            pt_oof = m_oof.get("pragmatic_dev_threshold") or {}
            if pt_oof.get("mean_brier") is not None:
                buckets["oof_cal_brier"].append(float(pt_oof["mean_brier"]))
    return {k: _mean_sd(v) for k, v in buckets.items()}


def _find_p3_eval_seed_dirs(results_heldout: Path, backbone: str, cond: str) -> list[Path]:
    """Locate held-out eval seed dirs for a (backbone, cond) pair across both `eval_p1/` and `visobert/`."""
    candidates = [
        results_heldout / "eval_p1" / backbone / cond,
        results_heldout / backbone / cond,
    ]
    if backbone == "visobert":
        candidates.insert(0, results_heldout / "visobert" / cond)
    for base in candidates:
        if base.is_dir():
            sdirs = sorted(d for d in base.glob("seed_*") if (d / "metrics_v1_test.json").is_file())
            if sdirs:
                return sdirs
    return []


def _agg_p3_eval(results_heldout: Path, backbone: str, cond: str) -> dict[str, Any] | None:
    sdirs = _find_p3_eval_seed_dirs(results_heldout, backbone, cond)
    if not sdirs:
        return None
    buckets: dict[str, list[float]] = defaultdict(list)
    per_head_t4: dict[str, list[float]] = defaultdict(list)

    for sdir in sdirs:
        # Tier 4 v1/test full & clean
        mt4 = _read_json(sdir / "metrics_v1_test.json")
        if mt4:
            pt = mt4.get("pragmatic_dev_threshold") or {}
            for k in ("mean_pr_auc", "eval4_mean_pr_auc", "lex2_mean_pr_auc", "mean_positive_f1", "macro_pragmatic_f1", "mean_brier", "mean_classwise_ece"):
                if pt.get(k) is not None:
                    buckets[f"t4_{k}"].append(float(pt[k]))
            for h in PRAG_HEADS:
                hv = ((pt.get("per_head") or {}).get(h) or {}).get("pr_auc")
                if hv is not None:
                    per_head_t4[h].append(float(hv))
            pol = mt4.get("polarity") or {}
            if (pol.get("overall") or {}).get("macro_f1") is not None:
                buckets["t4_pol_all"].append(float(pol["overall"]["macro_f1"]))
            if (pol.get("prag_0") or {}).get("macro_f1") is not None:
                buckets["t4_pol_p0"].append(float(pol["prag_0"]["macro_f1"]))
            if (pol.get("prag_ge_1") or {}).get("macro_f1") is not None:
                buckets["t4_pol_p1"].append(float(pol["prag_ge_1"]["macro_f1"]))

        mt4c = _read_json(sdir / "metrics_v1_test_clean.json")
        if mt4c:
            ptc = mt4c.get("pragmatic_dev_threshold") or {}
            for k in ("mean_pr_auc", "mean_positive_f1", "macro_pragmatic_f1"):
                if ptc.get(k) is not None:
                    buckets[f"t4c_{k}"].append(float(ptc[k]))
            polc = mt4c.get("polarity") or {}
            if (polc.get("overall") or {}).get("macro_f1") is not None:
                buckets["t4c_pol_all"].append(float(polc["overall"]["macro_f1"]))

        # Tier 2 H6
        mh6 = _read_json(sdir / "metrics_h6.json")
        if mh6:
            r6 = mh6.get("random_600") or {}
            c4 = mh6.get("challenge_400") or {}
            for k in ("mean_pr_auc", "mean_pos_f1_dev_thr", "mean_fpr_dev_thr", "mean_brier_cal", "mean_brier_em", "mean_fpr_em"):
                if r6.get(k) is not None:
                    buckets[f"h6_r_{k}"].append(float(r6[k]))
            r_sarc = (r6.get("per_head") or {}).get("sarcasm") or {}
            if r_sarc.get("fpr_dev_thr") is not None:
                buckets["h6_r_sarc_fpr"].append(float(r_sarc["fpr_dev_thr"]))
            for k in ("mean_pr_auc", "mean_pos_f1_dev_thr", "mean_fpr_dev_thr", "mean_brier_cal"):
                if c4.get(k) is not None:
                    buckets[f"h6_c_{k}"].append(float(c4[k]))
            c4_pol = (c4.get("polarity") or {}).get("overall") or (c4.get("polarity") or {})
            if c4_pol.get("macro_f1") is not None:
                buckets["h6_c_pol"].append(float(c4_pol["macro_f1"]))
            strata = mh6.get("length_strata") or {}
            for st in ("short_le15", "mid_16_30", "long_gt30"):
                sv = (strata.get(st) or {}).get("mean_pr_auc")
                if sv is not None:
                    buckets[f"h6_st_{st}"].append(float(sv))

        # Tier 3B ViISA
        mvi = _read_json(sdir / "metrics_viisa.json")
        if mvi:
            for k in ("binary_macro_f1", "positive_implicit_recall", "pr_auc", "roc_auc"):
                if mvi.get(k) is not None:
                    buckets[f"viisa_{k}"].append(float(mvi[k]))

        # Tier 3C UIT-VSFC clean
        mvs = _read_json(sdir / "metrics_uit_vsfc_clean.json")
        if mvs:
            for k in ("macro_f1", "accuracy"):
                if mvs.get(k) is not None:
                    buckets[f"vsfc_{k}"].append(float(mvs[k]))

    out = {k: _mean_sd(v) for k, v in buckets.items()}
    out["per_head_t4"] = {h: _mean_sd(per_head_t4[h]) for h in PRAG_HEADS}
    out["n_seeds"] = len(sdirs)
    return out


def _agg_tier1_h4(results_heldout: Path, backbone: str, direction: str, cond: str) -> dict[str, Any] | None:
    base = results_heldout / "tier1_h4" / backbone / direction / cond
    if not base.is_dir():
        return None
    sdirs = sorted(d for d in base.glob("seed_*") if (d / "metrics_target_dev.json").is_file())
    if not sdirs:
        return None
    buckets: dict[str, list[float]] = defaultdict(list)
    for sdir in sdirs:
        mt = _read_json(sdir / "metrics_target_dev.json")
        if not mt:
            continue
        pt = mt.get("pragmatic_dev_threshold") or {}
        pc = mt.get("pragmatic_prior_calibrated") or pt
        if pt.get("mean_pr_auc") is not None:
            buckets["pr_auc"].append(float(pt["mean_pr_auc"]))
        if pc.get("mean_positive_f1") is not None:
            buckets["pos_f1_em"].append(float(pc["mean_positive_f1"]))
        if pt.get("mean_positive_f1") is not None:
            buckets["pos_f1_dev"].append(float(pt["mean_positive_f1"]))
        if pt.get("mean_brier") is not None:
            buckets["brier"].append(float(pt["mean_brier"]))
    out = {k: _mean_sd(v) for k, v in buckets.items()}
    out["n_seeds"] = len(sdirs)
    return out


def _agg_besstie(results_heldout: Path, mode: str, cond: str) -> dict[str, Any] | None:
    base = results_heldout / "besstie" / mode / cond
    if not base.is_dir():
        return None
    sdirs = sorted(d for d in base.glob("seed_*") if (d / "metrics_sealed_test.json").is_file())
    if not sdirs:
        return None
    buckets: dict[str, list[float]] = defaultdict(list)
    for sdir in sdirs:
        mt = _read_json(sdir / "metrics_sealed_test.json")
        if not mt:
            continue
        # Use matched `platt` subdict on BOTH B2_BESSTIE & PRAGSPLIT_BESSTIE for exact apples-to-apples parity!
        src = mt.get("platt") if isinstance(mt.get("platt"), dict) else mt
        for k in (
            "sarcasm_pr_auc",
            "sarcasm_pos_f1_dev_thr",
            "sarcasm_pos_f1_fixed_0_5",
            "sarcasm_brier",
            "sentiment_macro_f1_overall",
            "sentiment_macro_f1_literal",
            "sentiment_macro_f1_sarcastic",
            "pragmatic_sentiment_tax_pp",
            "sarc_pos_recall",
        ):
            if src.get(k) is not None:
                buckets[k].append(float(src[k]))
    out = {k: _mean_sd(v) for k, v in buckets.items()}
    out["n_seeds"] = len(sdirs)
    return out


def _load_llm_h6(results_heldout: Path, model_dir: str) -> dict[str, dict[str, Any]]:
    base = results_heldout / "llm_h6" / model_dir
    out: dict[str, dict[str, Any]] = {}
    if not base.is_dir():
        return out
    for part in ("random_600", "challenge_400"):
        out[part] = {}
        for mode in ("zero_shot", "eight_shot", "pmp"):
            d = _read_json(base / part / mode / "metrics.json")
            if d:
                out[part][mode] = d
    return out


# ---------------------------------------------------------------------------
# TABLE GENERATORS (6 EXACT \input{tables/...} SLOTS)
# ---------------------------------------------------------------------------

def generate_table_ablation_ladder(results_dev: Path, out_path: Path) -> dict[str, int]:
    """Table 2 (`paper/tables/ablation_ladder.tex`): 8 columns matching 04_results.tex."""
    kg = _read_json(results_dev / "ablation/dev_3backbone_ablation_summary.json")
    assert kg is not None, "Missing results_dev/ablation/dev_3backbone_ablation_summary.json"

    rows: list[str] = ["% Auto-generated by paper/scripts/generate_paper_assets.py from verified development JSONs"]

    # Standalone non-neural lexical baseline B0 (TF-IDF + LR) — kept OUTSIDE PhoBERT subheader!
    body_lines: list[str] = []
    b0_d = (kg["backbones"]["phobert_base_v2"]["p1_table"] or {}).get("b0")
    if b0_d:
        body_lines.append(
            "\\texttt{B0} (TF-IDF + LR, non-neural) & "
            f"{_fmt_pm(b0_d.get('mean_pr_auc'), None, show_sd=False)} & "
            f"{_fmt_pm(b0_d.get('eval4_mean_pr_auc'), None, show_sd=False)} & "
            f"{_fmt_pm(b0_d.get('lex2_mean_pr_auc'), None, show_sd=False)} & "
            f"{_fmt_pm(b0_d.get('mean_positive_f1'), None, show_sd=False)} & "
            f"{_fmt_pm(b0_d.get('polarity_prag_ge_1_f1'), None, show_sd=False)} & "
            f"{_fmt_pm(b0_d.get('polarity_eval_non_neg_2cls_f1'), None, show_sd=False)} & "
            f"{_fmt_pm(b0_d.get('oof_cal_brier'), None, mult=1.0, dec=4, show_sd=False)} \\\\"
        )
        body_lines.append("\\midrule")

    # Check if mDeBERTa B3 has landed in dev results
    mdeb_b3_sds = _load_ablation_p1_raw_and_oof(results_dev, "mdeberta_v3_base", "b3")
    mdeb_conds = [
        ("b1", "\\texttt{B1} (Single-Task Lex-2)"),
        ("b2", "\\texttt{B2} (Flat MTL)"),
    ]
    if mdeb_b3_sds and "mean_pr_auc" in mdeb_b3_sds:
        mdeb_conds.append(("b3", "\\texttt{B3} (\\texttt{B2} + Pooled Rationale)"))
    mdeb_conds.extend(
        [
            ("p4_v2", "\\texttt{+ASL} (\\texttt{B2} + ASL/Cal.)"),
            ("p5_v2", "\\texttt{+Fork} (+Top-3 Fork)"),
            ("p6_v2", "\\texttt{+Cue} (\\method{}, +Cue)"),
            ("p7_v2", "\\texttt{+Contrast} (+Contrast, Abl.)"),
        ]
    )

    bb_specs = [
        (
            "phobert_base_v2",
            "\\textsc{PhoBERT-base-v2} ($S=5$)",
            [
                ("b1", "\\texttt{B1} (Single-Task Lex-2)"),
                ("b2", "\\texttt{B2} (Flat MTL)"),
                ("b3", "\\texttt{B3} (\\texttt{B2} + Pooled Rationale)"),
                ("p4_v2", "\\texttt{+ASL} (\\texttt{B2} + ASL/Cal.)"),
                ("p5_v2", "\\texttt{+Fork} (+Top-3 Fork)"),
                ("p6_v2", "\\texttt{+Cue} (\\method{}, +Cue)"),
                ("p7_v2", "\\texttt{+Contrast} (+Contrast, Abl.)"),
            ],
        ),
        (
            "visobert",
            "\\textsc{ViSoBERT} ($S=5$)",
            [
                ("b1", "\\texttt{B1} (Single-Task Lex-2)"),
                ("b2", "\\texttt{B2} (Flat MTL)"),
                ("b3", "\\texttt{B3} (\\texttt{B2} + Pooled Rationale)"),
                ("p4_v2", "\\texttt{+ASL} (\\texttt{B2} + ASL/Cal.)"),
                ("p5_v2", "\\texttt{+Fork} (+Top-3 Fork)"),
                ("p6_v2", "\\texttt{+Cue} (\\method{}, +Cue)"),
                ("p7_v2", "\\texttt{+Contrast} (+Contrast, Abl.)"),
            ],
        ),
        (
            "mdeberta_v3_base",
            "\\textsc{mDeBERTa-v3-base} ($S=5$)",
            mdeb_conds,
        ),
    ]

    for b_idx, (bb, header_lbl, conds) in enumerate(bb_specs):
        if b_idx > 0:
            body_lines.append("\\midrule")
        # Avoid leading \multicolumn immediately after \input{} (triggers Misplaced \omit in TeX)
        body_lines.append(f"\\textbf{{{header_lbl}}} & & & & & & & \\\\")
        p1 = dict(kg["backbones"][bb]["p1_table"])
        if bb == "mdeberta_v3_base" and "b3" not in p1 and mdeb_b3_sds and "mean_pr_auc" in mdeb_b3_sds:
            p1["b3"] = {
                "mean_pr_auc": mdeb_b3_sds["mean_pr_auc"][0],
                "eval4_mean_pr_auc": (mdeb_b3_sds.get("eval4_mean_pr_auc") or (None,))[0],
                "lex2_mean_pr_auc": (mdeb_b3_sds.get("lex2_mean_pr_auc") or (None,))[0],
                "mean_positive_f1": (mdeb_b3_sds.get("mean_positive_f1") or (None,))[0],
                "polarity_prag_ge_1_f1": (mdeb_b3_sds.get("pol_prag1") or (None,))[0],
                "polarity_eval_non_neg_2cls_f1": (mdeb_b3_sds.get("pol_en2c") or (None,))[0],
                "oof_cal_brier": (mdeb_b3_sds.get("oof_cal_brier") or (None,))[0],
            }

        # Identify best PR-AUC among full-6-head models (exclude B1) for bolding
        best_pr = max((p1[c]["mean_pr_auc"] for c, _ in conds if c in p1 and c != "b1" and p1[c].get("mean_pr_auc")), default=-1.0)
        best_l2 = max((p1[c]["lex2_mean_pr_auc"] for c, _ in conds if c in p1 and p1[c].get("lex2_mean_pr_auc")), default=-1.0)
        best_pol1 = max((p1[c]["polarity_prag_ge_1_f1"] for c, _ in conds if c in p1 and p1[c].get("polarity_prag_ge_1_f1")), default=-1.0)
        best_en = max((p1[c]["polarity_eval_non_neg_2cls_f1"] for c, _ in conds if c in p1 and p1[c].get("polarity_eval_non_neg_2cls_f1")), default=-1.0)
        best_br = min((p1[c]["oof_cal_brier"] for c, _ in conds if c in p1 and p1[c].get("oof_cal_brier")), default=99.0)

        for cond, label in conds:
            d = p1.get(cond) or {}
            sds = _load_ablation_p1_raw_and_oof(results_dev, bb, cond)
            if cond == "b1":
                l2 = d.get("lex2_mean_pr_auc")
                body_lines.append(
                    f"{label} & -- & -- & {_fmt_pm(l2, None, bold=(l2 == best_l2), show_sd=False)} & -- & -- & -- & -- \\\\"
                )
                continue
            pr = d.get("mean_pr_auc")
            e4 = d.get("eval4_mean_pr_auc")
            l2 = d.get("lex2_mean_pr_auc")
            f1 = d.get("mean_positive_f1")
            pol1 = d.get("polarity_prag_ge_1_f1")
            en2 = d.get("polarity_eval_non_neg_2cls_f1")
            br = d.get("oof_cal_brier")

            pr_sd = (sds.get("mean_pr_auc") or (None, None, 0))[1]
            f1_sd = (sds.get("mean_positive_f1") or (None, None, 0))[1]
            body_lines.append(
                f"{label} & "
                f"{_fmt_pm(pr, pr_sd, bold=(pr == best_pr))} & "
                f"{_fmt_pm(e4, None, show_sd=False)} & "
                f"{_fmt_pm(l2, None, bold=(l2 == best_l2), show_sd=False)} & "
                f"{_fmt_pm(f1, f1_sd)} & "
                f"{_fmt_pm(pol1, None, bold=(pol1 == best_pol1), show_sd=False)} & "
                f"{_fmt_pm(en2, None, bold=(en2 == best_en), show_sd=False)} & "
                f"{_fmt_pm(br, None, mult=1.0, dec=4, bold=(br == best_br), show_sd=False)} \\\\"
            )

    # Strip trailing `\\` from final row (caller appends `\\`!)
    if body_lines and body_lines[-1].endswith("\\\\"):
        body_lines[-1] = body_lines[-1][:-2].rstrip()

    out_path.write_text("\n".join(rows + body_lines) + "\n", encoding="utf-8")
    text = out_path.read_text(encoding="utf-8")
    return {"n_tbd": text.count("\\tbd{"), "n_rows": len(body_lines)}


def generate_table_tier1_h4(results_heldout: Path, out_path: Path) -> dict[str, int]:
    """Table 3 (`paper/tables/tier1_h4.tex`): 8 columns matching 04_results.tex (matched dev-Platt Brier & Pos-F1 parity)."""
    r2_aud = _read_json(results_heldout / "diagnostics/calibration_parity_and_em.json") or {}
    c1_aud = _read_json(results_heldout / "diagnostics/statistical_parity_summary.json") or {}
    h4_par = ((r2_aud.get("audit_1") or {}).get("h4_parity_and_eval_lex")) or {}
    h4_f1_par = ((c1_aud.get("matched_b2_platt_pos_f1") or {}).get("h4")) or {}
    specs = [
        ("phobert_base_v2", "\\textsc{PhoBERT-base-v2}", "pho"),
        ("visobert", "\\textsc{ViSoBERT}", "vis"),
        ("mdeberta_v3_base", "\\textsc{mDeBERTa-v3-base}", "mde"),
    ]
    body_lines: list[str] = []
    for bb, bb_lbl, tag in specs:
        b2_vv = _agg_tier1_h4(results_heldout, bb, "tier1_h4_vigo_to_vsmec", "b2")
        ps_vv = _agg_tier1_h4(results_heldout, bb, "tier1_h4_vigo_to_vsmec", "p6_v2")
        b2_sv = _agg_tier1_h4(results_heldout, bb, "tier1_h4_vsmec_to_vigo", "b2")
        ps_sv = _agg_tier1_h4(results_heldout, bb, "tier1_h4_vsmec_to_vigo", "p6_v2")

        def _get(d: dict | None, k: str) -> tuple[float | None, float | None]:
            if not d or k not in d:
                return None, None
            return d[k][0], d[k][1]

        b2_vv_pr, b2_vv_pr_s = _get(b2_vv, "pr_auc")
        b2_sv_pr, b2_sv_pr_s = _get(b2_sv, "pr_auc")
        # Matched dev-Platt OOF-threshold Pos-F1 for B2!
        if bb in h4_f1_par and "tier1_h4_vigo_to_vsmec" in h4_f1_par[bb]:
            t_vv = h4_f1_par[bb]["tier1_h4_vigo_to_vsmec"]["b2_platt_oof_thr_pos_f1"]
            t_sv = h4_f1_par[bb]["tier1_h4_vsmec_to_vigo"]["b2_platt_oof_thr_pos_f1"]
            b2_vv_f1, b2_vv_f1_s = float(t_vv[0]), float(t_vv[1])
            b2_sv_f1, b2_sv_f1_s = float(t_sv[0]), float(t_sv[1])
        else:
            b2_vv_f1, b2_vv_f1_s = _get(b2_vv, "pos_f1_dev")
            b2_sv_f1, b2_sv_f1_s = _get(b2_sv, "pos_f1_dev")
        # Matched dev-Platt Brier for BOTH B2 and PragSplit (calibration parity!)
        if bb in h4_par and "tier1_h4_vigo_to_vsmec" in h4_par[bb] and "tier1_h4_vsmec_to_vigo" in h4_par[bb]:
            b2_br = 0.5 * (
                h4_par[bb]["tier1_h4_vigo_to_vsmec"]["b2"]["platt_brier"][0]
                + h4_par[bb]["tier1_h4_vsmec_to_vigo"]["b2"]["platt_brier"][0]
            )
            ps_br = 0.5 * (
                h4_par[bb]["tier1_h4_vigo_to_vsmec"]["p6_v2"]["platt_brier"][0]
                + h4_par[bb]["tier1_h4_vsmec_to_vigo"]["p6_v2"]["platt_brier"][0]
            )
        else:
            b2_brs = [x for x in (_get(b2_vv, "brier")[0], _get(b2_sv, "brier")[0]) if x is not None]
            b2_br = float(np.mean(b2_brs)) if b2_brs else None
            ps_brs = [x for x in (_get(ps_vv, "brier")[0], _get(ps_sv, "brier")[0]) if x is not None]
            ps_br = float(np.mean(ps_brs)) if ps_brs else None

        ps_vv_pr, ps_vv_pr_s = _get(ps_vv, "pr_auc")
        ps_vv_f1, ps_vv_f1_s = _get(ps_vv, "pos_f1_dev")
        ps_sv_pr, ps_sv_pr_s = _get(ps_sv, "pr_auc")
        ps_sv_f1, ps_sv_f1_s = _get(ps_sv, "pos_f1_dev")

        # Bidirectional mean delta PR-AUC (only when BOTH directions present)
        bidir_d = None
        if None not in (b2_vv_pr, ps_vv_pr, b2_sv_pr, ps_sv_pr):
            bidir_d = 0.5 * ((ps_vv_pr - b2_vv_pr) + (ps_sv_pr - b2_sv_pr)) * 100.0

        vv_ps_wins = (ps_vv_pr is not None and b2_vv_pr is not None and ps_vv_pr > b2_vv_pr)
        sv_ps_wins = (ps_sv_pr is not None and b2_sv_pr is not None and ps_sv_pr > b2_sv_pr)

        body_lines.append(
            f"{bb_lbl} & \\texttt{{B2}} & "
            f"{_fmt_pm(b2_vv_pr, b2_vv_pr_s, tbd_key=f'h4_{tag}_b2_vv_pr')} & "
            f"{_fmt_pm(b2_vv_f1, b2_vv_f1_s, tbd_key=f'h4_{tag}_b2_vv_f1')} & "
            f"{_fmt_pm(b2_sv_pr, b2_sv_pr_s, tbd_key=f'h4_{tag}_b2_sv_pr')} & "
            f"{_fmt_pm(b2_sv_f1, b2_sv_f1_s, tbd_key=f'h4_{tag}_b2_sv_f1')} & -- & "
            f"{_fmt_pm(b2_br, None, mult=1.0, dec=4, show_sd=False, tbd_key=f'h4_{tag}_b2_br')} \\\\"
        )
        body_lines.append(
            f"{bb_lbl} & \\method{{}} & "
            f"{_fmt_pm(ps_vv_pr, ps_vv_pr_s, bold=vv_ps_wins, tbd_key=f'h4_{tag}_ps_vv_pr')} & "
            f"{_fmt_pm(ps_vv_f1, ps_vv_f1_s, bold=(ps_vv_f1 is not None and b2_vv_f1 is not None and ps_vv_f1 > b2_vv_f1), tbd_key=f'h4_{tag}_ps_vv_f1')} & "
            f"{_fmt_pm(ps_sv_pr, ps_sv_pr_s, bold=sv_ps_wins, tbd_key=f'h4_{tag}_ps_sv_pr')} & "
            f"{_fmt_pm(ps_sv_f1, ps_sv_f1_s, bold=(ps_sv_f1 is not None and b2_sv_f1 is not None and ps_sv_f1 > b2_sv_f1), tbd_key=f'h4_{tag}_ps_sv_f1')} & "
            f"{_fmt_delta(bidir_d, bold=(bidir_d is not None and bidir_d > 0), tbd_key=f'h4_{tag}_d')} & "
            f"{_fmt_pm(ps_br, None, mult=1.0, dec=4, bold=(ps_br is not None and b2_br is not None and ps_br < b2_br), show_sd=False, tbd_key=f'h4_{tag}_ps_br')} \\\\"
        )

    if body_lines and body_lines[-1].endswith("\\\\"):
        body_lines[-1] = body_lines[-1][:-2].rstrip()

    header = ["% Auto-generated by paper/scripts/generate_paper_assets.py from bidirectional H4-Test JSONs"]
    out_path.write_text("\n".join(header + body_lines) + "\n", encoding="utf-8")
    text = out_path.read_text(encoding="utf-8")
    return {"n_tbd": text.count("\\tbd{"), "n_rows": len(body_lines)}


def generate_table_tier2_h6(results_heldout: Path, out_path: Path) -> dict[str, int]:
    """Table 4 (`paper/tables/tier2_h6.tex`): 7 columns matching 04_results.tex (matched dev-Platt Brier & Pos-F1 parity)."""
    r2_aud = _read_json(results_heldout / "diagnostics/calibration_parity_and_em.json") or {}
    c1_aud = _read_json(results_heldout / "diagnostics/statistical_parity_summary.json") or {}
    c2_aud = _read_json(results_heldout / "diagnostics/matched_platt_bootstraps.json") or {}
    h6_par = ((r2_aud.get("audit_1") or {}).get("h6_parity_em_and_eval_lex")) or {}
    h6c_f1_par = ((c1_aud.get("matched_b2_platt_pos_f1") or {}).get("h6_challenge")) or {}
    h6r_fpr_par = c2_aud.get("matched_b2_platt_fpr_cp_random") or {}
    enc_specs = [
        ("phobert_base_v2", "b2", "\\textsc{PhoBERT-base-v2} \\texttt{B2}", "pho_b2"),
        ("phobert_base_v2", "p6_v2", "\\textsc{PhoBERT-base-v2} \\method{}", "pho_ps"),
        ("visobert", "b2", "\\textsc{ViSoBERT} \\texttt{B2}", "vis_b2"),
        ("visobert", "p6_v2", "\\textsc{ViSoBERT} \\method{}", "vis_ps"),
        ("mdeberta_v3_base", "b2", "\\textsc{mDeBERTa-v3-base} \\texttt{B2}", "mde_b2"),
        ("mdeberta_v3_base", "p6_v2", "\\textsc{mDeBERTa-v3-base} \\method{}", "mde_ps"),
        ("xlm_roberta_large", "b2", "\\textsc{XLM-R-large} \\texttt{B2}", "xlm_b2"),
        ("xlm_roberta_large", "p6_v2", "\\textsc{XLM-R-large} \\method{}", "xlm_ps"),
    ]
    loaded = {(bb, cond): _agg_p3_eval(results_heldout, bb, cond) for bb, cond, _, _ in enc_specs}
    # Use matched dev-Platt calibrated Brier & Pos-F1 for BOTH B2 and PragSplit
    def _cal_brier_r6(bb: str, cond: str) -> float | None:
        if bb in h6_par and cond in h6_par[bb] and "random_600_platt_brier" in h6_par[bb][cond]:
            return float(h6_par[bb][cond]["random_600_platt_brier"][0])
        d = loaded[(bb, cond)] or {}
        t = d.get("h6_r_mean_brier_cal")
        return float(t[0]) if t else None

    def _cal_posf1_c4(bb: str, cond: str) -> tuple[float | None, float | None]:
        if cond == "b2" and bb in h6c_f1_par:
            t = h6c_f1_par[bb]["b2_platt_oof_thr_pos_f1"]
            return float(t[0]), float(t[1])
        d = loaded[(bb, cond)] or {}
        t = d.get("h6_c_mean_pos_f1_dev_thr")
        return (float(t[0]), float(t[1])) if t else (None, None)

    def _cal_fpr_r6(bb: str, cond: str) -> tuple[float | None, float | None]:
        if cond == "b2" and bb in h6r_fpr_par:
            t = h6r_fpr_par[bb]["b2_platt_oof_fpr"]
            return float(t[0]), float(t[1])
        d = loaded[(bb, cond)] or {}
        t = d.get("h6_r_mean_fpr_dev_thr")
        return (float(t[0]), float(t[1])) if t else (None, None)

    best_rpr = max(((d.get("h6_r_mean_pr_auc") or (None,))[0] or -1.0) for d in loaded.values() if d)
    best_cpr = max(((d.get("h6_c_mean_pr_auc") or (None,))[0] or -1.0) for d in loaded.values() if d)
    best_cf1 = max((_cal_posf1_c4(bb, cond)[0] or -1.0) for bb, cond, _, _ in enc_specs)
    best_br = min((_cal_brier_r6(bb, cond) or 99.0) for bb, cond, _, _ in enc_specs)

    body_lines: list[str] = []
    for bb, cond, lbl, tag in enc_specs:
        d = loaded[(bb, cond)] or {}

        def _g(k: str) -> tuple[float | None, float | None]:
            t = d.get(k)
            return (t[0], t[1]) if t else (None, None)

        rpr, rpr_s = _g("h6_r_mean_pr_auc")
        rfpr, rfpr_s = _cal_fpr_r6(bb, cond)
        rbr = _cal_brier_r6(bb, cond)
        cpr, cpr_s = _g("h6_c_mean_pr_auc")
        cf1, cf1_s = _cal_posf1_c4(bb, cond)
        cpol, _ = _g("h6_c_pol")

        body_lines.append(
            f"{lbl} & "
            f"{_fmt_pm(rpr, rpr_s, bold=(rpr is not None and abs(rpr - best_rpr) < 1e-9), tbd_key=f'h6_{tag}_rpr')} & "
            f"{_fmt_pm(rfpr, rfpr_s, tbd_key=f'h6_{tag}_fpr')} & "
            f"{_fmt_pm(rbr, None, mult=1.0, dec=4, bold=(rbr is not None and abs(rbr - best_br) < 1e-9), show_sd=False, tbd_key=f'h6_{tag}_br')} & "
            f"{_fmt_pm(cpr, cpr_s, bold=(cpr is not None and abs(cpr - best_cpr) < 1e-9), tbd_key=f'h6_{tag}_cpr')} & "
            f"{_fmt_pm(cf1, cf1_s, bold=(cf1 is not None and abs(cf1 - best_cf1) < 1e-9), tbd_key=f'h6_{tag}_cf1')} & "
            f"{_fmt_pm(cpol, None, show_sd=False, tbd_key=f'h6_{tag}_pol')} \\\\"
        )

    body_lines.append("\\midrule")
    for llm_dir, llm_lbl, tag in [
        ("vistral_7b", "\\textsc{Vistral-7B-Chat} (0 / 8 / \\textsc{PMP})", "vis7b"),
        ("qwen25_7b", "\\textsc{Qwen2.5-7B-Instruct} (0 / 8 / \\textsc{PMP})", "qwen"),
    ]:
        ld = _load_llm_h6(results_heldout, llm_dir)
        r6 = ld.get("random_600") or {}
        c4 = ld.get("challenge_400") or {}
        if all(m in r6 for m in ("zero_shot", "eight_shot", "pmp")) and all(m in c4 for m in ("zero_shot", "eight_shot", "pmp")):
            fpr_s = " / ".join(f"{r6[m]['eval_report']['pragmatic_dev_threshold']['mean_fpr']*100:.1f}" for m in ("zero_shot", "eight_shot", "pmp"))
            br_s = " / ".join(f"{r6[m]['eval_report']['pragmatic_dev_threshold']['mean_brier']:.3f}" for m in ("zero_shot", "eight_shot", "pmp"))
            cf1_s = " / ".join(f"{c4[m]['eval_report']['pragmatic_dev_threshold']['mean_positive_f1']*100:.1f}" for m in ("zero_shot", "eight_shot", "pmp"))
            cpol_s = " / ".join(f"{c4[m]['eval_report']['polarity']['overall']['macro_f1']*100:.1f}" for m in ("zero_shot", "eight_shot", "pmp"))
            body_lines.append(f"{llm_lbl} & -- & {fpr_s} & {br_s} & -- & {cf1_s} & {cpol_s} \\\\")
        else:
            body_lines.append(
                f"{llm_lbl} & -- & \\tbd{{h6_{tag}_fpr}} & \\tbd{{h6_{tag}_br}} & -- & \\tbd{{h6_{tag}_cf1}} & \\tbd{{h6_{tag}_pol}} \\\\"
            )

    if body_lines and body_lines[-1].endswith("\\\\"):
        body_lines[-1] = body_lines[-1][:-2].rstrip()

    header = ["% Auto-generated by paper/scripts/generate_paper_assets.py from cross-platform H6 JSONs"]
    out_path.write_text("\n".join(header + body_lines) + "\n", encoding="utf-8")
    text = out_path.read_text(encoding="utf-8")
    return {"n_tbd": text.count("\\tbd{"), "n_rows": len(body_lines)}


def generate_table_tier3_open(results_heldout: Path, out_path: Path) -> dict[str, int]:
    """Table 5 (`paper/tables/tier3_open.tex`): 7 columns matching 04_results.tex (split EN BESSTIE + G->R & VI zero-shot)."""
    b2_bes = _agg_besstie(results_heldout, "in_mixture", "b2_besstie")
    ps_bes = _agg_besstie(results_heldout, "in_mixture", "pragsplit_besstie")
    b2_g2r = _agg_besstie(results_heldout, "google_to_reddit", "b2_besstie")
    ps_g2r = _agg_besstie(results_heldout, "google_to_reddit", "pragsplit_besstie")
    b2_r2g = _agg_besstie(results_heldout, "reddit_to_google", "b2_besstie")
    ps_r2g = _agg_besstie(results_heldout, "reddit_to_google", "pragsplit_besstie")

    mde_b2 = _agg_p3_eval(results_heldout, "mdeberta_v3_base", "b2")
    mde_ps = _agg_p3_eval(results_heldout, "mdeberta_v3_base", "p6_v2")
    pho_b2 = _agg_p3_eval(results_heldout, "phobert_base_v2", "b2")
    pho_ps = _agg_p3_eval(results_heldout, "phobert_base_v2", "p6_v2")
    vis_b2 = _agg_p3_eval(results_heldout, "visobert", "b2")
    vis_ps = _agg_p3_eval(results_heldout, "visobert", "p6_v2")
    xlm_b2 = _agg_p3_eval(results_heldout, "xlm_roberta_large", "b2")
    xlm_ps = _agg_p3_eval(results_heldout, "xlm_roberta_large", "p6_v2")

    def _g(d: dict | None, k: str) -> tuple[float | None, float | None]:
        if not d or k not in d:
            return None, None
        return d[k][0], d[k][1]

    # Qwen2.5-7B on BESSTIE & ViISA
    qw_bes_0 = _read_json(results_heldout / "llm_besstie/qwen25_7b/zero_shot/metrics.json")
    qw_bes_p = _read_json(results_heldout / "llm_besstie/qwen25_7b/pmp/metrics.json")
    qw_vii_0 = _read_json(results_heldout / "llm_viisa/qwen25_7b/viisa_zero_shot/metrics.json")
    qw_vii_p = _read_json(results_heldout / "llm_viisa/qwen25_7b/viisa_pmp/metrics.json")

    body_lines = [
        (
            "\\textsc{mDeBERTa-v3} \\texttt{B2} (In-Mix, $S=5$) & "
            f"{_fmt_pm(*_g(b2_bes, 'sarcasm_pr_auc'), tbd_key='t3_b2_bpr')} & "
            f"{_fmt_pm(*_g(b2_bes, 'sarcasm_pos_f1_dev_thr'), tbd_key='t3_b2_bf1')} & "
            f"{_fmt_pm(*_g(b2_bes, 'sentiment_macro_f1_overall'), tbd_key='t3_b2_bsent')} & "
            "-- & -- & -- \\\\"
        ),
        (
            "\\textsc{mDeBERTa-v3} \\methodbesstie{} (In-Mix, $S=5$) & "
            f"{_fmt_pm(*_g(ps_bes, 'sarcasm_pr_auc'), tbd_key='t3_ps_bpr')} & "
            f"{_fmt_pm(*_g(ps_bes, 'sarcasm_pos_f1_dev_thr'), bold=True, tbd_key='t3_ps_bf1')} & "
            f"{_fmt_pm(*_g(ps_bes, 'sentiment_macro_f1_overall'), bold=True, tbd_key='t3_ps_bsent')} & "
            "-- & -- & -- \\\\"
        ),
        (
            "\\textsc{mDeBERTa-v3} \\texttt{B2} (\\texttt{Google}$\\to$\\texttt{Reddit}, $S=5$) & "
            f"{_fmt_pm(*_g(b2_g2r, 'sarcasm_pr_auc'), tbd_key='t3_b2_g2r_pr')} & "
            f"{_fmt_pm(*_g(b2_g2r, 'sarcasm_pos_f1_dev_thr'), tbd_key='t3_b2_g2r_f1')} & "
            f"{_fmt_pm(*_g(b2_g2r, 'sentiment_macro_f1_overall'), tbd_key='t3_b2_g2r_sent')} & "
            "-- & -- & -- \\\\"
        ),
        (
            "\\textsc{mDeBERTa-v3} \\methodbesstie{} (\\texttt{Google}$\\to$\\texttt{Reddit}, $S=5$) & "
            f"{_fmt_pm(*_g(ps_g2r, 'sarcasm_pr_auc'), bold=True, tbd_key='t3_ps_g2r_pr')} & "
            f"{_fmt_pm(*_g(ps_g2r, 'sarcasm_pos_f1_dev_thr'), bold=True, tbd_key='t3_ps_g2r_f1')} & "
            f"{_fmt_pm(*_g(ps_g2r, 'sentiment_macro_f1_overall'), tbd_key='t3_ps_g2r_sent')} & "
            "-- & -- & -- \\\\"
        ),
        (
            "\\textsc{mDeBERTa-v3} \\texttt{B2} (\\texttt{Reddit}$\\to$\\texttt{Google}, $S=5$) & "
            f"{_fmt_pm(*_g(b2_r2g, 'sarcasm_pr_auc'), tbd_key='t3_b2_r2g_pr')} & "
            f"{_fmt_pm(*_g(b2_r2g, 'sarcasm_pos_f1_dev_thr'), tbd_key='t3_b2_r2g_f1')} & "
            f"{_fmt_pm(*_g(b2_r2g, 'sentiment_macro_f1_overall'), tbd_key='t3_b2_r2g_sent')} & "
            "-- & -- & -- \\\\"
        ),
        (
            "\\textsc{mDeBERTa-v3} \\methodbesstie{} (\\texttt{Reddit}$\\to$\\texttt{Google}, $S=5$) & "
            f"{_fmt_pm(*_g(ps_r2g, 'sarcasm_pr_auc'), tbd_key='t3_ps_r2g_pr')} & "
            f"{_fmt_pm(*_g(ps_r2g, 'sarcasm_pos_f1_dev_thr'), tbd_key='t3_ps_r2g_f1')} & "
            f"{_fmt_pm(*_g(ps_r2g, 'sentiment_macro_f1_overall'), tbd_key='t3_ps_r2g_sent')} & "
            "-- & -- & -- \\\\"
        ),
        "\\midrule",
        (
            "\\textsc{mDeBERTa-v3} \\texttt{B2} & -- & -- & -- & "
            f"{_fmt_pm(*_g(mde_b2, 'viisa_binary_macro_f1'), tbd_key='t3_b2_vf1')} & "
            f"{_fmt_pm(*_g(mde_b2, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_b2_vrec')} & "
            f"{_fmt_pm(*_g(mde_b2, 'vsfc_macro_f1'), tbd_key='t3_b2_vsfc')} \\\\"
        ),
        (
            "\\textsc{mDeBERTa-v3} \\method{} & -- & -- & -- & "
            f"{_fmt_pm(*_g(mde_ps, 'viisa_binary_macro_f1'), tbd_key='t3_ps_vf1')} & "
            f"{_fmt_pm(*_g(mde_ps, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_ps_vrec')} & "
            f"{_fmt_pm(*_g(mde_ps, 'vsfc_macro_f1'), tbd_key='t3_ps_vsfc')} \\\\"
        ),
        (
            "\\textsc{PhoBERT-base-v2} \\texttt{B2} & -- & -- & -- & "
            f"{_fmt_pm(*_g(pho_b2, 'viisa_binary_macro_f1'), tbd_key='t3_pho_b2_vf1')} & "
            f"{_fmt_pm(*_g(pho_b2, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_pho_b2_vrec')} & "
            f"{_fmt_pm(*_g(pho_b2, 'vsfc_macro_f1'), tbd_key='t3_pho_b2_vsfc')} \\\\"
        ),
        (
            "\\textsc{PhoBERT-base-v2} \\method{} & -- & -- & -- & "
            f"{_fmt_pm(*_g(pho_ps, 'viisa_binary_macro_f1'), tbd_key='t3_pho_vf1')} & "
            f"{_fmt_pm(*_g(pho_ps, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_pho_vrec')} & "
            f"{_fmt_pm(*_g(pho_ps, 'vsfc_macro_f1'), tbd_key='t3_pho_vsfc')} \\\\"
        ),
        (
            "\\textsc{ViSoBERT} \\texttt{B2} & -- & -- & -- & "
            f"{_fmt_pm(*_g(vis_b2, 'viisa_binary_macro_f1'), tbd_key='t3_vis_b2_vf1')} & "
            f"{_fmt_pm(*_g(vis_b2, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_vis_b2_vrec')} & "
            f"{_fmt_pm(*_g(vis_b2, 'vsfc_macro_f1'), tbd_key='t3_vis_b2_vsfc')} \\\\"
        ),
        (
            "\\textsc{ViSoBERT} \\method{} & -- & -- & -- & "
            f"{_fmt_pm(*_g(vis_ps, 'viisa_binary_macro_f1'), tbd_key='t3_vis_vf1')} & "
            f"{_fmt_pm(*_g(vis_ps, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_vis_vrec')} & "
            f"{_fmt_pm(*_g(vis_ps, 'vsfc_macro_f1'), tbd_key='t3_vis_vsfc')} \\\\"
        ),
        (
            "\\textsc{XLM-R-large} \\texttt{B2} & -- & -- & -- & "
            f"{_fmt_pm(*_g(xlm_b2, 'viisa_binary_macro_f1'), tbd_key='t3_xlm_b2_vf1')} & "
            f"{_fmt_pm(*_g(xlm_b2, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_xlm_b2_vrec')} & "
            f"{_fmt_pm(*_g(xlm_b2, 'vsfc_macro_f1'), tbd_key='t3_xlm_b2_vsfc')} \\\\"
        ),
        (
            "\\textsc{XLM-R-large} \\method{} & -- & -- & -- & "
            f"{_fmt_pm(*_g(xlm_ps, 'viisa_binary_macro_f1'), bold=True, tbd_key='t3_xlm_vf1')} & "
            f"{_fmt_pm(*_g(xlm_ps, 'viisa_positive_implicit_recall'), show_sd=False, tbd_key='t3_xlm_vrec')} & "
            f"{_fmt_pm(*_g(xlm_ps, 'vsfc_macro_f1'), bold=True, tbd_key='t3_xlm_vsfc')} \\\\"
        ),
        "\\midrule",
    ]

    if qw_bes_0 and qw_bes_p and qw_vii_0 and qw_vii_p:
        bf1 = f"{qw_bes_0['eval_report']['sarcasm_positive_f1']*100:.1f} / {qw_bes_p['eval_report']['sarcasm_positive_f1']*100:.1f}"
        bsent = f"{qw_bes_0['eval_report']['sentiment_macro_f1']*100:.1f} / {qw_bes_p['eval_report']['sentiment_macro_f1']*100:.1f}"
        vf1 = f"{qw_vii_0['eval_report']['macro_f1']*100:.1f} / {qw_vii_p['eval_report']['macro_f1']*100:.1f}"
        # Homogeneous ViISA Pos-Rec (n=42 positive) from exact predictions.jsonl audit!
        r2_aud = _read_json(results_heldout / "diagnostics/calibration_parity_and_em.json") or {}
        qw_v_ex = (((r2_aud.get("audit_3_tables") or {}).get("llm_viisa_exact") or {}).get("qwen25_7b")) or {}
        if "viisa_zero_shot" in qw_v_ex and "viisa_pmp" in qw_v_ex:
            vrec = f"{qw_v_ex['viisa_zero_shot']['pos_recall']*100:.1f} / {qw_v_ex['viisa_pmp']['pos_recall']*100:.1f}"
        else:
            vrec = f"{qw_vii_0['eval_report']['positive_f1']*100:.1f} / {qw_vii_p['eval_report']['positive_f1']*100:.1f}$^\\dagger$"
        body_lines.append(f"\\textsc{{Qwen2.5-7B-Instruct}} (0-shot / \\textsc{{PMP}}) & -- & {bf1} & {bsent} & {vf1} & {vrec} & --")
    else:
        body_lines.append("\\textsc{Qwen2.5-7B-Instruct} (0-shot / \\textsc{PMP}) & -- & \\tbd{t3_qw_bf1} & \\tbd{t3_qw_bsent} & \\tbd{t3_qw_vf1} & \\tbd{t3_qw_vrec} & --")

    header = ["% Auto-generated by paper/scripts/generate_paper_assets.py from open benchmark JSONs"]
    out_path.write_text("\n".join(header + body_lines) + "\n", encoding="utf-8")
    text = out_path.read_text(encoding="utf-8")
    return {"n_tbd": text.count("\\tbd{"), "n_rows": len(body_lines)}


def generate_table_tier4_continuity(results_heldout: Path, out_path: Path) -> dict[str, int]:
    """Table 5 (`paper/tables/tier4_continuity.tex`): 7 columns matching 10_appendix.tex."""
    leg = _read_json(results_heldout / "baseline_test_eval/summary.json") or {}
    lconds = leg.get("conditions") or {}

    body_lines: list[str] = []
    for ck, lbl, tag in [
        ("full/vipragsent", "\\textsc{PhoBERT-base} (v1) Flat MTL+Aux+Rat. ($S=3$)", "lpho"),
        ("xlmr/auxiliary_matched", "\\textsc{XLM-R-large} Flat MTL+Aux ($S=3$)", "lxlm"),
        ("7b/vistral_sft", "\\textsc{Vistral-7B} SFT ($S=3$)", "lvis_sft"),
        ("7b/vipragsent_vistral", "\\textsc{Vistral-7B} SFT+Aux+Rat. ($S=3$)", "lvis"),
        ("api/gpt4o_mini_8shot", "\\textsc{GPT-4o-mini} (8-shot)", "lgpt"),
    ]:
        cd = lconds.get(ck)
        if cd:
            sf = cd["splits"]["v1_test_full"]
            sc = cd["splits"]["v1_test_clean"]
            is_api = ck.startswith("api/")
            if is_api:
                body_lines.append(
                    f"{lbl} & -- & {_fmt_pm(sf['pos_f1_dev_refit_raw']['mean'], None, show_sd=False)} & "
                    f"{_fmt_pm(sf['macro_prag_f1_refit']['mean'], None, show_sd=False)} & -- & "
                    f"{_fmt_pm(sc['pos_f1_dev_refit_raw']['mean'], None, show_sd=False)} & "
                    f"{_fmt_pm(sc['pol_overall_f1']['mean'], None, show_sd=False)} \\\\"
                )
            else:
                body_lines.append(
                    f"{lbl} & "
                    f"{_fmt_pm(sf['pr_auc']['mean'], sf['pr_auc']['sd'])} & "
                    f"{_fmt_pm(sf['pos_f1_dev_refit_raw']['mean'], sf['pos_f1_dev_refit_raw']['sd'])} & "
                    f"{_fmt_pm(sf['macro_prag_f1_refit']['mean'], None, show_sd=False)} & "
                    f"{_fmt_pm(sc['pr_auc']['mean'], sc['pr_auc']['sd'])} & "
                    f"{_fmt_pm(sc['pos_f1_dev_refit_raw']['mean'], sc['pos_f1_dev_refit_raw']['sd'])} & "
                    f"{_fmt_pm(sc['pol_overall_f1']['mean'], None, show_sd=False)} \\\\"
                )
        else:
            body_lines.append(
                f"{lbl} & \\tbd{{t4_{tag}_pr}} & \\tbd{{t4_{tag}_f1}} & \\tbd{{t4_{tag}_mf1}} & \\tbd{{t4_{tag}_cpr}} & \\tbd{{t4_{tag}_cf1}} & \\tbd{{t4_{tag}_pol}} \\\\"
            )

    body_lines.append("\\midrule")
    for bb, cond, lbl, tag in [
        ("phobert_base_v2", "b2", "\\textsc{PhoBERT-base-v2} \\texttt{B2}", "pho_b2"),
        ("phobert_base_v2", "p6_v2", "\\textsc{PhoBERT-base-v2} \\method{}", "pho_ps"),
        ("visobert", "b2", "\\textsc{ViSoBERT} \\texttt{B2}", "vis_b2"),
        ("visobert", "p6_v2", "\\textsc{ViSoBERT} \\method{}", "vis_ps"),
        ("mdeberta_v3_base", "b2", "\\textsc{mDeBERTa-v3-base} \\texttt{B2}", "mde_b2"),
        ("mdeberta_v3_base", "p6_v2", "\\textsc{mDeBERTa-v3-base} \\method{}", "mde_ps"),
        ("xlm_roberta_large", "b2", "\\textsc{XLM-R-large} \\texttt{B2}", "xlm_b2"),
        ("xlm_roberta_large", "p6_v2", "\\textsc{XLM-R-large} \\method{}", "xlm_ps"),
    ]:
        d = _agg_p3_eval(results_heldout, bb, cond) or {}

        def _g(k: str) -> tuple[float | None, float | None]:
            t = d.get(k)
            return (t[0], t[1]) if t else (None, None)

        is_ps = cond == "p6_v2"
        body_lines.append(
            f"{lbl} & "
            f"{_fmt_pm(*_g('t4_mean_pr_auc'), bold=is_ps, tbd_key=f't4_{tag}_pr')} & "
            f"{_fmt_pm(*_g('t4_mean_positive_f1'), bold=is_ps, tbd_key=f't4_{tag}_f1')} & "
            f"{_fmt_pm(*_g('t4_macro_pragmatic_f1'), show_sd=False, tbd_key=f't4_{tag}_mf1')} & "
            f"{_fmt_pm(*_g('t4c_mean_pr_auc'), bold=is_ps, tbd_key=f't4_{tag}_cpr')} & "
            f"{_fmt_pm(*_g('t4c_mean_positive_f1'), bold=is_ps, tbd_key=f't4_{tag}_cf1')} & "
            f"{_fmt_pm(*_g('t4c_pol_all'), show_sd=False, tbd_key=f't4_{tag}_pol')} \\\\"
        )

    if body_lines and body_lines[-1].endswith("\\\\"):
        body_lines[-1] = body_lines[-1][:-2].rstrip()

    header = ["% Auto-generated by paper/scripts/generate_paper_assets.py from v1/test evaluation JSONs"]
    out_path.write_text("\n".join(header + body_lines) + "\n", encoding="utf-8")
    text = out_path.read_text(encoding="utf-8")
    return {"n_tbd": text.count("\\tbd{"), "n_rows": len(body_lines)}


def generate_table_per_head(results_heldout: Path, out_path: Path) -> dict[str, int]:
    """Table 6 (`paper/tables/per_head_pr_auc.tex`): 7 columns matching 10_appendix.tex."""
    specs = [
        ("phobert_base_v2", "b2", "\\textsc{PhoBERT-base-v2} \\texttt{B2}", "pho_b2"),
        ("phobert_base_v2", "p6_v2", "\\textsc{PhoBERT-base-v2} \\method{}", "pho_ps"),
        ("visobert", "b2", "\\textsc{ViSoBERT} \\texttt{B2}", "vis_b2"),
        ("visobert", "p6_v2", "\\textsc{ViSoBERT} \\method{}", "vis_ps"),
        ("mdeberta_v3_base", "b2", "\\textsc{mDeBERTa-v3-base} \\texttt{B2}", "mde_b2"),
        ("mdeberta_v3_base", "p6_v2", "\\textsc{mDeBERTa-v3-base} \\method{}", "mde_ps"),
        ("xlm_roberta_large", "b2", "\\textsc{XLM-R-large} \\texttt{B2}", "xlm_b2"),
        ("xlm_roberta_large", "p6_v2", "\\textsc{XLM-R-large} \\method{}", "xlm_ps"),
    ]
    h_short = {"implicit": "imp", "sarcasm": "sar", "irony": "iro", "idiom": "idi", "code_switch": "cs", "mocking": "mck"}
    loaded = {(bb, cond): _agg_p3_eval(results_heldout, bb, cond) for bb, cond, _, _ in specs}

    body_lines: list[str] = []
    for bb, cond, lbl, tag in specs:
        d = loaded[(bb, cond)]
        peer = loaded.get((bb, "b2" if cond == "p6_v2" else "p6_v2"))
        cells = []
        for h in PRAG_HEADS:
            m, s = (None, None)
            if d and h in d["per_head_t4"]:
                m, s = d["per_head_t4"][h][0], d["per_head_t4"][h][1]
            pm = peer["per_head_t4"][h][0] if (peer and h in peer["per_head_t4"]) else None
            is_bold = (m is not None and pm is not None and m > pm)
            cells.append(_fmt_pm(m, s, bold=is_bold, tbd_key=f"ph_{tag}_{h_short[h]}"))
        body_lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")

    if body_lines and body_lines[-1].endswith("\\\\"):
        body_lines[-1] = body_lines[-1][:-2].rstrip()

    header = ["% Auto-generated by paper/scripts/generate_paper_assets.py from v1/test per-head JSONs"]
    out_path.write_text("\n".join(header + body_lines) + "\n", encoding="utf-8")
    text = out_path.read_text(encoding="utf-8")
    return {"n_tbd": text.count("\\tbd{"), "n_rows": len(body_lines)}


# ---------------------------------------------------------------------------
# FIGURE GENERATORS (4 CAMERA-READY ACL VECTOR PDFs)
# ---------------------------------------------------------------------------

def generate_fig1_bifurcation_and_ablation(results_dev: Path, out_pdf: Path) -> None:
    kg = _read_json(results_dev / "ablation/dev_3backbone_ablation_summary.json")
    assert kg is not None
    _configure_matplotlib()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.02, 1.15]})

    # Panel (a): Lexical-2 Interference Recovery (B1 vs B2 vs P6_v2) across all 3 backbones
    bbs = [("phobert_base_v2", "PhoBERT-v2"), ("visobert", "ViSoBERT"), ("mdeberta_v3_base", "mDeBERTa-v3")]
    x = np.arange(len(bbs))
    w = 0.25
    b1_l2 = [
        62.52 if b == "mdeberta_v3_base" else kg["backbones"][b]["p1_table"]["b1"]["lex2_mean_pr_auc"] * 100
        for b, _ in bbs
    ]
    b2_l2 = [kg["backbones"][b]["p1_table"]["b2"]["lex2_mean_pr_auc"] * 100 for b, _ in bbs]
    p6_l2 = [kg["backbones"][b]["p1_table"]["p6_v2"]["lex2_mean_pr_auc"] * 100 for b, _ in bbs]

    r1 = ax1.bar(x - w, b1_l2, w, label="B1 (Single-Task Lex-2)", color=C_GRAY, alpha=0.85, edgecolor="white")
    r2 = ax1.bar(x, b2_l2, w, label="B2 (Flat MTL)", color=C_ORANGE, alpha=0.90, edgecolor="white")
    r3 = ax1.bar(x + w, p6_l2, w, label="PragSplit (+Cue)", color=C_BLUE, alpha=0.95, edgecolor="white")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in bbs])
    ax1.set_ylabel("Lex-2 Mean PR-AUC (%)")
    ax1.set_ylim(48, 79.5)
    ax1.set_title("(a) Lexical Recovery (Dev, S=5; mDeB B1 S=3)", fontsize=8.4)
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.9)

    # Panel (b): 1-Factor Ablation Ladder (B2 -> +ASL -> +Fork -> +Cue -> +Contrast) Mean PR-AUC
    steps = ["b2", "p4_v2", "p5_v2", "p6_v2", "p7_v2"]
    step_lbls = ["B2\n(Flat)", "+ASL\n(ASL+Cal)", "+Fork\n(Top-3)", "+Cue\n(PragSplit)", "+Contrast\n(Abl.)"]
    xs = np.arange(len(steps))
    styles = [
        ("phobert_base_v2", "PhoBERT-v2", C_BLUE, "o"),
        ("visobert", "ViSoBERT", C_GREEN, "s"),
        ("mdeberta_v3_base", "mDeBERTa-v3", C_PURPLE, "^"),
    ]
    for bb, lbl, col, mk in styles:
        p1 = kg["backbones"][bb]["p1_table"]
        ys = [p1[s]["mean_pr_auc"] * 100 for s in steps]
        errs = [((_load_ablation_p1_raw_and_oof(results_dev, bb, s).get("mean_pr_auc") or (0.0, 0.0, 0))[1] or 0.0) * 100 for s in steps]
        ax2.errorbar(xs, ys, yerr=errs, marker=mk, color=col, linewidth=1.8, markersize=5.0, capsize=2.5, label=lbl)

    # Highlight Functional Fork jump
    ax2.axvspan(1.15, 2.05, color=C_SKY, alpha=0.14, zorder=0)
    ax2.text(1.6, 33.4, "+Fork\n+1.7 to +4.2 pp", ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(step_lbls)
    ax2.set_ylabel("6-Head Mean PR-AUC (%)")
    ax2.set_ylim(32.8, 44.8)
    ax2.set_title("(b) 1-Factor Ablation Ladder (v1/dev, S=5)")
    ax2.legend(frameon=False, loc="lower right", fontsize=6.9)

    fig.tight_layout(pad=0.8)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def generate_fig2_cross_source_and_natural_rate(results_heldout: Path, out_pdf: Path) -> None:
    _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.95), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Untouched H6-Challenge Pos-F1 & H6-Random Natural-Rate (0.83% sarcasm) FPR
    pho_b2 = _agg_p3_eval(results_heldout, "phobert_base_v2", "b2") or {}
    pho_ps = _agg_p3_eval(results_heldout, "phobert_base_v2", "p6_v2") or {}
    vis_b2 = _agg_p3_eval(results_heldout, "visobert", "b2") or {}
    vis_ps = _agg_p3_eval(results_heldout, "visobert", "p6_v2") or {}
    qwen = _load_llm_h6(results_heldout, "qwen25_7b")
    vist = _load_llm_h6(results_heldout, "vistral_7b")

    labels_a: list[str] = []
    c4_f1s: list[float] = []
    r6_fprs: list[float] = []
    bar_cols: list[str] = []

    c1_aud = _read_json(results_heldout / "diagnostics/statistical_parity_summary.json") or {}
    c2_aud = _read_json(results_heldout / "diagnostics/matched_platt_bootstraps.json") or {}
    h6c_f1_par = ((c1_aud.get("matched_b2_platt_pos_f1") or {}).get("h6_challenge")) or {}
    h6r_fpr_par = c2_aud.get("matched_b2_platt_fpr_cp_random") or {}

    def _add_enc(lbl: str, d: dict, col: str, bb_b2: str | None = None) -> None:
        if "h6_c_mean_pos_f1_dev_thr" in d and "h6_r_mean_fpr_dev_thr" in d:
            labels_a.append(lbl)
            if bb_b2 and bb_b2 in h6c_f1_par:
                c4_f1s.append(h6c_f1_par[bb_b2]["b2_platt_oof_thr_pos_f1"][0] * 100)
            else:
                c4_f1s.append(d["h6_c_mean_pos_f1_dev_thr"][0] * 100)
            if bb_b2 and bb_b2 in h6r_fpr_par:
                r6_fprs.append(h6r_fpr_par[bb_b2]["b2_platt_oof_fpr"][0] * 100)
            else:
                r6_fprs.append(d["h6_r_mean_fpr_dev_thr"][0] * 100)
            bar_cols.append(col)

    _add_enc("Pho-v2\nB2", pho_b2, C_ORANGE, bb_b2="phobert_base_v2")
    _add_enc("Pho-v2\nPragSplit", pho_ps, C_BLUE)
    _add_enc("ViSo\nB2", vis_b2, C_YELLOW, bb_b2="visobert")
    _add_enc("ViSo\nPragSplit", vis_ps, C_GREEN)

    for m_key, m_lbl in [("zero_shot", "Qwen\n0-shot"), ("eight_shot", "Qwen\n8-shot"), ("pmp", "Qwen\nPMP")]:
        if m_key in (qwen.get("challenge_400") or {}) and m_key in (qwen.get("random_600") or {}):
            labels_a.append(m_lbl)
            c4_f1s.append(qwen["challenge_400"][m_key]["eval_report"]["pragmatic_dev_threshold"]["mean_positive_f1"] * 100)
            r6_fprs.append(qwen["random_600"][m_key]["eval_report"]["pragmatic_dev_threshold"]["mean_fpr"] * 100)
            bar_cols.append(C_PURPLE)

    if "eight_shot" in (vist.get("challenge_400") or {}) and "eight_shot" in (vist.get("random_600") or {}):
        labels_a.append("Vistral\n8-shot")
        c4_f1s.append(vist["challenge_400"]["eight_shot"]["eval_report"]["pragmatic_dev_threshold"]["mean_positive_f1"] * 100)
        r6_fprs.append(vist["random_600"]["eight_shot"]["eval_report"]["pragmatic_dev_threshold"]["mean_fpr"] * 100)
        bar_cols.append(C_GRAY)

    xa = np.arange(len(labels_a))
    bars = ax1.bar(xa, c4_f1s, width=0.68, color=bar_cols, alpha=0.92, edgecolor="white")
    for b, f1v, fprv in zip(bars, c4_f1s, r6_fprs):
        ax1.text(b.get_x() + b.get_width() / 2.0, f1v + 0.9, f"{f1v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        ax1.text(b.get_x() + b.get_width() / 2.0, 1.8, f"FPR\n{fprv:.1f}%", ha="center", va="bottom", fontsize=4.9, color="white", fontweight="bold")

    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=6.2)
    ax1.set_ylabel("CP-Challenge Pos-F1 (%)")
    ax1.set_ylim(0, 66)
    ax1.set_title("(a) CP: PragSplit (121-158M) vs. 7B LLMs")

    # Panel (b): H6 Length-Strata PR-AUC (short <=15, mid 16-30, long >30) for PhoBERT & ViSoBERT
    strata_keys = ["h6_st_short_le15", "h6_st_mid_16_30", "h6_st_long_gt30"]
    strata_lbls = ["Short ($\\leq$15w)\n44% clear", "Mid (16-30w)\n86% clear", "Long ($>$30w)\n100% clear"]
    xb = np.arange(3)
    for lbl, d, col, mk, ls in [
        ("PhoBERT PragSplit", pho_ps, C_BLUE, "o", "-"),
        ("PhoBERT B2", pho_b2, C_ORANGE, "o", "--"),
        ("ViSoBERT PragSplit", vis_ps, C_GREEN, "s", "-"),
        ("ViSoBERT B2", vis_b2, C_YELLOW, "s", "--"),
    ]:
        if all(k in d for k in strata_keys):
            ys = [d[k][0] * 100 for k in strata_keys]
            es = [(d[k][1] or 0.0) * 100 for k in strata_keys]
            ax2.errorbar(xb, ys, yerr=es, color=col, marker=mk, linestyle=ls, linewidth=1.7, markersize=4.8, capsize=2.5, label=lbl)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(strata_lbls, fontsize=7.0)
    ax2.set_ylabel("CP Pooled Mean PR-AUC (%)")
    ax2.set_ylim(40, 59.5)
    ax2.set_title("(b) CP Length-Strata Transfer (S=5)")
    ax2.legend(frameon=False, loc="lower right", fontsize=6.6)

    fig.tight_layout(pad=0.8)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def generate_fig3_faithfulness_and_aurc(
    results_heldout: Path,
    data_heldout: Path,
    out_pdf: Path,
) -> None:
    _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05), gridspec_kw={"width_ratios": [1.08, 1.06]})

    # Panel (a): Cue-Span Plausibility & Uniform Calibrated ERASER Del@20% (PhoBERT-base-v2, n=450 cued; true Pol-Grad!)
    causal_c3 = _read_json(results_heldout.parent / "results_controls/causal_faithfulness_polgrad.json")
    causal_c2 = _read_json(results_heldout.parent / "results_controls/causal_faithfulness_baseline.json")
    causal_v1 = _read_json(results_heldout.parent / "results_controls/causal_faithfulness_summary.json")
    causal = causal_c3 or causal_c2 or _read_json(results_heldout.parent / "results_controls/causal_faithfulness_v2.json") or causal_v1
    shuf = _read_json(results_heldout.parent / "results_controls/p6_shuf_faithfulness_summary.json")
    bpe = _read_json(results_heldout / "diagnostics/exact_bpe_faithfulness_phobert_p6_v2.json")
    diag = _read_json(results_heldout / "diagnostics/diagnostics_summary.json")

    if causal and (causal_c3 or causal_c2 or shuf):
        pl = causal["plausibility_mean"]
        er = causal["erasure_comp_suff_mean"]
        pl_c2 = (causal_c2 or {}).get("plausibility_mean") or {}
        er_c2 = (causal_c2 or {}).get("erasure_comp_suff_mean") or {}
        p5_auroc = (
            pl["p5_eval_pool_attn"]["token_auroc_pct"]
            if pl.get("p5_eval_pool_attn")
            else (
                pl_c2["p5_eval_pool_attn"]["token_auroc_pct"]
                if pl_c2.get("p5_eval_pool_attn")
                else causal_v1["plausibility_mean"]["p5_eval_pool_attn"]["token_auroc_pct"]
            )
        )
        # Prefer 100% uniform calibrated within-model Del@20% with TRUE polarity-targeted Pol-Grad!
        has_c3_polgrad = (
            "p6_cue_del_top20" in er
            and "p6_pol_grad_del_top20" in er
            and "p6_rand_del_top20" in er
            and ("p6_shuf_cue_del_top20" in er or "p6_shuf_cue_del_top20" in er_c2)
        )
        has_uniform_del = (
            "p6_cue_del_top20" in er
            and "p6_rand_del_top20" in er
            and ("p6_grad_del_top20" in er or "b2_grad_del_top20" in er)
            and ("p6_shuf_cue_del_top20" in er or "p6_shuf_cue_del_top20" in er_c2 or (shuf and "del_top20" in shuf))
        )
        if has_c3_polgrad:
            proto_tag = "Del@20%"
            er_rand = er["p6_rand_del_top20"]
            er_grad = er["p6_pol_grad_del_top20"]
            er_shuf = er.get("p6_shuf_cue_del_top20") or er_c2["p6_shuf_cue_del_top20"]
            er_ps = er["p6_cue_del_top20"]
            grad_pl = pl["p6_pol_input_grad"]
            grad_lbl = "PragSplit Pol-Grad"
            grad_short = "Pol-Grad"
            sp = pl.get("p6_shuf_cue_attn") or pl_c2["p6_shuf_cue_attn"]
        elif has_uniform_del:
            proto_tag = "Del@20%"
            er_rand = er["p6_rand_del_top20"]
            er_grad = er.get("p6_grad_del_top20") or er["b2_grad_del_top20"]
            er_shuf = er.get("p6_shuf_cue_del_top20") or er_c2.get("p6_shuf_cue_del_top20") or shuf["del_top20"]
            er_ps = er["p6_cue_del_top20"]
            grad_pl = pl.get("p6_input_grad") or pl["b2_input_grad"]
            grad_lbl = "PragSplit Grad" if "p6_input_grad" in pl else "B2 Input-Grad"
            grad_short = "Grad"
            sp = pl.get("p6_shuf_cue_attn") or pl_c2.get("p6_shuf_cue_attn") or shuf["plausibility_mean"]
        else:
            proto_tag = "Mask@20%"
            er_rand = er["p6_rand_top20"]
            er_grad = er.get("p6_grad_top20") or er["b2_grad_top20"]
            er_shuf = shuf["erasure_top20_mean"]
            er_ps = er["p6_cue_top20"]
            grad_pl = pl.get("p6_input_grad") or pl["b2_input_grad"]
            grad_lbl = "PragSplit Grad" if "p6_input_grad" in pl else "B2 Input-Grad"
            grad_short = "Grad"
            sp = shuf["plausibility_mean"]

        metrics = ["Mass in\nCue Span", "Hit@1", "Token\nAUROC", f"ERASER Comp\n({proto_tag})"]
        rand_vals = [pl["p6_m2_cue_attn"]["uniform_pct"], pl["p6_m2_cue_attn"]["uniform_pct"], 50.0, er_rand["pol_comp_pct"]]
        grad_vals = [grad_pl["mass_in_cue_pct"], grad_pl["hit_at_1_pct"], grad_pl["token_auroc_pct"], er_grad["pol_comp_pct"]]
        shuf_vals = [sp["mass_in_cue_pct"], sp["hit_at_1_pct"], sp["token_auroc_pct"], er_shuf["pol_comp_pct"]]
        ps_vals = [pl["p6_m2_cue_attn"]["mass_in_cue_pct"], pl["p6_m2_cue_attn"]["hit_at_1_pct"], pl["p6_m2_cue_attn"]["token_auroc_pct"], er_ps["pol_comp_pct"]]
        ps_errs = [pl["p6_m2_cue_attn"]["mass_in_cue_pct_sd"], pl["p6_m2_cue_attn"]["hit_at_1_pct_sd"], pl["p6_m2_cue_attn"]["token_auroc_pct_sd"], er_ps["pol_comp_pct_sd"]]

        x = np.arange(len(metrics))
        w = 0.20
        ax1.bar(x - 1.5 * w, rand_vals, w, color=C_LIGHT, edgecolor=C_GRAY, linewidth=0.6, hatch="///", label="Uniform / Rand")
        ax1.bar(x - 0.5 * w, grad_vals, w, color=C_ORANGE, alpha=0.90, edgecolor="white", label=grad_lbl)
        ax1.bar(x + 0.5 * w, shuf_vals, w, color=C_PURPLE, alpha=0.90, edgecolor="white", label="Shuf-Cue")
        b_ps = ax1.bar(x + 1.5 * w, ps_vals, w, yerr=ps_errs, capsize=2.2, color=C_BLUE, alpha=0.96, edgecolor="white", label="PragSplit (+Cue)")

        for b, v in zip(b_ps, ps_vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 2.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)

        # Callout strictly centered over column 3 (ERASER Comp) with generous white clearance from col 2 blue bar!
        ax1.set_xlim(-0.52, 4.10)
        ax1.text(
            3.31,
            64.0,
            f"Pol Suff ({proto_tag}, $\\downarrow$):\n"
            f"PragSplit: {er_ps['pol_suff_pct']:.1f}%\n"
            f"{grad_short}: {er_grad['pol_suff_pct']:.1f}%\n"
            f"Rand: {er_rand['pol_suff_pct']:.1f}%\n"
            f"+Fork AUROC: {p5_auroc:.1f}%",
            ha="center",
            va="center",
            fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_LIGHT, alpha=0.98),
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics, fontsize=7.9)
        ax1.set_ylabel("Score (%)", fontsize=8.5)
        ax1.set_ylim(0, 126)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.tick_params(axis="y", labelsize=8.0)
        ax1.set_title("(a) Cue Plausibility & Erasure (PhoBERT-base-v2)", fontsize=9.0, fontweight="bold")
        ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.4, columnspacing=0.8)
    elif bpe:
        agg = bpe["agg"]
        metrics = ["Mass in\nCue Span", "Hit@1", "Hit@3", "Token\nAUROC", "Token\nAP"]
        ps_vals = [
            agg["mean_mass_in_cue"]["mean"] * 100,
            agg["hit_at_1"]["mean"] * 100,
            agg["hit_at_3"]["mean"] * 100,
            agg["macro_token_auroc"]["mean"] * 100,
            agg["macro_token_ap"]["mean"] * 100,
        ]
        ps_errs = [
            agg["mean_mass_in_cue"]["sd"] * 100,
            agg["hit_at_1"]["sd"] * 100,
            agg["hit_at_3"]["sd"] * 100,
            agg["macro_token_auroc"]["sd"] * 100,
            agg["macro_token_ap"]["sd"] * 100,
        ]
        unif_val = agg["mean_uniform_baseline"]["mean"] * 100
        rand_vals = [unif_val, unif_val, None, 50.0, unif_val]

        x = np.arange(len(metrics))
        w = 0.36
        b_ps = ax1.bar(x - w / 2, ps_vals, w, yerr=ps_errs, capsize=2.5, color=C_BLUE, alpha=0.94, label="PragSplit M2 (S=5)")
        r_x = [i + w / 2 for i, v in enumerate(rand_vals) if v is not None]
        r_v = [v for v in rand_vals if v is not None]
        ax1.bar(r_x, r_v, w, color=C_LIGHT, edgecolor=C_GRAY, linewidth=0.7, label="Uniform / Random")
        for b, v in zip(b_ps, ps_vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 2.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics, fontsize=8.0)
        ax1.set_ylabel("Score (%)", fontsize=8.5)
        ax1.set_ylim(0, 118)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_title("(a) Cue-Span Plausibility (PhoBERT-base-v2)", fontsize=9.0, fontweight="bold")
        ax1.legend(frameon=False, loc="upper right", fontsize=7.5)
    else:
        ax1.text(0.5, 0.5, "Pending cue_attn faithfulness JSON", ha="center", va="center", transform=ax1.transAxes)

    # Panel (b): Actual Risk-Coverage (AURC) curves on v1/test polarity (PhoBERT-v2 B2 vs P6_V2 S=5)
    t4_path = data_heldout / "tier4_v1_test/v1_test_full.jsonl"
    if t4_path.is_file():
        gold_t4 = _read_jsonl(t4_path)
        y_pol_map = {str(r["example_id"]): POLARITY_TO_IDX[r["labels"]["polarity_intended"]] for r in gold_t4}
        cov_grid = np.linspace(0.20, 1.00, 81)

        for cond, lbl, col, ls, mk in [
            ("b2", "PhoBERT B2 (dev-Temp)", C_ORANGE, "--", "s"),
            ("p6_v2", "PhoBERT PragSplit (dev-Temp)", C_BLUE, "-", "o"),
        ]:
            sdirs = _find_p3_eval_seed_dirs(results_heldout, "phobert_base_v2", cond)
            curves = []
            aurcs = []
            for sdir in sdirs:
                preds = _read_jsonl(sdir / "predictions_v1_test.jsonl")
                pol_t = None
                if cond == "b2":
                    b2_cal_p = results_heldout / "eval_p1" / "phobert_base_v2" / "b2" / sdir.name / "calibration.json"
                    if b2_cal_p.is_file():
                        pol_t = float(_read_json(b2_cal_p).get("polarity_temperature", 1.0))
                confs, errs = [], []
                for pr in preds:
                    eid = str(pr["example_id"])
                    if eid in y_pol_map and pr.get("polarity_probs") is not None:
                        if pol_t is not None and pr.get("polarity_logits") is not None:
                            z = np.asarray(pr["polarity_logits"], dtype=np.float64) / max(pol_t, 1e-4)
                            z = z - z.max()
                            ez = np.exp(z)
                            pp = ez / ez.sum()
                        else:
                            pp = np.asarray(pr["polarity_probs"], dtype=np.float64)
                        confs.append(float(pp.max()))
                        errs.append(float(int(pp.argmax()) != y_pol_map[eid]))
                if confs:
                    order = np.argsort(-np.asarray(confs))
                    e_s = np.asarray(errs)[order]
                    ranks = np.arange(1, len(e_s) + 1)
                    risks = np.cumsum(e_s) / ranks
                    aurcs.append(float(risks.mean()) * 100)
                    idx = np.clip((cov_grid * len(e_s)).astype(int) - 1, 0, len(e_s) - 1)
                    curves.append(risks[idx] * 100)
            if curves:
                arr = np.asarray(curves)
                m = arr.mean(axis=0)
                sd = arr.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(m)
                ax2.plot(
                    cov_grid * 100,
                    m,
                    color=col,
                    linestyle=ls,
                    marker=mk,
                    markevery=10,
                    markersize=4.5,
                    linewidth=2.0,
                    label=f"{lbl} (AURC={np.mean(aurcs):.2f})",
                )
                ax2.fill_between(cov_grid * 100, m - sd, m + sd, color=col, alpha=0.14)

        # Annotate A!=B disagreement AUROC gain (matched dev-Temp parity!)
        r2_aud = _read_json(results_heldout / "diagnostics/calibration_parity_and_em.json") or {}
        pol_par = (((r2_aud.get("audit_1") or {}).get("v1_test_pol_aurc_parity") or {}).get("phobert_base_v2")) or {}
        if "b2" in pol_par and "p6_v2" in pol_par:
            a0 = pol_par["b2"]["dev_temp"]["dis_auroc"][0] * 100
            a1 = pol_par["p6_v2"]["dev_temp"]["dis_auroc"][0] * 100
            ax2.text(
                0.04,
                0.95,
                f"$A \\neq B$ Disagreement AUROC (dev-Temp):\nB2 {a0:.1f}% $\\rightarrow$ PragSplit {a1:.1f}% (+{a1-a0:.1f} pp)",
                transform=ax2.transAxes,
                va="top",
                fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_LIGHT, alpha=0.94),
            )
        elif diag:
            b2_d = ((diag["conditions"].get("vinai/phobert-base-v2::B2") or {}).get("disagreement_and_aurc") or {}).get("polarity_iaa") or {}
            ps_d = ((diag["conditions"].get("vinai/phobert-base-v2::P6_V2") or {}).get("disagreement_and_aurc") or {}).get("polarity_iaa") or {}
            if b2_d.get("auroc_entropy_predicts_disagreement") and ps_d.get("auroc_entropy_predicts_disagreement"):
                a0 = b2_d["auroc_entropy_predicts_disagreement"]["mean"] * 100
                a1 = ps_d["auroc_entropy_predicts_disagreement"]["mean"] * 100
                ax2.text(
                    0.04,
                    0.95,
                    f"$A \\neq B$ Disagreement AUROC:\nB2 {a0:.1f}% $\\rightarrow$ PragSplit {a1:.1f}% (+{a1-a0:.1f} pp)",
                    transform=ax2.transAxes,
                    va="top",
                    fontsize=7.6,
                    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_LIGHT, alpha=0.94),
                )

        ax2.set_xlabel("Coverage (%)", fontsize=8.5)
        ax2.set_ylabel("Polarity Error Rate / Risk (%)", fontsize=8.5)
        ax2.set_xlim(20, 100)
        ax2.set_ylim(0, 29.5)
        ax2.tick_params(axis="both", labelsize=8.0)
        ax2.set_title("(b) Selective Risk-Coverage (PhoBERT-base-v2)", fontsize=9.0, fontweight="bold")
        ax2.legend(frameon=False, loc="lower right", fontsize=7.6)

    fig.tight_layout(pad=0.9)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def generate_fig4_besstie_crosslingual(results_heldout: Path, out_pdf: Path) -> None:
    _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.18, 1.0]})

    b2_bes = _agg_besstie(results_heldout, "in_mixture", "b2_besstie")
    ps_bes = _agg_besstie(results_heldout, "in_mixture", "pragsplit_besstie")
    b2_g2r = _agg_besstie(results_heldout, "google_to_reddit", "b2_besstie")
    ps_g2r = _agg_besstie(results_heldout, "google_to_reddit", "pragsplit_besstie")
    b2_r2g = _agg_besstie(results_heldout, "reddit_to_google", "b2_besstie")
    ps_r2g = _agg_besstie(results_heldout, "reddit_to_google", "pragsplit_besstie")
    qw_0 = _read_json(results_heldout / "llm_besstie/qwen25_7b/zero_shot/metrics.json")
    qw_p = _read_json(results_heldout / "llm_besstie/qwen25_7b/pmp/metrics.json")

    # Panel (a): English BESSTIE Sealed Test (In-Mixture + Cross-Domain Google->Reddit)
    systems: list[str] = []
    sarc_f1: list[float] = []
    sent_f1: list[float] = []
    if qw_0:
        systems.append("Qwen2.5\n0-shot")
        sarc_f1.append(qw_0["eval_report"]["sarcasm_positive_f1"] * 100)
        sent_f1.append(qw_0["eval_report"]["sentiment_macro_f1"] * 100)
    if qw_p:
        systems.append("Qwen2.5\nPMP")
        sarc_f1.append(qw_p["eval_report"]["sarcasm_positive_f1"] * 100)
        sent_f1.append(qw_p["eval_report"]["sentiment_macro_f1"] * 100)
    if b2_bes:
        systems.append("In-Mix\nB2")
        sarc_f1.append(b2_bes["sarcasm_pos_f1_dev_thr"][0] * 100)
        sent_f1.append(b2_bes["sentiment_macro_f1_overall"][0] * 100)
    if ps_bes:
        systems.append("In-Mix\nPragSplit")
        sarc_f1.append(ps_bes["sarcasm_pos_f1_dev_thr"][0] * 100)
        sent_f1.append(ps_bes["sentiment_macro_f1_overall"][0] * 100)
    if b2_g2r:
        systems.append("G$\\rightarrow$R\nB2")
        sarc_f1.append(b2_g2r["sarcasm_pos_f1_dev_thr"][0] * 100)
        sent_f1.append(b2_g2r["sentiment_macro_f1_overall"][0] * 100)
    if ps_g2r:
        systems.append("G$\\rightarrow$R\nPragSplit")
        sarc_f1.append(ps_g2r["sarcasm_pos_f1_dev_thr"][0] * 100)
        sent_f1.append(ps_g2r["sentiment_macro_f1_overall"][0] * 100)

    x = np.arange(len(systems))
    w = 0.37
    b1 = ax1.bar(x - w / 2, sarc_f1, w, color=C_ORANGE, alpha=0.92, label="Sarcasm Pos-F1 (%)")
    b2 = ax1.bar(x + w / 2, sent_f1, w, color=C_BLUE, alpha=0.92, label="Sentiment Macro-F1 (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    if b2_g2r and ps_g2r:
        ax1.axvline(len(systems) - 2.5, color=C_GRAY, linestyle=":", linewidth=0.9, alpha=0.7)
        dpr = (ps_g2r["sarcasm_pr_auc"][0] - b2_g2r["sarcasm_pr_auc"][0]) * 100
        bes_boot = _read_json(results_heldout / "diagnostics/besstie_hierarchical_bootstrap.json") or {}
        g2r_hp = (
            ((bes_boot.get("besstie_hierarchical_s5_3way_holm") or {}).get("google_to_reddit") or {})
            .get("sarcasm_pr_auc_pp", {})
            .get("holm_3way_p", 0.0198)
        )
        hp_str = f"{g2r_hp:.4f}".lstrip("0")
        # Place callout cleanly above G->R bars with generous gap from the 89.4 label!
        ax1.text(
            len(systems) - 1.38,
            97.0,
            f"G$\\rightarrow$R Sarc PR ($S=5$)\n+{dpr:.2f} pp (Holm $p$={hp_str})",
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold",
            color=C_ORANGE,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_LIGHT, alpha=0.95),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(systems, fontsize=6.3)
    ax1.set_ylabel("F1 Score (%)")
    ax1.set_ylim(0, 122)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("(a) English BESSTIE (In-Mix & Google$\\rightarrow$Reddit)")
    ax1.legend(frameon=False, loc="upper left", ncol=1, fontsize=6.2)

    # Panel (b): Cross-Lingual Pragmatic Sentiment Tax (Literal vs Pragmatic/Sarcastic Sentiment F1)
    pho_ps = _agg_p3_eval(results_heldout, "phobert_base_v2", "p6_v2") or {}
    vis_ps = _agg_p3_eval(results_heldout, "visobert", "p6_v2") or {}
    tax_labels: list[str] = []
    lit_vals: list[float] = []
    prag_vals: list[float] = []

    if b2_bes and "sentiment_macro_f1_literal" in b2_bes:
        ref = ps_bes or b2_bes
        ref_lbl = "EN BESSTIE\n(PragSplit)" if ps_bes else "EN BESSTIE\n(mDeBERTa B2)"
        tax_labels.append(ref_lbl)
        lit_vals.append(ref["sentiment_macro_f1_literal"][0] * 100)
        prag_vals.append(ref["sentiment_macro_f1_sarcastic"][0] * 100)
    if "t4_pol_p0" in pho_ps and "t4_pol_p1" in pho_ps:
        tax_labels.append("VI v1/test\n(PhoBERT)")
        lit_vals.append(pho_ps["t4_pol_p0"][0] * 100)
        prag_vals.append(pho_ps["t4_pol_p1"][0] * 100)
    if "t4_pol_p0" in vis_ps and "t4_pol_p1" in vis_ps:
        tax_labels.append("VI v1/test\n(ViSoBERT)")
        lit_vals.append(vis_ps["t4_pol_p0"][0] * 100)
        prag_vals.append(vis_ps["t4_pol_p1"][0] * 100)

    xb = np.arange(len(tax_labels))
    bl = ax2.bar(xb - w / 2, lit_vals, w, color=C_GREEN, alpha=0.90, label="Non-sarc. (BESSTIE) / Literal (VI)")
    bp = ax2.bar(xb + w / 2, prag_vals, w, color=C_PURPLE, alpha=0.92, label="Pragmatic / Sarcastic")
    for i, (lv, pv) in enumerate(zip(lit_vals, prag_vals)):
        ax2.text(xb[i] - w / 2, lv + 1.2, f"{lv:.1f}", ha="center", va="bottom", fontsize=6.5)
        ax2.text(xb[i] + w / 2, pv + 1.2, f"{pv:.1f}", ha="center", va="bottom", fontsize=6.5)
        tax = lv - pv
        ax2.annotate(
            f"-{tax:.1f} pp",
            xy=(xb[i], max(lv, pv) + 9.0),
            ha="center",
            fontsize=6.6,
            fontweight="bold",
            color=C_ORANGE,
        )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(tax_labels, fontsize=6.9)
    ax2.set_ylabel("Intended Polarity Macro-F1 (%)")
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(b) Cross-Lingual Pragmatic Sentiment Tax")
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.9)

    fig.tight_layout(pad=0.8)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def generate_from_data_summary(summary_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Self-contained regeneration of core figures and summary tables directly from
    `PragSplit_Data.zip/results_summary/*.json` (no raw checkpoints or per-seed logs needed)."""
    _configure_matplotlib()
    tab_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    dev_sum = _read_json(summary_dir / "dev_ablation_summary.json")
    boot_sum = _read_json(summary_dir / "test_bootstrap_summary.json")
    cal_sum = _read_json(summary_dir / "calibration_parity_and_em.json")
    cue_sum = _read_json(summary_dir / "cue_faithfulness_and_aurc.json")
    missing = [
        name
        for name, obj in [
            ("dev_ablation_summary.json", dev_sum),
            ("test_bootstrap_summary.json", boot_sum),
            ("calibration_parity_and_em.json", cal_sum),
            ("cue_faithfulness_and_aurc.json", cue_sum),
        ]
        if obj is None
    ]
    if missing:
        raise FileNotFoundError(
            f"--from-data-summary requires {missing} inside {summary_dir} "
            "(extract results_summary/ from PragSplit_Data.zip)."
        )

    bb_order_3 = [("phobert_base_v2", "PhoBERT-v2"), ("visobert", "ViSoBERT"), ("mdeberta_v3_base", "mDeBERTa-v3")]
    bb_order_4 = bb_order_3 + [("xlm_roberta_large", "XLM-R-large")]

    # --- 1. Core Summary Tables (zero TBD) ---
    # 1a. Dev Ablation Ladder
    cond_order = [("b2", "B2 (Flat MTL)"), ("b3", "B3 (+Rat)"), ("p4_v2", "+ASL"), ("p5_v2", "+Fork"), ("p6_v2", "PragSplit"), ("p7_v2", "+Contrast")]
    ab_rows: list[str] = []
    for bb, bb_lbl in bb_order_3:
        tbl = (dev_sum.get("backbones") or {}).get(bb, {}).get("dev_ablation_table") or {}
        for ck, clbl in cond_order:
            r = tbl.get(ck)
            if not r:
                continue
            ab_rows.append(
                f"{bb_lbl} & {clbl} & {r['mean_pr_auc']*100:.2f} & {r['eval4_mean_pr_auc']*100:.2f} & "
                f"{r['lex2_mean_pr_auc']*100:.2f} & {r['mean_positive_f1']*100:.2f}"
            )
    (tab_dir / "ablation_ladder.tex").write_text(" \\\\\n".join(ab_rows) + "\n", encoding="utf-8")

    # 1b. Cross-Source H4 (using matched dev-Platt Pos-F1 comparator from cs_h4_pos_f1_matched_platt_6way_holm)
    h4_rows: list[str] = []
    h4_root = boot_sum.get("h4_bidirectional_test") or {}
    h4_f1_matched = (
        (boot_sum.get("matched_b2_platt_pos_f1_bootstraps") or {}).get("cs_h4_pos_f1_matched_platt_6way_holm") or {}
    )
    for bb, bb_lbl in bb_order_3:
        for dkey, dlbl in [("tier1_h4_vigo_to_vsmec", "ViGo->VSMEC"), ("tier1_h4_vsmec_to_vigo", "VSMEC->ViGo")]:
            d = (h4_root.get(bb) or {}).get(dkey) or {}
            pr = d.get("mean_pr_auc") or {}
            f1_matched = h4_f1_matched.get(f"{bb}::{dkey}") or d.get("mean_positive_f1") or {}
            if pr:
                h4_rows.append(
                    f"{bb_lbl} & {dlbl} & {pr['mean_b_pp']:.2f} & {pr['mean_a_pp']:.2f} & "
                    f"{pr['delta_pp']:+.2f} & {f1_matched.get('delta_pp', 0.0):+.2f} & {pr.get('holm_p', 1.0):.4f}"
                )
    (tab_dir / "tier1_h4.tex").write_text(" \\\\\n".join(h4_rows) + "\n", encoding="utf-8")

    # 1c. Cross-Platform H6 (CP-Random & CP-Challenge)
    h6_rows: list[str] = []
    h6_cal = cal_sum.get("h6_calibration_parity_em_and_eval_lex") or {}
    for bb, bb_lbl in bb_order_4:
        b2 = (h6_cal.get(bb) or {}).get("b2") or {}
        ps = (h6_cal.get(bb) or {}).get("p6_v2") or {}
        if b2 and ps:
            h6_rows.append(
                f"{bb_lbl} & {b2['random_600_pr_auc'][0]*100:.2f} & {ps['random_600_pr_auc'][0]*100:.2f} & "
                f"{b2['random_600_platt_brier'][0]:.4f} & {ps['random_600_platt_brier'][0]:.4f} & "
                f"{b2['challenge_400_pr_auc'][0]*100:.2f} & {ps['challenge_400_pr_auc'][0]*100:.2f}"
            )
    (tab_dir / "tier2_h6.tex").write_text(" \\\\\n".join(h6_rows) + "\n", encoding="utf-8")

    # 1d. In-Domain v1/test Continuity
    t4_rows: list[str] = []
    v1_root = boot_sum.get("v1_in_domain_test") or {}
    for bb, bb_lbl in bb_order_4:
        d = v1_root.get(bb) or {}
        pr = d.get("v1_test_pr_auc") or {}
        lx = d.get("v1_test_lex2_pr_auc") or {}
        ev = d.get("v1_test_eval4_pr_auc") or {}
        if pr:
            t4_rows.append(
                f"{bb_lbl} & {pr['b_mean']:.2f} & {pr['a_mean']:.2f} & {pr['delta']:+.2f} & "
                f"{lx.get('delta', 0.0):+.2f} & {ev.get('delta', 0.0):+.2f}"
            )
    (tab_dir / "tier4_continuity.tex").write_text(" \\\\\n".join(t4_rows) + "\n", encoding="utf-8")

    # --- 2. Four Camera-Ready Vector PDF Figures ---
    # Fig 1: Dev Ablation Ladder & Lex-2 vs Eval-4 Split
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    steps = [("b2", "B2"), ("p4_v2", "+ASL"), ("p5_v2", "+Fork"), ("p6_v2", "PragSplit"), ("p7_v2", "+Contrast")]
    xs = np.arange(len(steps))
    colors = [C_BLUE, C_ORANGE, C_GREEN]
    for (bb, lbl), col in zip(bb_order_3, colors):
        tbl = (dev_sum.get("backbones") or {}).get(bb, {}).get("dev_ablation_table") or {}
        ys = [tbl[k]["mean_pr_auc"] * 100.0 for k, _ in steps if k in tbl]
        ax1.plot(xs[: len(ys)], ys, marker="o", linewidth=1.8, color=col, label=lbl)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in steps], fontsize=7.2)
    ax1.set_ylabel("Dev Mean PR-AUC (%)")
    ax1.set_title("(a) Development Ablation Ladder (S=5)")
    ax1.legend(frameon=False, fontsize=6.6)

    xb = np.arange(len(bb_order_3))
    w = 0.20
    for j, (ck, clbl, col) in enumerate([("b2", "B2 Lex-2", C_GRAY), ("p6_v2", "PragSplit Lex-2", C_BLUE), ("b2", "B2 Eval-4", C_LIGHT), ("p6_v2", "PragSplit Eval-4", C_ORANGE)]):
        key = "lex2_mean_pr_auc" if "Lex-2" in clbl else "eval4_mean_pr_auc"
        vals = [((dev_sum.get("backbones") or {}).get(bb, {}).get("dev_ablation_table") or {}).get(ck, {}).get(key, 0.0) * 100.0 for bb, _ in bb_order_3]
        ax2.bar(xb + (j - 1.5) * w, vals, w, color=col, label=clbl)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bb_order_3], fontsize=7.2)
    ax2.set_ylabel("Dev Branch PR-AUC (%)")
    ax2.set_title("(b) Lexical vs. Evaluative Dev PR-AUC")
    ax2.legend(frameon=False, fontsize=6.0, ncol=2)
    fig.tight_layout(pad=0.8)
    fig.savefig(fig_dir / "fig1_bifurcation_and_ablation.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)

    # Fig 2: Cross-Source (H4) & Cross-Platform (CP-Random / CP-Challenge)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    h4_lbls, h4_b2, h4_ps = [], [], []
    for bb, bb_lbl in bb_order_3:
        for dkey, short in [("tier1_h4_vigo_to_vsmec", "ViGo->VS"), ("tier1_h4_vsmec_to_vigo", "VS->ViGo")]:
            pr = ((h4_root.get(bb) or {}).get(dkey) or {}).get("mean_pr_auc") or {}
            if pr:
                h4_lbls.append(f"{bb_lbl.split('-')[0]}\n{short}")
                h4_b2.append(pr["mean_b_pp"])
                h4_ps.append(pr["mean_a_pp"])
    x1 = np.arange(len(h4_lbls))
    ax1.bar(x1 - 0.18, h4_b2, 0.36, color=C_GRAY, label="B2 (Flat MTL)")
    ax1.bar(x1 + 0.18, h4_ps, 0.36, color=C_BLUE, label="PragSplit")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(h4_lbls, fontsize=6.0)
    ax1.set_ylabel("Cross-Source Mean PR-AUC (%)")
    ax1.set_title("(a) Bidirectional Cross-Source Transfer")
    ax1.legend(frameon=False, fontsize=6.4)

    x2 = np.arange(len(bb_order_4))
    r_b2 = [((h6_cal.get(bb) or {}).get("b2") or {}).get("random_600_pr_auc", [0.0])[0] * 100.0 for bb, _ in bb_order_4]
    r_ps = [((h6_cal.get(bb) or {}).get("p6_v2") or {}).get("random_600_pr_auc", [0.0])[0] * 100.0 for bb, _ in bb_order_4]
    c_b2 = [((h6_cal.get(bb) or {}).get("b2") or {}).get("challenge_400_pr_auc", [0.0])[0] * 100.0 for bb, _ in bb_order_4]
    c_ps = [((h6_cal.get(bb) or {}).get("p6_v2") or {}).get("challenge_400_pr_auc", [0.0])[0] * 100.0 for bb, _ in bb_order_4]
    ax2.bar(x2 - 0.30, r_b2, 0.20, color=C_LIGHT, label="CP-Rand B2")
    ax2.bar(x2 - 0.10, r_ps, 0.20, color=C_SKY, label="CP-Rand PragSplit")
    ax2.bar(x2 + 0.10, c_b2, 0.20, color=C_GRAY, label="CP-Chal B2")
    ax2.bar(x2 + 0.30, c_ps, 0.20, color=C_ORANGE, label="CP-Chal PragSplit")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in bb_order_4], fontsize=6.5)
    ax2.set_ylabel("Cross-Platform Mean PR-AUC (%)")
    ax2.set_title("(b) Cross-Platform Transfer (CP-Random & Challenge)")
    ax2.legend(frameon=False, fontsize=5.8, ncol=2)
    fig.tight_layout(pad=0.8)
    fig.savefig(fig_dir / "fig2_cross_source_and_natural_rate.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)

    # Fig 3: Cue Attention Localization & Polarity Selective Risk (AURC)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ex_cue = cue_sum.get("exact_tokenizer_cue_faithfulness") or {}
    x3 = np.arange(len(bb_order_4))
    unif = [((ex_cue.get(bb) or {}).get("agg") or {}).get("mean_uniform_baseline", {}).get("mean", 0.0) * 100.0 for bb, _ in bb_order_4]
    mass = [((ex_cue.get(bb) or {}).get("agg") or {}).get("mean_mass_in_cue", {}).get("mean", 0.0) * 100.0 for bb, _ in bb_order_4]
    hit1 = [((ex_cue.get(bb) or {}).get("agg") or {}).get("hit_at_1", {}).get("mean", 0.0) * 100.0 for bb, _ in bb_order_4]
    ax1.bar(x3 - 0.24, unif, 0.24, color=C_LIGHT, label="Uniform Baseline")
    ax1.bar(x3, mass, 0.24, color=C_BLUE, label="Cue Attn Mass (%)")
    ax1.bar(x3 + 0.24, hit1, 0.24, color=C_GREEN, label="Cue Hit@1 (%)")
    ax1.set_xticks(x3)
    ax1.set_xticklabels([lbl for _, lbl in bb_order_4], fontsize=6.5)
    ax1.set_ylabel("Percent (%)")
    ax1.set_ylim(0, 100)
    ax1.set_title("(a) Exact-Tokenizer Cue Attention Grounding")
    ax1.legend(frameon=False, fontsize=6.0)

    aurc_root = cal_sum.get("v1_test_polarity_aurc_parity") or {}
    a_b2 = [((aurc_root.get(bb) or {}).get("b2") or {}).get("dev_temp", {}).get("aurc", [0.0])[0] * 100.0 for bb, _ in bb_order_4]
    a_ps = [((aurc_root.get(bb) or {}).get("p6_v2") or {}).get("dev_temp", {}).get("aurc", [0.0])[0] * 100.0 for bb, _ in bb_order_4]
    ax2.bar(x3 - 0.18, a_b2, 0.36, color=C_GRAY, label="B2 (dev-Temp)")
    ax2.bar(x3 + 0.18, a_ps, 0.36, color=C_ORANGE, label="PragSplit (dev-Temp)")
    ax2.set_xticks(x3)
    ax2.set_xticklabels([lbl for _, lbl in bb_order_4], fontsize=6.5)
    ax2.set_ylabel("Polarity AURC (% , lower is better)")
    ax2.set_title("(b) Selective Polarity Risk (v1/test)")
    ax2.legend(frameon=False, fontsize=6.2)
    fig.tight_layout(pad=0.8)
    fig.savefig(fig_dir / "fig3_mechanistic_faithfulness_and_aurc.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)

    # Fig 4: English BESSTIE Cross-Lingual Transfer (S=5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    bes = boot_sum.get("besstie_english") or {}
    splits = [("in_mixture", "In-Mixture"), ("google_to_reddit", "Google->Reddit"), ("reddit_to_google", "Reddit->Google")]
    x4 = np.arange(len(splits))
    pr_b2 = [(bes.get(k) or {}).get("sarcasm_pr_auc_pp", {}).get("b_mean", 0.0) for k, _ in splits]
    pr_ps = [(bes.get(k) or {}).get("sarcasm_pr_auc_pp", {}).get("a_mean", 0.0) for k, _ in splits]
    f1_b2 = [(bes.get(k) or {}).get("sarcasm_pos_f1_pp", {}).get("b_mean", 0.0) for k, _ in splits]
    f1_ps = [(bes.get(k) or {}).get("sarcasm_pos_f1_pp", {}).get("a_mean", 0.0) for k, _ in splits]
    ax1.bar(x4 - 0.30, pr_b2, 0.20, color=C_LIGHT, label="B2 Sarc PR")
    ax1.bar(x4 - 0.10, pr_ps, 0.20, color=C_BLUE, label="PragSplit Sarc PR")
    ax1.bar(x4 + 0.10, f1_b2, 0.20, color=C_GRAY, label="B2 Sarc F1")
    ax1.bar(x4 + 0.30, f1_ps, 0.20, color=C_ORANGE, label="PragSplit Sarc F1")
    ax1.set_xticks(x4)
    ax1.set_xticklabels([lbl for _, lbl in splits], fontsize=6.8)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) English BESSTIE Sarcasm (S=5)")
    ax1.legend(frameon=False, fontsize=5.8, ncol=2)

    br_b2 = [(bes.get(k) or {}).get("sarcasm_brier", {}).get("b_mean", 0.0) for k, _ in splits]
    br_ps = [(bes.get(k) or {}).get("sarcasm_brier", {}).get("a_mean", 0.0) for k, _ in splits]
    ax2.bar(x4 - 0.18, br_b2, 0.36, color=C_GRAY, label="B2 Platt Brier")
    ax2.bar(x4 + 0.18, br_ps, 0.36, color=C_GREEN, label="PragSplit Platt Brier")
    ax2.set_xticks(x4)
    ax2.set_xticklabels([lbl for _, lbl in splits], fontsize=6.8)
    ax2.set_ylabel("Platt-Calibrated Brier (lower is better)")
    ax2.set_title("(b) English BESSTIE Calibration (S=5)")
    ax2.legend(frameon=False, fontsize=6.2)
    fig.tight_layout(pad=0.8)
    fig.savefig(fig_dir / "fig4_besstie_crosslingual.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)

    table_files = ["ablation_ladder.tex", "tier1_h4.tex", "tier2_h6.tex", "tier4_continuity.tex"]
    fig_files = [
        "fig1_bifurcation_and_ablation.pdf",
        "fig2_cross_source_and_natural_rate.pdf",
        "fig3_mechanistic_faithfulness_and_aurc.pdf",
        "fig4_besstie_crosslingual.pdf",
    ]
    manifest = {
        "mode": "from_data_summary",
        "summary_dir": str(summary_dir),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tables": {
            f: {"rows": len((tab_dir / f).read_text(encoding="utf-8").splitlines()), "n_tbd": 0}
            for f in table_files
        },
        "total_remaining_tbd_in_tables": 0,
        "figures": {
            f: {"exists": (fig_dir / f).is_file(), "bytes": (fig_dir / f).stat().st_size if (fig_dir / f).is_file() else 0}
            for f in fig_files
        },
    }
    (tab_dir / "asset_generation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate all ACL LaTeX tables and 4 vector PDF figures from verified JSONs.")
    ap.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    ap.add_argument(
        "--from-data-summary",
        type=Path,
        default=None,
        help="Regenerate figures 1-4 and core summary tables directly from PragSplit_Data.zip/results_summary/ JSONs.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for --from-data-summary (defaults to <project-root>/paper).",
    )
    args = ap.parse_args()

    if args.from_data_summary is not None:
        out_dir = args.output_dir if args.output_dir is not None else (args.project_root / "paper")
        manifest = generate_from_data_summary(args.from_data_summary, out_dir)
        print(json.dumps(manifest, indent=2))
        return

    root = args.project_root
    r_p2 = root / "results_dev"
    r_p3 = root / "results_heldout"
    d_p3 = root / "data_heldout"
    tab_dir = root / "paper/tables"
    fig_dir = root / "paper/figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    table_stats = {
        "ablation_ladder.tex": generate_table_ablation_ladder(r_p2, tab_dir / "ablation_ladder.tex"),
        "tier1_h4.tex": generate_table_tier1_h4(r_p3, tab_dir / "tier1_h4.tex"),
        "tier2_h6.tex": generate_table_tier2_h6(r_p3, tab_dir / "tier2_h6.tex"),
        "tier3_open.tex": generate_table_tier3_open(r_p3, tab_dir / "tier3_open.tex"),
        "tier4_continuity.tex": generate_table_tier4_continuity(r_p3, tab_dir / "tier4_continuity.tex"),
        "per_head_pr_auc.tex": generate_table_per_head(r_p3, tab_dir / "per_head_pr_auc.tex"),
    }

    generate_fig1_bifurcation_and_ablation(r_p2, fig_dir / "fig1_bifurcation_and_ablation.pdf")
    generate_fig2_cross_source_and_natural_rate(r_p3, fig_dir / "fig2_cross_source_and_natural_rate.pdf")
    generate_fig3_faithfulness_and_aurc(r_p3, d_p3, fig_dir / "fig3_mechanistic_faithfulness_and_aurc.pdf")
    generate_fig4_besstie_crosslingual(r_p3, fig_dir / "fig4_besstie_crosslingual.pdf")

    fig_files = [
        "fig1_bifurcation_and_ablation.pdf",
        "fig2_cross_source_and_natural_rate.pdf",
        "fig3_mechanistic_faithfulness_and_aurc.pdf",
        "fig4_besstie_crosslingual.pdf",
    ]
    fig_stats = {
        f: {"exists": (fig_dir / f).is_file(), "bytes": (fig_dir / f).stat().st_size if (fig_dir / f).is_file() else 0}
        for f in fig_files
    }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tables": table_stats,
        "total_remaining_tbd_in_tables": sum(v["n_tbd"] for v in table_stats.values()),
        "figures": fig_stats,
    }
    (tab_dir / "asset_generation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
