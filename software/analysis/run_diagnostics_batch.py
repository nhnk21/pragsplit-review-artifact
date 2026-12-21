"""Batch runner for held-out Confirmatory Diagnostics across all fetched seeds & backbones.

Produces `results_heldout/diagnostics/`:
  - `diagnostics_summary.json` & `diagnostics_summary.md`
  - `v1_test_human_cues.json` (lightweight 552-row human cue span index for exact tokenizer alignment on GPU hosts)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from scipy.stats import wilcoxon

from analysis.mechanistic_diagnostics import (
    evaluate_cue_attention_faithfulness,
    evaluate_disagreement_and_aurc,
)
from src.constants import POLARITY_TO_IDX, PRAG_HEADS
from src.data.supervision import extract_cue_spans, load_annotator_returns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_ROOT = Path(__file__).resolve().parents[1] / "data_external" / "release_metadata"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _agg_mean_sd(dicts: list[dict[str, Any]], keys: list[str]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for k in keys:
        vals = [d[k] for d in dicts if k in d and d[k] is not None and np.isfinite(d[k])]
        if not vals:
            out[k] = {"mean": None, "sd": None}
        else:
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": round(float(arr.mean()), 5),
                "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5),
            }
    return out


def _discover_seed_dirs(results_heldout: Path) -> dict[tuple[str, str], list[Path]]:
    """Discover all `(backbone, condition) -> [seed_dir, ...]` containing `predictions_v1_test.jsonl`."""
    found: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for pred_file in sorted(results_heldout.rglob("predictions_v1_test.jsonl")):
        seed_dir = pred_file.parent
        man_path = seed_dir / "heldout_eval_manifest.json"
        if man_path.is_file():
            man = json.loads(man_path.read_text(encoding="utf-8"))
            bb = str(man.get("backbone_name") or seed_dir.parent.parent.name)
            cond = str(man.get("condition") or seed_dir.parent.name)
            # Normalize local visobert path if needed
            if "visobert" in bb.lower():
                bb = "uitnlp/visobert"
        else:
            bb = seed_dir.parent.parent.name
            cond = seed_dir.parent.name
        found[(bb, cond)].append(seed_dir)
    return dict(found)


def _export_human_cues_cache(
    gold_t4: list[dict[str, Any]],
    ann_a: dict[str, dict[str, str]],
    ann_b: dict[str, dict[str, str]],
    out_path: Path,
) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for rec in gold_t4:
        eid = str(rec["example_id"])
        ci = extract_cue_spans(rec["text"], rec.get("text_phobert", rec["text"]), ann_a.get(eid), ann_b.get(eid))
        if ci["cue_mask"]:
            cache[eid] = {
                "text": rec["text"],
                "text_phobert": rec.get("text_phobert", rec["text"]),
                "cue_spans_char": ci["cue_spans_char"],
                "cue_spans_phobert_char": ci["cue_spans_phobert_char"],
                "cue_source": ci["cue_source"],
            }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cache


def _eval_h6_seed_summary(seed_dir: Path) -> dict[str, Any] | None:
    mh6_path = seed_dir / "metrics_h6.json"
    if not mh6_path.is_file():
        return None
    mh6 = json.loads(mh6_path.read_text(encoding="utf-8"))
    r600 = mh6.get("random_600") or {}
    c400 = mh6.get("challenge_400") or {}
    r_sarc = (r600.get("per_head") or {}).get("sarcasm") or {}
    c_sarc = (c400.get("per_head") or {}).get("sarcasm") or {}
    strata = mh6.get("length_strata") or {}

    def _pol_f1(section: dict[str, Any]) -> float | None:
        pol = section.get("polarity") or {}
        ov = pol.get("overall") or pol
        v = ov.get("macro_f1")
        return float(v) if v is not None else None

    out = {
        "r600_pr_auc": r600.get("mean_pr_auc"),
        "r600_pos_f1_dev": r600.get("mean_pos_f1_dev_thr"),
        "r600_fpr_dev": r600.get("mean_fpr_dev_thr"),
        "r600_brier_cal": r600.get("mean_brier_cal"),
        "r600_fpr_em": r600.get("mean_fpr_em"),
        "r600_sarc_fpr_dev": r_sarc.get("fpr_dev_thr"),
        "r600_sarc_pos_f1_dev": r_sarc.get("pos_f1_dev_thr"),
        "r600_pol_f1": _pol_f1(r600),
        "c400_pr_auc": c400.get("mean_pr_auc"),
        "c400_pos_f1_dev": c400.get("mean_pos_f1_dev_thr"),
        "c400_fpr_dev": c400.get("mean_fpr_dev_thr"),
        "c400_brier_cal": c400.get("mean_brier_cal"),
        "c400_sarc_fpr_dev": c_sarc.get("fpr_dev_thr"),
        "c400_sarc_pos_f1_dev": c_sarc.get("pos_f1_dev_thr"),
        "c400_pol_f1": _pol_f1(c400),
    }
    for st in ("short_le15", "mid_16_30", "long_gt30"):
        sd = strata.get(st) or {}
        out[f"stratum_{st}_pr_auc"] = sd.get("mean_pr_auc")
        out[f"stratum_{st}_pos_f1"] = sd.get("mean_pos_f1_dev_thr")
    return out


def _fmt(d: dict[str, float | None] | None, mult: float = 100.0, dec: int = 2) -> str:
    if not d or d.get("mean") is None:
        return "—"
    m = d["mean"] * mult
    s = d.get("sd")
    if s is None or s == 0.0:
        return f"{m:.{dec}f}"
    return f"{m:.{dec}f}±{s * mult:.{dec}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-heldout", type=Path, default=PROJECT_ROOT / "results_heldout")
    ap.add_argument("--data-heldout", type=Path, default=PROJECT_ROOT / "data_heldout")
    ap.add_argument("--metadata-dir", type=Path, default=METADATA_ROOT)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results_heldout/diagnostics")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gold_t4 = _load_jsonl(args.data_heldout / "tier4_v1_test/v1_test_full.jsonl")
    ann_a = load_annotator_returns(args.metadata_dir / "annotator/01_annotator_A")
    ann_b = load_annotator_returns(args.metadata_dir / "annotator/01_annotator_B")

    cue_cache = _export_human_cues_cache(gold_t4, ann_a, ann_b, args.out_dir / "v1_test_human_cues.json")
    groups = _discover_seed_dirs(args.results_heldout)

    summary_out: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_v1_test_human_cued": len(cue_cache),
        "conditions": {},
    }

    md_lines = [
        "# held-out Confirmatory Diagnostics Summary",
        "",
        f"- **Generated UTC:** `{summary_out['generated_at_utc']}`",
        f"- **v1/test Human-Cued Rows (`Ann A/B`):** `{len(cue_cache)} / {len(gold_t4)}`",
        "",
        "## 1. `cue_attn` Span Attribution Faithfulness (Unseen `v1/test` Human `cue_texts`)",
        "",
        "| Backbone | Cond | Seeds | Align | Mass in Cue vs Uniform | Enrichment (×) | Hit@1 vs Rand | Hit@3 | Token AUROC (Mac / Mic) | Token AP | Max Wilcoxon p |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    aurc_lines = [
        "",
        "## 2. Human `Ann A != Ann B` Disagreement Uncertainty & Selective Prediction (`AURC`, `v1/test`)",
        "",
        "| Backbone | Cond | Seeds | Prag AURC (Exact / E-AURC) | Pol AURC (All / E-AURC / R@80%) | Prag `A!=B` Ent-AUROC (Ratio) | Prag PR-AUC (`A==B` vs `A!=B`) | Pol `A!=B` Ent-AUROC (Ratio) | Pol F1 (`A==B` vs `A!=B`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    h6_lines = [
        "",
        "## 3. Untouched `H6` Natural-Rate (`0.83%` Sarcasm) & Length-Strata Breakdown",
        "",
        "| Backbone | Cond | Seeds | `r600` PR-AUC | `r600` PosF1 / FPR | `r600` Sarc FPR / F1 | `r600` Brier | `c400` PR-AUC / PosF1 | Length PR (`<=15` / `16-30` / `>30`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for (bb, cond), seed_dirs in sorted(groups.items()):
        use_pho = "phobert" in bb.lower()
        faith_seeds: list[dict[str, Any]] = []
        aurc_prag_seeds: list[dict[str, Any]] = []
        aurc_pol_seeds: list[dict[str, Any]] = []
        iaa_prag_seeds: list[dict[str, Any]] = []
        iaa_pol_seeds: list[dict[str, Any]] = []
        h6_seeds: list[dict[str, Any]] = []

        for sdir in sorted(seed_dirs):
            preds = _load_jsonl(sdir / "predictions_v1_test.jsonl")
            thr = None
            mt4_path = sdir / "metrics_v1_test.json"
            if mt4_path.is_file():
                mt4 = json.loads(mt4_path.read_text(encoding="utf-8"))
                thr = (mt4.get("pragmatic_dev_threshold") or {}).get("thresholds")

            # Diagnostic 1: cue_attn faithfulness (only if cue_attn present)
            if preds and "cue_attn" in preds[0]:
                f_rep = evaluate_cue_attention_faithfulness(
                    gold_t4, preds, ann_a, ann_b, use_phobert_text=use_pho, backbone_name=bb
                )
                if f_rep.get("n_cued_evaluated", 0) > 0:
                    faith_seeds.append(f_rep)

            # Diagnostic 2: A!=B disagreement + AURC
            a_rep = evaluate_disagreement_and_aurc(gold_t4, preds, thresholds=thr)
            aurc_prag_seeds.append(a_rep["pragmatic_aurc_exact_match"])
            if "polarity_aurc" in a_rep:
                aurc_pol_seeds.append(a_rep["polarity_aurc"])
            if "pragmatic_iaa_disagreement" in a_rep:
                iaa_prag_seeds.append(a_rep["pragmatic_iaa_disagreement"])
            if "polarity_iaa_disagreement" in a_rep:
                iaa_pol_seeds.append(a_rep["polarity_iaa_disagreement"])

            # Diagnostic 3: H6 summary
            h6_s = _eval_h6_seed_summary(sdir)
            if h6_s is not None:
                h6_seeds.append(h6_s)

        key = f"{bb}::{cond}"
        cond_res: dict[str, Any] = {
            "backbone": bb,
            "condition": cond,
            "n_seeds": len(seed_dirs),
            "seeds": [d.name for d in sorted(seed_dirs)],
        }

        if faith_seeds:
            f_agg = _agg_mean_sd(
                faith_seeds,
                [
                    "mean_mass_in_cue",
                    "mean_uniform_baseline",
                    "mean_mass_gain",
                    "mean_enrichment_ratio",
                    "hit_at_1",
                    "random_hit_at_1",
                    "hit_at_3",
                    "macro_token_auroc",
                    "micro_token_auroc",
                    "macro_token_ap",
                ],
            )
            max_p = max(x["wilcoxon_mass_gt_uniform_p"] for x in faith_seeds)
            cond_res["cue_attn_faithfulness"] = {
                "alignment_mode": faith_seeds[0]["alignment_mode"],
                "n_cued_evaluated": faith_seeds[0]["n_cued_evaluated"],
                "agg": f_agg,
                "max_wilcoxon_p": max_p,
                "per_seed": [
                    {k: v for k, v in x.items() if k not in ("top_10_faithful_examples", "bottom_5_examples")}
                    for x in faith_seeds
                ],
                "seed0_top10_examples": faith_seeds[0].get("top_10_faithful_examples", [])[:10],
            }
            md_lines.append(
                f"| `{bb}` | `{cond}` | {len(faith_seeds)} | `{faith_seeds[0]['alignment_mode']}` | "
                f"{_fmt(f_agg['mean_mass_in_cue'])}% vs {_fmt(f_agg['mean_uniform_baseline'])}% | "
                f"**{_fmt(f_agg['mean_enrichment_ratio'], mult=1.0, dec=3)}×** | "
                f"{_fmt(f_agg['hit_at_1'])}% vs {_fmt(f_agg['random_hit_at_1'])}% | "
                f"{_fmt(f_agg['hit_at_3'])}% | "
                f"{_fmt(f_agg['macro_token_auroc'])} / {_fmt(f_agg['micro_token_auroc'])} | "
                f"{_fmt(f_agg['macro_token_ap'])} | `{max_p:.2e}` |"
            )

        aprag_agg = _agg_mean_sd(aurc_prag_seeds, ["aurc", "e_aurc", "risk_at_80", "risk_at_90", "risk_at_100"])
        apol_agg = _agg_mean_sd(aurc_pol_seeds, ["aurc", "e_aurc", "risk_at_80", "risk_at_90", "risk_at_100"])
        iprag_agg = _agg_mean_sd(
            iaa_prag_seeds,
            ["auroc_entropy_predicts_disagreement", "entropy_ratio_dis_over_unam", "mean_pr_auc_unanimous", "mean_pr_auc_disagreed"],
        )
        ipol_agg = _agg_mean_sd(
            iaa_pol_seeds,
            ["auroc_entropy_predicts_disagreement", "entropy_ratio_dis_over_unam", "macro_f1_unanimous", "macro_f1_disagreed"],
        )
        cond_res["disagreement_and_aurc"] = {
            "pragmatic_aurc_exact": aprag_agg,
            "polarity_aurc": apol_agg,
            "pragmatic_iaa": iprag_agg,
            "polarity_iaa": ipol_agg,
        }
        aurc_lines.append(
            f"| `{bb}` | `{cond}` | {len(seed_dirs)} | "
            f"{_fmt(aprag_agg['aurc'], mult=100, dec=2)} / {_fmt(aprag_agg['e_aurc'], mult=100, dec=2)} | "
            f"{_fmt(apol_agg['aurc'], mult=100, dec=2)} / {_fmt(apol_agg['e_aurc'], mult=100, dec=2)} / {_fmt(apol_agg['risk_at_80'], mult=100, dec=2)}% | "
            f"{_fmt(iprag_agg['auroc_entropy_predicts_disagreement'])} ({_fmt(iprag_agg['entropy_ratio_dis_over_unam'], mult=1.0, dec=2)}×) | "
            f"{_fmt(iprag_agg['mean_pr_auc_unanimous'])} vs {_fmt(iprag_agg['mean_pr_auc_disagreed'])} | "
            f"{_fmt(ipol_agg['auroc_entropy_predicts_disagreement'])} ({_fmt(ipol_agg['entropy_ratio_dis_over_unam'], mult=1.0, dec=2)}×) | "
            f"{_fmt(ipol_agg['macro_f1_unanimous'])} vs {_fmt(ipol_agg['macro_f1_disagreed'])} |"
        )

        if h6_seeds:
            h6_agg = _agg_mean_sd(h6_seeds, list(h6_seeds[0].keys()))
            cond_res["h6_summary"] = h6_agg
            h6_lines.append(
                f"| `{bb}` | `{cond}` | {len(h6_seeds)} | "
                f"{_fmt(h6_agg['r600_pr_auc'])} | {_fmt(h6_agg['r600_pos_f1_dev'])} / {_fmt(h6_agg['r600_fpr_dev'])}% | "
                f"{_fmt(h6_agg['r600_sarc_fpr_dev'])}% / {_fmt(h6_agg['r600_sarc_pos_f1_dev'])} | "
                f"{_fmt(h6_agg['r600_brier_cal'], mult=1.0, dec=4)} | "
                f"{_fmt(h6_agg['c400_pr_auc'])} / {_fmt(h6_agg['c400_pos_f1_dev'])} | "
                f"{_fmt(h6_agg['stratum_short_le15_pr_auc'])} / {_fmt(h6_agg['stratum_mid_16_30_pr_auc'])} / {_fmt(h6_agg['stratum_long_gt30_pr_auc'])} |"
            )

        summary_out["conditions"][key] = cond_res

    summary_out["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "diagnostics_summary.json").write_text(
        json.dumps(summary_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    full_md = "\n".join(md_lines + aurc_lines + h6_lines) + "\n"
    (args.out_dir / "diagnostics_summary.md").write_text(full_md, encoding="utf-8")
    print(full_md)
    print(f"Elapsed: {summary_out['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
