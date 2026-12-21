"""held-out Confirmatory Diagnostics:
1. `cue_attn` Span Attribution Faithfulness (`P6_V2` vs uniform random baseline vs human `Ann A/B` `cue_texts`).
2. Human Annotator Disagreement (`Ann A != Ann B`) Uncertainty Alignment & Selective Prediction (`AURC`, `E-AURC`, Risk@80/90%).
3. Untouched `H6` 50-Item Blind Spot-Check Export + Natural-Rate Collapse Showcase (`random_600`, `challenge_400`, `length_strata`).

Designed to execute in <10s once held-out predictions (`predictions_v1_test.jsonl`, `predictions_h6.jsonl`,
and local 7B LLM outputs) land under `results_heldout/`. Supports exact HF tokenizer alignment when
`transformers` is installed (e.g. on GPU servers) and deterministic char-proportional alignment on
CPU-only hosts without `transformers`.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.constants import POLARITY_TO_IDX, PRAG_HEADS
from src.data.supervision import extract_cue_spans, load_annotator_returns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_ROOT = Path(__file__).resolve().parents[1] / "data_external" / "release_metadata"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _binary_entropy(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def _multiclass_entropy(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    pc = np.clip(p, eps, 1.0)
    pc = pc / np.sum(pc, axis=-1, keepdims=True)
    return -np.sum(pc * np.log(pc), axis=-1)


def compute_aurc(confidences: np.ndarray, errors: np.ndarray) -> dict[str, float]:
    """Compute Area Under Risk-Coverage Curve (AURC), Excess-AURC (E-AURC), and Risk@80%/90%."""
    conf = np.asarray(confidences, dtype=np.float64)
    err = np.asarray(errors, dtype=np.float64)
    n = len(err)
    if n == 0:
        return {"aurc": float("nan"), "e_aurc": float("nan"), "risk_at_100": float("nan")}

    order = np.argsort(-conf, kind="mergesort")
    err_sorted = err[order]
    cum_err = np.cumsum(err_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / ranks
    aurc = float(np.mean(risks))

    # Optimal AURC (oracle ordering: all correct first, then all errors)
    r_total = float(np.mean(err))
    n_correct = int(round((1.0 - r_total) * n))
    oracle_err = np.zeros(n, dtype=np.float64)
    if n_correct < n:
        oracle_err[n_correct:] = 1.0
    oracle_aurc = float(np.mean(np.cumsum(oracle_err) / ranks))
    e_aurc = float(aurc - oracle_aurc)

    def _risk_at(cov: float) -> float:
        k = max(1, min(n, int(round(cov * n))))
        return float(risks[k - 1])

    return {
        "n": int(n),
        "aurc": round(aurc, 5),
        "oracle_aurc": round(oracle_aurc, 5),
        "e_aurc": round(e_aurc, 5),
        "risk_at_50": round(_risk_at(0.50), 5),
        "risk_at_80": round(_risk_at(0.80), 5),
        "risk_at_90": round(_risk_at(0.90), 5),
        "risk_at_100": round(r_total, 5),
    }


def _align_cue_mask_char_proportional(
    text: str,
    char_spans: list[list[int]],
    n_tokens: int,
) -> np.ndarray:
    """Map `[start, end)` char spans onto `n_tokens` sequence (excluding [CLS]/[SEP] at 0 and -1)."""
    mask = np.zeros(n_tokens, dtype=np.int64)
    if n_tokens <= 2 or not text or not char_spans:
        return mask
    L = len(text)
    n_inner = n_tokens - 2
    for t in range(n_inner):
        c0 = (t / n_inner) * L
        c1 = ((t + 1) / n_inner) * L
        for s, e in char_spans:
            if c1 > s and c0 < e:
                mask[t + 1] = 1
                break
    return mask


def _align_cue_mask_tokenizer(
    tokenizer: Any,
    text: str,
    char_spans: list[list[int]],
    n_tokens: int,
    max_length: int = 192,
) -> np.ndarray:
    """Exact token alignment via `src.data.dataset.align_char_spans_to_tokens_fallback` when HF tokenizer exists."""
    from src.data.dataset import align_char_spans_to_tokens_fallback

    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=getattr(tokenizer, "is_fast", False),
    )
    ids = enc["input_ids"]
    mask = np.zeros(n_tokens, dtype=np.int64)
    if getattr(tokenizer, "is_fast", False) and "offset_mapping" in enc:
        for i, (s, e) in enumerate(enc["offset_mapping"][:n_tokens]):
            if s == e == 0:
                continue
            if any(e > cs and s < ce for cs, ce in char_spans):
                mask[i] = 1
    else:
        toks = tokenizer.convert_ids_to_tokens(ids)
        aligned = align_char_spans_to_tokens_fallback(text, toks, char_spans)
        for i in range(min(n_tokens, len(aligned))):
            mask[i] = int(aligned[i])
    return mask


def evaluate_cue_attention_faithfulness(
    gold_records: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    ann_a: dict[str, dict[str, str]],
    ann_b: dict[str, dict[str, str]],
    *,
    use_phobert_text: bool = False,
    backbone_name: str | None = None,
    max_length: int = 192,
) -> dict[str, Any]:
    """Diagnostic 1: Evaluate `cue_attn` faithfulness against unseen human `Ann A/B` `cue_texts` spans."""
    pred_by_id = {str(r["example_id"]): r for r in pred_rows}

    tokenizer = None
    alignment_mode = "char_proportional_fallback"
    if backbone_name:
        try:
            from transformers import AutoTokenizer  # type: ignore

            tokenizer = AutoTokenizer.from_pretrained(backbone_name)
            alignment_mode = "exact_tokenizer"
        except Exception:
            tokenizer = None

    masses: list[float] = []
    uniforms: list[float] = []
    enrichments: list[float] = []
    hit1: list[int] = []
    hit3: list[int] = []
    rand_hit1: list[float] = []
    aurocs: list[float] = []
    aps: list[float] = []
    pooled_scores: list[float] = []
    pooled_labels: list[int] = []
    qualitative: list[dict[str, Any]] = []

    n_with_attn = 0
    for rec in gold_records:
        eid = str(rec["example_id"])
        pr = pred_by_id.get(eid)
        if not pr or "cue_attn" not in pr or not pr["cue_attn"]:
            continue
        n_with_attn += 1
        attn = np.asarray(pr["cue_attn"], dtype=np.float64)
        n_tok = len(attn)
        if n_tok <= 2:
            continue

        cue_info = extract_cue_spans(rec["text"], rec.get("text_phobert", rec["text"]), ann_a.get(eid), ann_b.get(eid))
        if not cue_info["cue_mask"]:
            continue

        txt = rec.get("text_phobert", rec["text"]) if use_phobert_text else rec["text"]
        spans = cue_info["cue_spans_phobert_char"] if use_phobert_text else cue_info["cue_spans_char"]
        if not spans:
            continue

        if tokenizer is not None:
            tmask = _align_cue_mask_tokenizer(tokenizer, txt, spans, n_tok, max_length=max_length)
        else:
            tmask = _align_cue_mask_char_proportional(txt, spans, n_tok)

        # Evaluate strictly over interior non-special tokens [1:-1]
        inner_attn = attn[1:-1]
        inner_mask = tmask[1:-1]
        n_inner = len(inner_attn)
        n_pos = int(inner_mask.sum())
        if n_inner == 0 or n_pos == 0 or n_pos == n_inner:
            continue

        # Normalize attention mass over interior tokens
        s_inner = float(inner_attn.sum())
        norm_attn = inner_attn / s_inner if s_inner > 0 else np.full(n_inner, 1.0 / n_inner)
        mass = float(norm_attn[inner_mask == 1].sum())
        unif = float(n_pos / n_inner)
        enrich = mass / max(1e-9, unif)

        top_order = np.argsort(-norm_attn)
        h1 = int(inner_mask[top_order[0]] == 1)
        h3 = int(np.any(inner_mask[top_order[: min(3, n_inner)]] == 1))

        masses.append(mass)
        uniforms.append(unif)
        enrichments.append(enrich)
        hit1.append(h1)
        hit3.append(h3)
        rand_hit1.append(unif)
        aurocs.append(float(roc_auc_score(inner_mask, norm_attn)))
        aps.append(float(average_precision_score(inner_mask, norm_attn)))
        pooled_scores.extend(norm_attn.tolist())
        pooled_labels.extend(inner_mask.tolist())

        qualitative.append(
            {
                "example_id": eid,
                "text": rec["text"][:160],
                "cue_source": cue_info["cue_source"],
                "spans": spans,
                "mass_in_cue": round(mass, 4),
                "uniform_baseline": round(unif, 4),
                "enrichment": round(enrich, 3),
                "hit1": h1,
                "hit3": h3,
            }
        )

    if not masses:
        return {
            "n_rows_with_cue_attn": n_with_attn,
            "n_cued_evaluated": 0,
            "alignment_mode": alignment_mode,
            "status": "no_cued_rows_with_cue_attn",
        }

    m_arr = np.asarray(masses, dtype=np.float64)
    u_arr = np.asarray(uniforms, dtype=np.float64)
    diff = m_arr - u_arr
    try:
        w_stat, w_p = wilcoxon(diff, alternative="greater")
        w_p = float(w_p)
    except Exception:
        w_p = float("nan")

    # 2,000-resample bootstrap CI for mean enrichment & mass gain
    rng = np.random.default_rng(17)
    idx_b = rng.integers(0, len(m_arr), size=(2000, len(m_arr)))
    gain_b = diff[idx_b].mean(axis=1)
    enr_b = np.asarray(enrichments, dtype=np.float64)[idx_b].mean(axis=1)

    qualitative.sort(key=lambda x: x["enrichment"], reverse=True)
    return {
        "alignment_mode": alignment_mode,
        "n_rows_with_cue_attn": n_with_attn,
        "n_cued_evaluated": len(masses),
        "mean_mass_in_cue": round(float(m_arr.mean()), 5),
        "mean_uniform_baseline": round(float(u_arr.mean()), 5),
        "mean_mass_gain": round(float(diff.mean()), 5),
        "mass_gain_ci95": [round(float(np.percentile(gain_b, 2.5)), 5), round(float(np.percentile(gain_b, 97.5)), 5)],
        "mean_enrichment_ratio": round(float(np.mean(enrichments)), 4),
        "median_enrichment_ratio": round(float(np.median(enrichments)), 4),
        "enrichment_ci95": [round(float(np.percentile(enr_b, 2.5)), 4), round(float(np.percentile(enr_b, 97.5)), 4)],
        "wilcoxon_mass_gt_uniform_p": w_p,
        "hit_at_1": round(float(np.mean(hit1)), 4),
        "random_hit_at_1": round(float(np.mean(rand_hit1)), 4),
        "hit_at_3": round(float(np.mean(hit3)), 4),
        "macro_token_auroc": round(float(np.mean(aurocs)), 4),
        "macro_token_ap": round(float(np.mean(aps)), 4),
        "micro_token_auroc": round(float(roc_auc_score(pooled_labels, pooled_scores)), 4),
        "top_10_faithful_examples": qualitative[:10],
        "bottom_5_examples": qualitative[-5:],
    }


def evaluate_disagreement_and_aurc(
    gold_records: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    *,
    prob_key: str = "prag_probs_cal",
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Diagnostic 2: Human A!=B Disagreement uncertainty separation + Selective Prediction AURC."""
    pred_by_id = {str(r["example_id"]): r for r in pred_rows}
    matched_g = [r for r in gold_records if str(r["example_id"]) in pred_by_id]
    n = len(matched_g)
    if n == 0:
        return {"n": 0, "status": "no_matched_predictions"}

    y_prag = np.zeros((n, 6), dtype=np.int64)
    p_prag = np.zeros((n, 6), dtype=np.float64)
    y_pol = np.full((n,), -1, dtype=np.int64)
    p_pol = np.zeros((n, 3), dtype=np.float64)
    has_pol = False

    unam_prag = np.full((n,), -1, dtype=np.int64)
    unam_pol = np.full((n,), -1, dtype=np.int64)

    for i, rec in enumerate(matched_g):
        eid = str(rec["example_id"])
        pr = pred_by_id[eid]
        lbls = rec["labels"]
        for j, h in enumerate(PRAG_HEADS):
            y_prag[i, j] = int(lbls[h])
        probs_vec = pr.get(prob_key) or pr.get("prag_probs_raw")
        if isinstance(probs_vec, dict):
            p_prag[i] = [float(probs_vec[h]) for h in PRAG_HEADS]
        else:
            p_prag[i] = np.asarray(probs_vec, dtype=np.float64)

        pol_str = lbls.get("polarity_intended")
        if pol_str in POLARITY_TO_IDX:
            y_pol[i] = POLARITY_TO_IDX[pol_str]
        if "polarity_probs" in pr and pr["polarity_probs"] is not None:
            has_pol = True
            p_pol[i] = np.asarray(pr["polarity_probs"], dtype=np.float64)

        meta = rec.get("meta") or {}
        if meta.get("human_unanimous_prag") is not None:
            unam_prag[i] = int(bool(meta["human_unanimous_prag"]))
        if meta.get("human_unanimous_pol") is not None:
            unam_pol[i] = int(bool(meta["human_unanimous_pol"]))

    thr = np.asarray(thresholds if thresholds is not None else [0.5] * 6, dtype=np.float64)
    prag_ent = _binary_entropy(p_prag).mean(axis=1)  # row-level mean binary entropy
    prag_conf = 1.0 - (prag_ent / np.log(2.0))
    # Row-level pragmatic error: any head wrong (exact-match error) & Hamming error rate
    pred_prag = (p_prag >= thr[None, :]).astype(np.int64)
    exact_err = (pred_prag != y_prag).any(axis=1).astype(np.float64)
    hamming_err = (pred_prag != y_prag).mean(axis=1).astype(np.float64)

    out: dict[str, Any] = {
        "n": n,
        "pragmatic_aurc_exact_match": compute_aurc(prag_conf, exact_err),
        "pragmatic_aurc_hamming": compute_aurc(prag_conf, hamming_err),
    }

    # Unanimous (A==B) vs Disagreed (A!=B) pragmatic breakdown
    valid_iaa = unam_prag >= 0
    if np.any(valid_iaa):
        is_dis = (unam_prag[valid_iaa] == 0).astype(np.int64)
        ent_v = prag_ent[valid_iaa]
        u_mask = unam_prag == 1
        d_mask = unam_prag == 0
        mwu_p = float(mannwhitneyu(ent_v[is_dis == 1], ent_v[is_dis == 0], alternative="greater").pvalue) if (is_dis.sum() > 0 and (1 - is_dis).sum() > 0) else float("nan")

        def _prag_slice_pr(mask: np.ndarray) -> float:
            aps = []
            for j in range(6):
                yj = y_prag[mask, j]
                if yj.sum() > 0 and (1 - yj).sum() > 0:
                    aps.append(float(average_precision_score(yj, p_prag[mask, j])))
            return round(float(np.mean(aps)), 5) if aps else float("nan")

        out["pragmatic_iaa_disagreement"] = {
            "n_unanimous": int(u_mask.sum()),
            "n_disagreed": int(d_mask.sum()),
            "mean_entropy_unanimous": round(float(prag_ent[u_mask].mean()), 5),
            "mean_entropy_disagreed": round(float(prag_ent[d_mask].mean()), 5),
            "entropy_ratio_dis_over_unam": round(float(prag_ent[d_mask].mean() / max(1e-9, prag_ent[u_mask].mean())), 4),
            "auroc_entropy_predicts_disagreement": round(float(roc_auc_score(is_dis, ent_v)), 4),
            "mannwhitney_dis_gt_unam_p": mwu_p,
            "mean_pr_auc_unanimous": _prag_slice_pr(u_mask),
            "mean_pr_auc_disagreed": _prag_slice_pr(d_mask),
            "exact_err_unanimous": round(float(exact_err[u_mask].mean()), 5),
            "exact_err_disagreed": round(float(exact_err[d_mask].mean()), 5),
        }

    # Polarity selective prediction + A!=B breakdown
    if has_pol:
        valid_pol = y_pol >= 0
        pol_pred = p_pol.argmax(axis=1)
        pol_err = (pol_pred != y_pol).astype(np.float64)
        pol_conf = p_pol.max(axis=1)
        pol_ent = _multiclass_entropy(p_pol)

        out["polarity_aurc"] = compute_aurc(pol_conf[valid_pol], pol_err[valid_pol])

        valid_pol_iaa = valid_pol & (unam_pol >= 0)
        if np.any(valid_pol_iaa):
            is_dis_p = (unam_pol[valid_pol_iaa] == 0).astype(np.int64)
            ent_pv = pol_ent[valid_pol_iaa]
            u_pm = valid_pol & (unam_pol == 1)
            d_pm = valid_pol & (unam_pol == 0)
            mwu_pp = float(mannwhitneyu(ent_pv[is_dis_p == 1], ent_pv[is_dis_p == 0], alternative="greater").pvalue) if (is_dis_p.sum() > 0 and (1 - is_dis_p).sum() > 0) else float("nan")
            out["polarity_iaa_disagreement"] = {
                "n_unanimous": int(u_pm.sum()),
                "n_disagreed": int(d_pm.sum()),
                "mean_entropy_unanimous": round(float(pol_ent[u_pm].mean()), 5),
                "mean_entropy_disagreed": round(float(pol_ent[d_pm].mean()), 5),
                "entropy_ratio_dis_over_unam": round(float(pol_ent[d_pm].mean() / max(1e-9, pol_ent[u_pm].mean())), 4),
                "auroc_entropy_predicts_disagreement": round(float(roc_auc_score(is_dis_p, ent_pv)), 4),
                "mannwhitney_dis_gt_unam_p": mwu_pp,
                "macro_f1_unanimous": round(float(f1_score(y_pol[u_pm], pol_pred[u_pm], labels=[0, 1, 2], average="macro", zero_division=0)), 5),
                "macro_f1_disagreed": round(float(f1_score(y_pol[d_pm], pol_pred[d_pm], labels=[0, 1, 2], average="macro", zero_division=0)), 5),
                "accuracy_unanimous": round(float((pol_pred[u_pm] == y_pol[u_pm]).mean()), 5),
                "accuracy_disagreed": round(float((pol_pred[d_pm] == y_pol[d_pm]).mean()), 5),
            }

    return out


def build_h6_spotcheck_50(
    h6_random: list[dict[str, Any]],
    h6_challenge: list[dict[str, Any]],
    *,
    model_preds: dict[str, dict[str, dict[str, Any]]] | None = None,
    seed: int = 20261206,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deterministic stratified 50-item H6 spot-check (25 random_600 + 25 challenge_400).

    Emits:
      - `blind_rows`: text + metadata + anonymized predictions (ZERO gold labels — safe for blind review)
      - `keyed_rows`: full gold labels + model predictions + automatic error bucket tags
      - `summary`: stratum & source distribution summary
    """
    rng = random.Random(seed)

    def _stratified_sample(rows: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
        pos_rows = sorted([r for r in rows if any(int(r["labels"][h]) == 1 for h in PRAG_HEADS)], key=lambda x: x["example_id"])
        neg_rows = sorted([r for r in rows if all(int(r["labels"][h]) == 0 for h in PRAG_HEADS)], key=lambda x: x["example_id"])
        rng.shuffle(pos_rows)
        rng.shuffle(neg_rows)
        n_pos = min(len(pos_rows), k // 2 + 1)
        n_neg = min(len(neg_rows), k - n_pos)
        chosen = pos_rows[:n_pos] + neg_rows[:n_neg]
        chosen.sort(key=lambda x: x["example_id"])
        return chosen

    sel_rand = _stratified_sample(h6_random, 25)
    sel_chal = _stratified_sample(h6_challenge, 25)
    selected = sel_rand + sel_chal

    blind_rows: list[dict[str, Any]] = []
    keyed_rows: list[dict[str, Any]] = []
    strata_counts: Counter = Counter()
    part_counts: Counter = Counter()

    for idx, rec in enumerate(selected, 1):
        eid = str(rec["example_id"])
        meta = rec.get("meta") or {}
        part = str(meta.get("sampling_part") or ("h6_random_600" if rec in sel_rand else "h6_challenge_400"))
        strata_counts[str(meta.get("length_stratum", "unknown"))] += 1
        part_counts[part] += 1

        blind_item: dict[str, Any] = {
            "spot_id": f"H6_SPOT_{idx:02d}",
            "example_id": eid,
            "sampling_part": part,
            "dataset": rec.get("dataset"),
            "length_stratum": meta.get("length_stratum"),
            "word_len": meta.get("word_len"),
            "text": rec["text"],
        }
        keyed_item = dict(blind_item)
        keyed_item["gold_labels"] = rec["labels"]

        if model_preds:
            blind_preds: dict[str, Any] = {}
            keyed_preds: dict[str, Any] = {}
            for m_idx, (m_name, pmap) in enumerate(sorted(model_preds.items())):
                pr = pmap.get(eid)
                if pr is None:
                    continue
                alias = f"Model_{chr(65 + m_idx)}"
                blind_preds[alias] = pr
                keyed_preds[m_name] = pr
            blind_item["anonymized_predictions"] = blind_preds
            keyed_item["model_predictions"] = keyed_preds

        blind_rows.append(blind_item)
        keyed_rows.append(keyed_item)

    summary = {
        "n_total": len(selected),
        "seed": seed,
        "by_part": dict(part_counts),
        "by_length_stratum": dict(strata_counts),
        "n_gold_prag_ge1": sum(1 for r in selected if any(int(r["labels"][h]) == 1 for h in PRAG_HEADS)),
    }
    return blind_rows, keyed_rows, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="held-out Diagnostics (cue_attn faithfulness, A!=B AURC, H6 50-item spot-check)")
    ap.add_argument("--data-heldout-dir", type=Path, default=PROJECT_ROOT / "data_heldout")
    ap.add_argument("--metadata-dir", type=Path, default=METADATA_ROOT)
    ap.add_argument("--v1-test-preds", type=Path, default=None, help="Path to predictions_v1_test.jsonl for cue_attn & A!=B AURC")
    ap.add_argument("--calibration-json", type=Path, default=None, help="Optional calibration.json for dev thresholds")
    ap.add_argument("--use-phobert-text", action="store_true", default=False)
    ap.add_argument("--backbone-name", type=str, default=None, help="Optional HF backbone name for exact tokenizer span alignment")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results_heldout/diagnostics")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # 1. Always export deterministic H6 50-item blind & keyed spot-check
    h6_r_path = args.data_heldout_dir / "tier2_h6/h6_random_600.jsonl"
    h6_c_path = args.data_heldout_dir / "tier2_h6/h6_challenge_400.jsonl"
    if h6_r_path.exists() and h6_c_path.exists():
        h6_r = _load_jsonl(h6_r_path)
        h6_c = _load_jsonl(h6_c_path)
        blind, keyed, h6_sum = build_h6_spotcheck_50(h6_r, h6_c)
        _write_jsonl(args.out_dir / "h6_spotcheck_50_blind.jsonl", blind)
        _write_jsonl(args.out_dir / "h6_spotcheck_50_keyed.jsonl", keyed)
        report["h6_spotcheck_50"] = h6_sum

    # 2. If v1_test predictions are provided, compute cue_attn faithfulness + A!=B AURC
    t4_path = args.data_heldout_dir / "tier4_v1_test/v1_test_full.jsonl"
    if args.v1_test_preds is not None and args.v1_test_preds.exists() and t4_path.exists():
        gold_t4 = _load_jsonl(t4_path)
        pred_t4 = _load_jsonl(args.v1_test_preds)
        thresholds = None
        if args.calibration_json and args.calibration_json.exists():
            cal = json.loads(args.calibration_json.read_text(encoding="utf-8"))
            thr_raw = cal.get("dev_thresholds_fine_0_01")
            if isinstance(thr_raw, list):
                thresholds = [float(x) for x in thr_raw]
            elif isinstance(thr_raw, dict):
                thresholds = [float(thr_raw[h]) for h in PRAG_HEADS]

        report["disagreement_and_aurc"] = evaluate_disagreement_and_aurc(
            gold_t4, pred_t4, thresholds=thresholds
        )
        ann_a_dir = args.metadata_dir / "annotator/01_annotator_A"
        ann_b_dir = args.metadata_dir / "annotator/01_annotator_B"
        if ann_a_dir.is_dir() and ann_b_dir.is_dir():
            ann_a = load_annotator_returns(ann_a_dir)
            ann_b = load_annotator_returns(ann_b_dir)
            report["cue_attn_faithfulness"] = evaluate_cue_attention_faithfulness(
                gold_t4,
                pred_t4,
                ann_a,
                ann_b,
                use_phobert_text=args.use_phobert_text,
                backbone_name=args.backbone_name,
            )

    _write_json(args.out_dir / "diagnostics_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
