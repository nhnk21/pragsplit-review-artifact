"""Exact HF-tokenizer `cue_attn` Span Attribution Faithfulness evaluator (CPU-only, <5s per backbone).

Reads lightweight `v1_test_human_cues.json` (human Ann A/B `cue_texts` spans on `v1/test`) and
any list of `predictions_v1_test.jsonl` files, aligns human spans via the EXACT backbone HF
tokenizer (`align_char_spans_to_tokens_fallback` for slow tokenizers like PhoBERT; `offset_mapping`
for fast tokenizers like ViSoBERT/mDeBERTa/XLM-R), and reports exact token-level faithfulness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer

from src.data.dataset import align_char_spans_to_tokens_fallback


def _align_exact(tokenizer: Any, text: str, spans: list[list[int]], n_tok: int, max_length: int = 192) -> np.ndarray:
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=getattr(tokenizer, "is_fast", False),
    )
    ids = enc["input_ids"]
    mask = np.zeros(n_tok, dtype=np.int64)
    if getattr(tokenizer, "is_fast", False) and "offset_mapping" in enc:
        for i, (s, e) in enumerate(enc["offset_mapping"][:n_tok]):
            if s == e == 0:
                continue
            if any(e > cs and s < ce for cs, ce in spans):
                mask[i] = 1
    else:
        toks = tokenizer.convert_ids_to_tokens(ids)
        aligned = align_char_spans_to_tokens_fallback(text, toks, spans)
        for i in range(min(n_tok, len(aligned))):
            mask[i] = int(aligned[i])
    return mask


def eval_seed_exact(
    cue_cache: dict[str, dict[str, Any]],
    pred_path: Path,
    tokenizer: Any,
    use_phobert: bool,
    max_length: int = 192,
) -> dict[str, Any]:
    masses, uniforms, enrichments, hit1, hit3, rand1, aurocs, aps = [], [], [], [], [], [], [], []
    pooled_s, pooled_y = [], []

    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            pr = json.loads(line)
            eid = str(pr["example_id"])
            if eid not in cue_cache or "cue_attn" not in pr or not pr["cue_attn"]:
                continue
            ci = cue_cache[eid]
            attn = np.asarray(pr["cue_attn"], dtype=np.float64)
            n_tok = len(attn)
            if n_tok <= 2:
                continue
            txt = ci["text_phobert"] if use_phobert else ci["text"]
            spans = ci["cue_spans_phobert_char"] if use_phobert else ci["cue_spans_char"]
            if not spans:
                continue
            tmask = _align_exact(tokenizer, txt, spans, n_tok, max_length=max_length)
            inner_a = attn[1:-1]
            inner_m = tmask[1:-1]
            n_in = len(inner_a)
            n_pos = int(inner_m.sum())
            if n_in == 0 or n_pos == 0 or n_pos == n_in:
                continue
            sa = float(inner_a.sum())
            na = inner_a / sa if sa > 0 else np.full(n_in, 1.0 / n_in)
            mass = float(na[inner_m == 1].sum())
            unif = float(n_pos / n_in)
            order = np.argsort(-na)
            masses.append(mass)
            uniforms.append(unif)
            enrichments.append(mass / max(1e-9, unif))
            hit1.append(int(inner_m[order[0]] == 1))
            hit3.append(int(np.any(inner_m[order[: min(3, n_in)]] == 1)))
            rand1.append(unif)
            aurocs.append(float(roc_auc_score(inner_m, na)))
            aps.append(float(average_precision_score(inner_m, na)))
            pooled_s.extend(na.tolist())
            pooled_y.extend(inner_m.tolist())

    m_arr = np.asarray(masses)
    u_arr = np.asarray(uniforms)
    _, wp = wilcoxon(m_arr - u_arr, alternative="greater")
    return {
        "pred_path": str(pred_path),
        "n_cued_evaluated": len(masses),
        "mean_mass_in_cue": round(float(m_arr.mean()), 5),
        "mean_uniform_baseline": round(float(u_arr.mean()), 5),
        "mean_enrichment_ratio": round(float(np.mean(enrichments)), 4),
        "hit_at_1": round(float(np.mean(hit1)), 4),
        "random_hit_at_1": round(float(np.mean(rand1)), 4),
        "hit_at_3": round(float(np.mean(hit3)), 4),
        "macro_token_auroc": round(float(np.mean(aurocs)), 4),
        "micro_token_auroc": round(float(roc_auc_score(pooled_y, pooled_s)), 4),
        "macro_token_ap": round(float(np.mean(aps)), 4),
        "wilcoxon_p": float(wp),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cue-cache", type=Path, required=True)
    ap.add_argument("--backbone", type=str, required=True)
    ap.add_argument("--use-phobert", action="store_true", default=False)
    ap.add_argument("--preds", type=Path, nargs="+", required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    cue_cache = json.loads(args.cue_cache.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.backbone)
    per_seed = [eval_seed_exact(cue_cache, p, tok, args.use_phobert) for p in sorted(args.preds)]

    keys = [
        "mean_mass_in_cue",
        "mean_uniform_baseline",
        "mean_enrichment_ratio",
        "hit_at_1",
        "random_hit_at_1",
        "hit_at_3",
        "macro_token_auroc",
        "micro_token_auroc",
        "macro_token_ap",
    ]
    agg = {}
    for k in keys:
        arr = np.asarray([s[k] for s in per_seed], dtype=np.float64)
        agg[k] = {
            "mean": round(float(arr.mean()), 5),
            "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5),
        }
    out = {
        "backbone": args.backbone,
        "alignment_mode": "exact_hf_tokenizer",
        "n_seeds": len(per_seed),
        "n_cued_evaluated": per_seed[0]["n_cued_evaluated"] if per_seed else 0,
        "max_wilcoxon_p": max(s["wilcoxon_p"] for s in per_seed) if per_seed else None,
        "agg": agg,
        "per_seed": per_seed,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
