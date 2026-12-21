#!/usr/bin/env python3
"""Run trained PhoBERT-base-v2 PragSplit (P6_V2) on 4 100% author-constructed Vietnamese examples
(verified zero overlap against all dataset splits) and log exact probabilities + top alpha_cue tokens.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import POLARITY_LABELS, PRAG_HEADS
from src.models.calibration import apply_binary_platt, apply_multiclass_temperature, sigmoid_np, softmax_np
from src.models.pragsplit import PragSplitConfig, PragSplitModel

CONSTRUCTED_EXAMPLES = [
    {
        "id": "constructed_1_cooccur",
        "phenomenon": "Sarcasm + Mocking + Idiom co-occurrence",
        "intended_polarity": "negative",
        "text_vi": "Giỏi ghê ha, làm ăn kiểu đem con bỏ chợ thế này thì ai mà theo nổi.",
        "gloss_en": "So talented indeed, doing business like abandoning your own child like this, who could ever follow.",
    },
    {
        "id": "constructed_2_implicit",
        "phenomenon": "Implicit negative without explicit negative words",
        "intended_polarity": "negative",
        "text_vi": "Mua về dùng được hai hôm rồi cất tủ làm kỷ niệm luôn.",
        "gloss_en": "Bought it, used it for two days, then put it away in the cabinet as a souvenir.",
    },
    {
        "id": "constructed_3_eval_nonneg",
        "phenomenon": "Positive/neutral evaluative code-switching (eval!=neg)",
        "intended_polarity": "positive",
        "text_vi": "Lúc đầu tưởng flop mà ai ngờ trình diễn quá đỉnh, đúng kiểu plot twist luôn.",
        "gloss_en": "Thought it would flop at first, who knew the performance was top-notch, a total plot twist.",
    },
    {
        "id": "constructed_4_irony_err",
        "phenomenon": "Short context-dependent irony (error / ceiling case)",
        "intended_polarity": "negative (context-dependent irony)",
        "text_vi": "Tuyệt vời thật đấy, đúng là quá xuất sắc luôn.",
        "gloss_en": "Truly wonderful, really so outstanding.",
    },
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _verify_zero_overlap(examples: list[dict[str, Any]]) -> dict[str, int]:
    corpus_texts = set()
    for p in [
        REPO_ROOT / "data_dev/p1_v1_dev/train.jsonl",
        REPO_ROOT / "data_dev/p1_v1_dev/dev.jsonl",
        REPO_ROOT / "data_heldout/tier4_v1_test/v1_test_full.jsonl",
        REPO_ROOT / "data_heldout/tier2_h6/h6_random_600.jsonl",
        REPO_ROOT / "data_heldout/tier2_h6/h6_challenge_400.jsonl",
    ]:
        if p.is_file():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    corpus_texts.add(_norm(str(r.get("text", ""))))
    hits = 0
    for ex in examples:
        t = _norm(ex["text_vi"])
        if t in corpus_texts:
            hits += 1
    assert hits == 0, f"Overlap detected with corpus ({hits})!"
    return {"checked_corpus_rows": len(corpus_texts), "overlap_hits": hits}


def _load_and_predict(
    run_dir: Path,
    examples: list[dict[str, Any]],
    tok: Any,
    vi_tokenizer: Any,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    cal = json.loads((run_dir / "calibration.json").read_text(encoding="utf-8"))
    cfg = PragSplitConfig(**manifest["model_config"])
    model = PragSplitModel(cfg)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location="cpu"), strict=True)
    model.to(device).eval()

    pol_temp = float(cal.get("polarity_temperature", 1.0))
    platt_params = cal.get("prag_platt_params") or cal.get("binary_platt")
    use_cal_flag = bool(cal.get("use_platt_calibration", True))
    dev_thrs_cal = (
        cal.get("dev_thresholds_fine_0_01")
        if use_cal_flag
        else (cal.get("dev_thresholds_oof_0_01") or cal.get("dev_thresholds_fine_0_01"))
    ) or [0.5] * len(PRAG_HEADS)
    dev_thrs_raw = cal.get("dev_thresholds_raw_0_01") or cal.get("dev_thresholds_fine_0_01") or [0.5] * len(PRAG_HEADS)

    preds: list[dict[str, Any]] = []
    for ex in examples:
        seg = vi_tokenizer.tokenize(ex["text_vi"])
        enc = tok(seg, truncation=True, max_length=192, return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask)
        prag_logits = out["prag_logits"].float().cpu().numpy()
        pol_logits = out["polarity_logits"].float().cpu().numpy()
        p_raw = sigmoid_np(prag_logits)[0]
        p_cal = apply_binary_platt(prag_logits, platt_params)[0] if platt_params is not None else p_raw
        pol_p_cal = apply_multiclass_temperature(pol_logits, pol_temp)[0]
        pol_p_raw = softmax_np(pol_logits, axis=-1)[0]

        prag_dict_cal: dict[str, Any] = {}
        active_heads_cal: list[str] = []
        active_heads_raw: list[str] = []
        for j, h in enumerate(PRAG_HEADS):
            t_cal = float(dev_thrs_cal[h]) if isinstance(dev_thrs_cal, dict) else float(dev_thrs_cal[j])
            t_raw = float(dev_thrs_raw[h]) if isinstance(dev_thrs_raw, dict) else float(dev_thrs_raw[j])
            prag_dict_cal[h] = {
                "prob_cal": round(float(p_cal[j]), 4),
                "thr_cal": round(t_cal, 2),
                "pred_cal": int(p_cal[j] >= t_cal),
                "prob_raw": round(float(p_raw[j]), 4),
                "thr_raw": round(t_raw, 2),
                "pred_raw": int(p_raw[j] >= t_raw),
            }
            if p_cal[j] >= t_cal:
                active_heads_cal.append(h)
            if p_raw[j] >= t_raw:
                active_heads_raw.append(h)

        pol_dict_cal = {POLARITY_LABELS[c]: round(float(pol_p_cal[c]), 4) for c in range(len(POLARITY_LABELS))}
        pred_pol_cal = POLARITY_LABELS[int(np.argmax(pol_p_cal))]
        pred_pol_raw = POLARITY_LABELS[int(np.argmax(pol_p_raw))]

        row: dict[str, Any] = {
            "text_phobert_segmented": seg,
            "predicted_polarity": pred_pol_cal,
            "predicted_polarity_raw": pred_pol_raw,
            "polarity_probs": pol_dict_cal,
            "active_pragmatic_heads": active_heads_cal,
            "active_pragmatic_heads_raw": active_heads_raw,
            "pragmatic_probs_cal": prag_dict_cal,
        }
        if "cue_attn" in out:
            cue_attn = out["cue_attn"].float().cpu().numpy()[0]
            toks = tok.convert_ids_to_tokens(enc["input_ids"][0].tolist())
            inner = [(toks[i], round(float(cue_attn[i]), 4)) for i in range(1, len(toks) - 1)]
            row["top5_cue_tokens"] = sorted(inner, key=lambda kv: kv[1], reverse=True)[:5]
        preds.append(row)

    meta = {
        "run_dir": str(run_dir),
        "condition": cfg.condition,
        "use_platt_calibration_native": use_cal_flag,
        "dev_thresholds_cal": {
            h: round(float(dev_thrs_cal[h]) if isinstance(dev_thrs_cal, dict) else float(dev_thrs_cal[j]), 2)
            for j, h in enumerate(PRAG_HEADS)
        },
        "dev_thresholds_raw": {
            h: round(float(dev_thrs_raw[h]) if isinstance(dev_thrs_raw, dict) else float(dev_thrs_raw[j]), 2)
            for j, h in enumerate(PRAG_HEADS)
        },
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return preds, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--b2-run-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=Path("runs_controls/qualitative_constructed_vi.json"))
    args = ap.parse_args()

    pydeps = REPO_ROOT / ".pydeps"
    if pydeps.is_dir() and str(pydeps) not in sys.path:
        sys.path.insert(0, str(pydeps))
    from pyvi import ViTokenizer

    overlap_check = _verify_zero_overlap(CONSTRUCTED_EXAMPLES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")

    p6_preds, p6_meta = _load_and_predict(args.run_dir, CONSTRUCTED_EXAMPLES, tok, ViTokenizer, device)
    b2_preds, b2_meta = (
        _load_and_predict(args.b2_run_dir, CONSTRUCTED_EXAMPLES, tok, ViTokenizer, device)
        if args.b2_run_dir is not None
        else (None, None)
    )

    results = []
    for idx, ex in enumerate(CONSTRUCTED_EXAMPLES):
        entry = {**ex, **p6_preds[idx]}
        if b2_preds is not None:
            entry["b2_baseline"] = b2_preds[idx]
        results.append(entry)

    payload: dict[str, Any] = {
        "model_run_dir": str(args.run_dir),
        "pragsplit_meta": p6_meta,
        "b2_meta": b2_meta,
        "overlap_verification": overlap_check,
        "examples": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
