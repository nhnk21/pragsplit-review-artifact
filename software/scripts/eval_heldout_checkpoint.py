#!/usr/bin/env python3
"""One-Shot held-out Confirmatory Checkpoint Evaluator (Tiers 2, 3B, 3C, 4).

HARD HELD-OUT EVALUATION GUARD:
- Refuses to read ANY sealed held-out path (`data_heldout/`, `v1_test*`, `h6_*`,
  `sealed_eval.jsonl`, `sealed_test*.jsonl`) unless `--confirm-heldout-eval` is passed!
- Strictly ZERO test-time calibration or threshold tuning: loads frozen `calibration.json`
  fitted on `v1/dev` during training and applies it one-shot.
- Strictly ZERO inference-time leakage: passes ONLY `input_ids` and `attention_mask`.
- Automatically word-segments Vietnamese external benchmarks (`ViISA`, `UIT-VSFC`) with
  `pyvi` whenever `manifest["use_phobert_segmented"] == True` (fails loudly if absent).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.constants import POLARITY_TO_IDX, PRAG_HEADS
from src.eval.heldout_evaluator import (
    assert_heldout_unlocked,
    evaluate_3way_polarity_retention,
    evaluate_h6_dual_slice,
    evaluate_v1_test_frozen,
    evaluate_viisa_3to2,
)
from src.models.calibration import apply_binary_platt, apply_multiclass_temperature, sigmoid_np
from src.models.pragsplit import PragSplitConfig, PragSplitModel
from src.train.dataset import ViPragSentCollator, ViPragSentDataset


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl_guarded(path: Path, confirm_heldout_eval: bool) -> list[dict[str, Any]]:
    assert_heldout_unlocked(path, confirm_heldout_eval=confirm_heldout_eval)
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _ensure_pyvi_segmented(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Ensure every record has `text_phobert` (expected by ViPragSentDataset) using `pyvi` if missing."""
    needs_seg = any(
        not str(r.get("text_phobert") or r.get("text_phobert_segmented") or "").strip() for r in records
    )
    pyvi_tok = None
    if needs_seg:
        pydeps = REPO_ROOT / ".pydeps"
        if pydeps.is_dir() and str(pydeps) not in sys.path:
            sys.path.insert(0, str(pydeps))
        try:
            from pyvi import ViTokenizer  # type: ignore

            pyvi_tok = ViTokenizer
        except Exception as exc:
            raise RuntimeError(
                "PhoBERT evaluation requires `pyvi` to word-segment ViISA/UIT-VSFC texts. "
                "Install `pyvi` (or into `.pydeps`) before evaluating PhoBERT checkpoints."
            ) from exc

    out: list[dict[str, Any]] = []
    used = False
    for r in records:
        existing = str(r.get("text_phobert") or r.get("text_phobert_segmented") or "").strip()
        if existing:
            if not str(r.get("text_phobert") or "").strip():
                r2 = dict(r)
                r2["text_phobert"] = existing
                out.append(r2)
            else:
                out.append(r)
        else:
            r2 = dict(r)
            txt = re.sub(r"\s+", " ", str(r.get("text") or "")).strip()
            seg = re.sub(r"\s+", " ", pyvi_tok.tokenize(txt)).strip() if (txt and pyvi_tok is not None) else ""
            r2["text_phobert"] = seg
            r2["text_phobert_segmented"] = seg
            out.append(r2)
            used = True
    return out, used


@torch.no_grad()
def infer_logits(
    model: PragSplitModel,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    max_length: int,
    batch_size: int,
    use_phobert_segmented: bool,
    device: torch.device,
    precision: str = "bf16",
    return_cue_attn: bool = False,
) -> dict[str, Any]:
    """Strictly leak-free batched inference passing ONLY input_ids + attention_mask."""
    ds = ViPragSentDataset(
        records,
        tokenizer,
        max_length=max_length,
        use_phobert_segmented=use_phobert_segmented,
        is_train=False,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=ViPragSentCollator(pad_token_id=pad_id))

    model.eval()
    prag_list: list[np.ndarray] = []
    pol_list: list[np.ndarray] = []
    cue_list: list[list[float]] = []

    use_amp = device.type == "cuda" and precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        prag_list.append(out["prag_logits"].float().cpu().numpy())
        if "polarity_logits" in out and out["polarity_logits"] is not None:
            pol_list.append(out["polarity_logits"].float().cpu().numpy())
        if return_cue_attn and "cue_attn" in out and out["cue_attn"] is not None:
            attn = out["cue_attn"].float().cpu().numpy()
            mask = batch["attention_mask"].numpy()
            for i in range(attn.shape[0]):
                valid_len = int(mask[i].sum())
                cue_list.append([round(float(x), 5) for x in attn[i, :valid_len]])

    res: dict[str, Any] = {"prag_logits": np.concatenate(prag_list, axis=0)}
    if pol_list:
        res["polarity_logits"] = np.concatenate(pol_list, axis=0)
    if return_cue_attn and cue_list:
        res["cue_attn"] = cue_list
    return res


def _format_preds(
    records: Sequence[dict[str, Any]],
    prag_logits: np.ndarray,
    pol_logits: np.ndarray | None,
    *,
    platt_params: list[dict[str, float]] | None,
    pol_temperature: float,
    cue_attn: list[list[float]] | None = None,
) -> list[dict[str, Any]]:
    p_raw = sigmoid_np(prag_logits)
    p_cal = apply_binary_platt(prag_logits, platt_params) if platt_params else p_raw
    pol_probs = apply_multiclass_temperature(pol_logits, float(pol_temperature)) if pol_logits is not None else None
    rows: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        row: dict[str, Any] = {
            "example_id": r.get("example_id", f"row_{i}"),
            "prag_logits": [round(float(x), 5) for x in prag_logits[i]],
            "prag_probs_raw": [round(float(x), 5) for x in p_raw[i]],
            "prag_probs_cal": [round(float(x), 5) for x in p_cal[i]],
        }
        if pol_probs is not None and pol_logits is not None:
            row["polarity_logits"] = [round(float(x), 5) for x in pol_logits[i]]
            row["polarity_probs"] = [round(float(x), 5) for x in pol_probs[i]]
        if cue_attn is not None and i < len(cue_attn):
            row["cue_attn"] = cue_attn[i]
        rows.append(row)
    return rows


def evaluate_checkpoint_heldout(
    *,
    run_dir: Path,
    data_heldout_dir: Path,
    data_external_dir: Path,
    output_dir: Path,
    confirm_heldout_eval: bool,
    batch_size: int = 64,
    tokenizer_override: Any | None = None,
    backbone_config_override: Any | None = None,
    device_override: torch.device | None = None,
) -> dict[str, Any]:
    """Run one-shot held-out evaluation of a single trained checkpoint across Tiers 2, 3B, 3C, 4."""
    if not confirm_heldout_eval:
        raise PermissionError(
            "HELD-OUT EVALUATION GUARD: pass --confirm-heldout-eval ONLY for held-out test evaluation!"
        )
    t0 = time.perf_counter()

    manifest_path = run_dir / "run_manifest.json"
    cal_path = run_dir / "calibration.json"
    ckpt_path = run_dir / "best_model.pt"
    for p in (manifest_path, cal_path, ckpt_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required trained artifact missing: {p}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    model_cfg = PragSplitConfig(**manifest["model_config"])
    use_phobert = bool(manifest.get("use_phobert_segmented", False))
    max_length = int((manifest.get("train_config") or {}).get("max_length", 192))
    precision = str((manifest.get("train_config") or {}).get("precision", "bf16"))

    backbone_name = model_cfg.backbone_name
    if backbone_name == "uitnlp/visobert":
        local_viso = os.environ.get("VISOBERT_LOCAL_PATH")
        if local_viso and Path(local_viso).is_dir():
            backbone_name = local_viso
            model_cfg.backbone_name = local_viso

    tokenizer = tokenizer_override or AutoTokenizer.from_pretrained(backbone_name)
    device = device_override or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PragSplitModel(model_cfg, backbone_config=backbone_config_override)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    use_platt = bool(cal.get("use_platt_calibration", False))
    platt_params = cal.get("prag_platt_params") if use_platt else None
    pol_temp = float(cal.get("polarity_temperature", 1.0)) if use_platt else 1.0
    dev_thr_raw = cal.get("dev_thresholds_fine_0_01")
    if isinstance(dev_thr_raw, list):
        dev_thresholds = {h: float(dev_thr_raw[i]) for i, h in enumerate(PRAG_HEADS)}
    else:
        dev_thresholds = {h: float(dev_thr_raw[h]) for h in PRAG_HEADS}

    cal_priors_list = cal.get("source_cal_priors") or cal.get("dev_priors") or cal.get("train_priors")
    source_priors = {h: float(cal_priors_list[i]) for i, h in enumerate(PRAG_HEADS)} if cal_priors_list else None

    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    pyvi_used_any = False

    # --- Tier 2: H6 (random_600 + challenge_400) ---
    h6_rand_path = data_heldout_dir / "tier2_h6" / "h6_random_600.jsonl"
    h6_chal_path = data_heldout_dir / "tier2_h6" / "h6_challenge_400.jsonl"
    if h6_rand_path.is_file() and h6_chal_path.is_file():
        h6_rand = _read_jsonl_guarded(h6_rand_path, confirm_heldout_eval)
        h6_chal = _read_jsonl_guarded(h6_chal_path, confirm_heldout_eval)
        for r in h6_rand:
            r.setdefault("subset", "random_600")
        for r in h6_chal:
            r.setdefault("subset", "challenge_400")
        h6_all = h6_rand + h6_chal
        if use_phobert:
            h6_all, used = _ensure_pyvi_segmented(h6_all)
            pyvi_used_any = pyvi_used_any or used
        out_h6 = infer_logits(
            model, tokenizer, h6_all, max_length=max_length, batch_size=batch_size,
            use_phobert_segmented=use_phobert, device=device, precision=precision,
        )
        rep_h6 = evaluate_h6_dual_slice(
            h6_all,
            out_h6["prag_logits"],
            out_h6.get("polarity_logits"),
            platt_params=platt_params,
            dev_thresholds=dev_thresholds,
            source_priors=source_priors,
            pol_temperature=pol_temp,
        )
        _write_json(output_dir / "metrics_h6.json", rep_h6)
        _write_jsonl(
            output_dir / "predictions_h6.jsonl",
            _format_preds(h6_all, out_h6["prag_logits"], out_h6.get("polarity_logits"), platt_params=platt_params, pol_temperature=pol_temp),
        )
        summary["tier2_h6"] = {
            "random_600_pr_auc": rep_h6["random_600"].get("mean_pr_auc"),
            "random_600_fpr_em": rep_h6["random_600"].get("mean_fpr_em"),
            "challenge_400_pr_auc": rep_h6["challenge_400"].get("mean_pr_auc"),
            "challenge_400_pos_f1": rep_h6["challenge_400"].get("mean_pos_f1_dev_thr"),
        }

    # --- Tier 3B: ViISA (locked 3->2 zero-shot implicit sentiment) ---
    viisa_path = data_external_dir / "viisa" / "sealed_eval.jsonl"
    if viisa_path.is_file():
        viisa_recs = _read_jsonl_guarded(viisa_path, confirm_heldout_eval)
        if use_phobert:
            viisa_recs, used = _ensure_pyvi_segmented(viisa_recs)
            pyvi_used_any = pyvi_used_any or used
        out_viisa = infer_logits(
            model, tokenizer, viisa_recs, max_length=max_length, batch_size=batch_size,
            use_phobert_segmented=use_phobert, device=device, precision=precision,
        )
        if "polarity_logits" in out_viisa:
            y_bin = np.asarray(
                [1 if str(r["labels"]["polarity_binary"]).lower() == "positive" else 0 for r in viisa_recs],
                dtype=np.int64,
            )
            rep_viisa = evaluate_viisa_3to2(out_viisa["polarity_logits"], y_bin, pol_temperature=pol_temp)
            _write_json(output_dir / "metrics_viisa.json", rep_viisa)
            _write_jsonl(
                output_dir / "predictions_viisa.jsonl",
                _format_preds(viisa_recs, out_viisa["prag_logits"], out_viisa["polarity_logits"], platt_params=platt_params, pol_temperature=pol_temp),
            )
            summary["tier3b_viisa"] = {
                "binary_macro_f1": rep_viisa["binary_macro_f1"],
                "positive_implicit_recall": rep_viisa["positive_implicit_recall"],
                "pr_auc": rep_viisa["pr_auc"],
                "roc_auc": rep_viisa["roc_auc"],
            }

    # --- Tier 3C: UIT-VSFC clean (zero-shot 3-way retention) ---
    vsfc_path = data_external_dir / "uit_vsfc" / "sealed_test_clean_vs_v1.jsonl"
    if vsfc_path.is_file():
        vsfc_recs = _read_jsonl_guarded(vsfc_path, confirm_heldout_eval)
        if use_phobert:
            vsfc_recs, used = _ensure_pyvi_segmented(vsfc_recs)
            pyvi_used_any = pyvi_used_any or used
        out_vsfc = infer_logits(
            model, tokenizer, vsfc_recs, max_length=max_length, batch_size=batch_size,
            use_phobert_segmented=use_phobert, device=device, precision=precision,
        )
        if "polarity_logits" in out_vsfc:
            y_pol = np.asarray(
                [POLARITY_TO_IDX.get(str(r["labels"]["polarity_intended"]).lower(), -1) for r in vsfc_recs],
                dtype=np.int64,
            )
            rep_vsfc = evaluate_3way_polarity_retention(out_vsfc["polarity_logits"], y_pol, pol_temperature=pol_temp)
            _write_json(output_dir / "metrics_uit_vsfc_clean.json", rep_vsfc)
            _write_jsonl(
                output_dir / "predictions_uit_vsfc_clean.jsonl",
                _format_preds(vsfc_recs, out_vsfc["prag_logits"], out_vsfc["polarity_logits"], platt_params=platt_params, pol_temperature=pol_temp),
            )
            summary["tier3c_uit_vsfc_clean"] = {
                "macro_f1": rep_vsfc["macro_f1"],
                "accuracy": rep_vsfc["accuracy"],
            }

    # --- Tier 4: v1/test & v1/test_clean (frozen dev calibration + cue_attn export) ---
    for tag, fname, want_cue in [
        ("v1_test", "v1_test_full.jsonl", True),
        ("v1_test_clean", "v1_test_clean.jsonl", False),
    ]:
        t4_path = data_heldout_dir / "tier4_v1_test" / fname
        if t4_path.is_file():
            recs = _read_jsonl_guarded(t4_path, confirm_heldout_eval)
            if use_phobert:
                recs, used = _ensure_pyvi_segmented(recs)
                pyvi_used_any = pyvi_used_any or used
            out_t4 = infer_logits(
                model, tokenizer, recs, max_length=max_length, batch_size=batch_size,
                use_phobert_segmented=use_phobert, device=device, precision=precision,
                return_cue_attn=want_cue,
            )
            rep_t4 = evaluate_v1_test_frozen(
                recs,
                out_t4["prag_logits"],
                out_t4.get("polarity_logits"),
                platt_params=platt_params,
                dev_thresholds=dev_thresholds,
                pol_temperature=pol_temp,
            )
            _write_json(output_dir / f"metrics_{tag}.json", rep_t4)
            _write_jsonl(
                output_dir / f"predictions_{tag}.jsonl",
                _format_preds(
                    recs,
                    out_t4["prag_logits"],
                    out_t4.get("polarity_logits"),
                    platt_params=platt_params,
                    pol_temperature=pol_temp,
                    cue_attn=out_t4.get("cue_attn"),
                ),
            )
            summary[f"tier4_{tag}"] = {
                "mean_pr_auc": rep_t4["pragmatic_dev_threshold"]["mean_pr_auc"],
                "mean_positive_f1": rep_t4["pragmatic_dev_threshold"]["mean_positive_f1"],
                "polarity_macro_f1": (rep_t4.get("polarity") or {}).get("overall", {}).get("macro_f1"),
            }

    eval_manifest = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "confirm_heldout_eval": True,
        "source_run_dir": str(run_dir),
        "condition": manifest.get("condition"),
        "backbone_name": manifest.get("backbone_name"),
        "seed": manifest.get("seed"),
        "use_phobert_segmented": use_phobert,
        "pyvi_used_for_external": pyvi_used_any,
        "use_platt_calibration": use_platt,
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "manifest_v1_sha256": _sha256_file(REPO_ROOT / "README.md"),
        "manifest_v2_sha256": _sha256_file(REPO_ROOT / "README.md"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "summary": summary,
    }
    _write_json(output_dir / "heldout_eval_manifest.json", eval_manifest)
    return eval_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="One-Shot held-out Confirmatory Checkpoint Evaluator")
    ap.add_argument("--run-dir", type=Path, required=True, help="Trained seed dir containing best_model.pt, run_manifest.json, calibration.json")
    ap.add_argument("--data-heldout-dir", type=Path, default=Path("data_heldout"))
    ap.add_argument("--data-external-dir", type=Path, default=Path("data_external"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--confirm-heldout-eval",
        action="store_true",
        default=False,
        help="REQUIRED explicit seal-break flag. Only pass for held-out test evaluation.",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    res = evaluate_checkpoint_heldout(
        run_dir=args.run_dir,
        data_heldout_dir=args.data_heldout_dir,
        data_external_dir=args.data_external_dir,
        output_dir=args.output_dir,
        confirm_heldout_eval=args.confirm_heldout_eval,
        batch_size=args.batch_size,
    )
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
