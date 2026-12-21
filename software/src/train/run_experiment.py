#!/usr/bin/env python3
"""Unified CLI experiment runner for PragSplit development Pilot & held-out Confirmatory.

HARD DEVELOPMENT GUARD:
- `allow_test_eval` defaults strictly to `False`.
- Refuses to load ANY path matching `v1/test`, `H4-test`, or `H6` when `allow_test_eval=False`.
- Records `"test_read": false`, `"h6_read": false`, code SHA-256, and protocol specification SHA-256
  in every `run_manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

from ..constants import (
    DEFAULT_PILOT_SEEDS,
    PRAG_HEADS,
    assert_dev_safe_path,
)
from ..data.dataset import load_split_jsonl
from ..eval.metrics import compute_full_eval_report
from ..models.baselines import (
    TfidfBaselineConfig,
    TfidfLogisticBaseline,
    build_condition_config,
)
from ..models.calibration import em_prior_shift_binary, tune_binary_thresholds
from ..models.losses import PragSplitLoss, compute_sqrt_pos_weights
from ..models.pragsplit import PragSplitModel
from .dataset import ViPragSentCollator, ViPragSentDataset
from .hpo import run_dev_hpo
from .trainer import PragSplitTrainer, TrainConfig, _extract_gold_arrays, _format_prediction_rows


def compute_src_code_hash(src_root: Path) -> str:
    """Deterministic SHA-256 over all .py files under src/ for run provenance."""
    h = hashlib.sha256()
    if not src_root.exists():
        return "unknown"
    for p in sorted(src_root.rglob("*.py")):
        rel = p.relative_to(src_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_sandbox_paths(
    data_root: Path,
    sandbox: str,
    allow_test_eval: bool = False,
) -> dict[str, Path | None]:
    """Resolve and guard all JSONL paths for a given sandbox."""
    sb = sandbox.lower()
    if sb == "p1_v1_dev":
        base = data_root / "p1_v1_dev"
        paths: dict[str, Path | None] = {
            "train": base / "train.jsonl",
            "dev": base / "dev.jsonl",
            "target_dev": None,
            "aux_literal": data_root / "aux_literal" / "train.jsonl",
        }
    elif sb in ("p2_h4_vigo_to_vsmec", "p2_h4_vsmec_to_vigo"):
        base = data_root / sb
        paths = {
            "train": base / "train.jsonl",
            "dev": base / "val.jsonl",
            "target_dev": base / "target_dev.jsonl",
            "aux_literal": data_root / "aux_literal" / "train.jsonl",
        }
    elif sb in ("tier1_h4_vigo_to_vsmec", "tier1_h4_vsmec_to_vigo"):
        sub = "vigo_to_vsmec" if sb == "tier1_h4_vigo_to_vsmec" else "vsmec_to_vigo"
        base = data_root / "tier1_h4_test" / sub
        paths = {
            "train": base / "train.jsonl",
            "dev": base / "val.jsonl",
            "target_dev": base / "test.jsonl",
            "aux_literal": None,
        }
    else:
        raise ValueError(
            f"Unknown sandbox '{sandbox}'. Expected one of: p1_v1_dev, p2_h4_vigo_to_vsmec, "
            "p2_h4_vsmec_to_vigo, tier1_h4_vigo_to_vsmec, tier1_h4_vsmec_to_vigo"
        )

    for key, p in paths.items():
        if p is not None:
            assert_dev_safe_path(p, allow_test_eval=allow_test_eval)
    return paths


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_b0_tfidf(
    train_records: list[dict[str, Any]],
    dev_records: list[dict[str, Any]],
    target_records: list[dict[str, Any]] | None,
    output_dir: Path,
    seed: int,
    manifest_base: dict[str, Any],
) -> dict[str, Any]:
    """Run B0 shallow TF-IDF + Logistic Regression baseline."""
    t0 = time.perf_counter()
    model = TfidfLogisticBaseline(TfidfBaselineConfig(seed=seed))
    model.fit(train_records, text_field="text")
    dev_out = model.predict_logits_and_probs(dev_records, text_field="text")

    y_train_prag, _ = _extract_gold_arrays(train_records)
    train_priors = [float(np.mean(y_train_prag[:, j])) for j in range(len(PRAG_HEADS))]
    y_dev_prag, _ = _extract_gold_arrays(dev_records)
    dev_thresholds, dev_best_f1s = tune_binary_thresholds(
        dev_out["prag_probs"], y_dev_prag, grid_min=0.05, grid_max=0.95, step=0.01
    )

    dev_report = compute_full_eval_report(
        dev_records,
        dev_out["prag_probs"],
        dev_thresholds,
        pol_probs=dev_out["polarity_probs"],
    )
    out_seed = output_dir / f"seed_{seed}"
    out_seed.mkdir(parents=True, exist_ok=True)

    cal = {
        "train_priors": train_priors,
        "dev_thresholds_fine_0_01": dev_thresholds,
        "dev_tuned_head_f1s": dev_best_f1s,
    }
    _write_json(out_seed / "calibration.json", cal)
    _write_json(out_seed / "metrics_dev.json", dev_report)
    _write_jsonl(
        out_seed / "predictions_dev.jsonl",
        _format_prediction_rows(dev_records, dev_out["prag_probs"], dev_out["polarity_probs"], dev_out),
    )

    tgt_report = None
    if target_records is not None:
        tgt_out = model.predict_logits_and_probs(target_records, text_field="text")
        tgt_em = np.zeros_like(tgt_out["prag_probs"])
        for j in range(len(PRAG_HEADS)):
            tgt_em[:, j], _, _ = em_prior_shift_binary(tgt_out["prag_probs"][:, j], train_priors[j])
        tgt_report = compute_full_eval_report(
            target_records,
            tgt_out["prag_probs"],
            dev_thresholds,
            pol_probs=tgt_out["polarity_probs"],
            prag_probs_prior_cal=tgt_em,
            thresholds_prior_cal=dev_thresholds,
        )
        _write_json(out_seed / "metrics_target_dev.json", tgt_report)
        _write_jsonl(
            out_seed / "predictions_target_dev.jsonl",
            _format_prediction_rows(
                target_records,
                tgt_out["prag_probs"],
                tgt_out["polarity_probs"],
                tgt_out,
                prag_probs_prior_cal=tgt_em,
            ),
        )

    manifest = {
        **manifest_base,
        "seed": seed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dev_mean_pr_auc": dev_report["pragmatic_dev_threshold"]["mean_pr_auc"],
        "dev_mean_positive_f1": dev_report["pragmatic_dev_threshold"]["mean_positive_f1"],
    }
    _write_json(out_seed / "run_manifest.json", manifest)
    return {"dev_report": dev_report, "target_dev_report": tgt_report, "manifest": manifest}


def run_single_neural_seed(
    *,
    condition: str,
    backbone_name: str,
    use_phobert_segmented: bool,
    train_records: list[dict[str, Any]],
    dev_records: list[dict[str, Any]],
    target_records: list[dict[str, Any]] | None,
    aux_literal_records: list[dict[str, Any]] | None,
    output_dir: Path,
    seed: int,
    train_cfg: TrainConfig,
    manifest_base: dict[str, Any],
    single_task_head: str | None = None,
    gradient_checkpointing: bool = False,
    overrides: dict[str, Any] | None = None,
    save_checkpoint: bool = False,
    tokenizer_override: Any | None = None,
    backbone_config_override: Any | None = None,
) -> dict[str, Any]:
    """Execute one deterministic neural training + calibration + evaluation run."""
    model_cfg, loss_cfg = build_condition_config(
        condition=condition,
        backbone_name=backbone_name,
        single_task_head=single_task_head,
        gradient_checkpointing=gradient_checkpointing,
        overrides=overrides,
    )

    tokenizer = tokenizer_override or AutoTokenizer.from_pretrained(backbone_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = ViPragSentCollator(pad_token_id=pad_id)

    train_ds = ViPragSentDataset(
        train_records,
        tokenizer,
        max_length=train_cfg.max_length,
        use_phobert_segmented=use_phobert_segmented,
        is_train=True,
        include_rationale=model_cfg.use_rationale_decoder,
        rationale_max_len=model_cfg.rationale_max_len,
        shuffle_cue_spans=bool(loss_cfg.get("shuffle_cue_spans", False)),
        shuffle_cue_seed=seed,
    )
    dev_ds = ViPragSentDataset(
        dev_records,
        tokenizer,
        max_length=train_cfg.max_length,
        use_phobert_segmented=use_phobert_segmented,
        is_train=False,
    )
    tgt_ds = (
        ViPragSentDataset(
            target_records,
            tokenizer,
            max_length=train_cfg.max_length,
            use_phobert_segmented=use_phobert_segmented,
            is_train=False,
        )
        if target_records is not None
        else None
    )
    aux_ds = (
        ViPragSentDataset(
            aux_literal_records,
            tokenizer,
            max_length=train_cfg.max_length,
            use_phobert_segmented=use_phobert_segmented,
            is_train=True,
            literal_anchor=True,
        )
        if (loss_cfg.get("use_aux_literal", False) and aux_literal_records)
        else None
    )

    # Compute sqrt pos_weights cleanly from train split ONLY
    y_train_prag, _ = _extract_gold_arrays(train_records)
    sqrt_pw = compute_sqrt_pos_weights(y_train_prag)
    lex_lt = (loss_cfg.get("lex_loss_type") or loss_cfg["prag_loss_type"]).lower()
    eval_lt = (loss_cfg.get("eval_loss_type") or loss_cfg["prag_loss_type"]).lower()
    needs_sqrt_pw = "sqrt_bce" in (loss_cfg["prag_loss_type"].lower(), lex_lt, eval_lt)
    bce_pw = sqrt_pw if needs_sqrt_pw else None

    active_heads: tuple[str, ...]
    active_indices: tuple[int, ...] | None = None
    sel_metric = train_cfg.dev_selection_metric
    if condition.upper() in ("B1", "B1_ASL_POOLMID") and single_task_head is not None:
        if single_task_head == "polarity_intended":
            active_heads = PRAG_HEADS
            active_indices = ()
            sel_metric = "polarity_macro_f1"
        else:
            active_heads = (single_task_head,)
            active_indices = (PRAG_HEADS.index(single_task_head),)
            sel_metric = "mean_pr_auc"
    else:
        active_heads = PRAG_HEADS

    run_train_cfg = TrainConfig(**{**train_cfg.to_dict(), "seed": seed})
    run_train_cfg.use_temperature_scaling = bool(loss_cfg.get("use_temperature_scaling", True))
    run_train_cfg.use_em_prior_shift = bool(loss_cfg.get("use_em_prior_shift", True))
    run_train_cfg.use_pcgrad = bool(loss_cfg.get("use_pcgrad", False))
    run_train_cfg.aux_ratio = float(loss_cfg.get("aux_ratio", train_cfg.aux_ratio)) if aux_ds is not None else 0.0
    run_train_cfg.dev_selection_metric = sel_metric

    model = PragSplitModel(model_cfg, backbone_config=backbone_config_override)
    loss_fn = PragSplitLoss(
        prag_loss_type=loss_cfg["prag_loss_type"],
        lex_loss_type=loss_cfg.get("lex_loss_type"),
        eval_loss_type=loss_cfg.get("eval_loss_type"),
        asl_gamma_pos=loss_cfg["asl_gamma_pos"],
        asl_gamma_neg=loss_cfg["asl_gamma_neg"],
        asl_clip=loss_cfg["asl_clip"],
        bce_pos_weight=bce_pw,
        lambda_lex=loss_cfg["lambda_lex"],
        lambda_eval=loss_cfg["lambda_eval"],
        lambda_pol=loss_cfg["lambda_pol"],
        lambda_pol0=loss_cfg["lambda_pol0"],
        lambda_surf=loss_cfg["lambda_surf"],
        lambda_cue=loss_cfg["lambda_cue"],
        lambda_cooc_l2=loss_cfg["lambda_cooc_l2"],
        lambda_rat=loss_cfg["lambda_rat"],
        pol_eval_nonneg_weight=float(loss_cfg.get("pol_eval_nonneg_weight", 1.0)),
        active_prag_indices=active_indices,
    )

    trainer = PragSplitTrainer(
        model=model,
        loss_fn=loss_fn,
        train_config=run_train_cfg,
        collator=collator,
        active_heads=active_heads,
    )
    fit_info = trainer.fit(
        train_ds,
        dev_ds,
        dev_records,
        aux_literal_dataset=aux_ds,
    )
    eval_info = trainer.calibrate_and_evaluate(
        train_records,
        dev_ds,
        dev_records,
        target_dataset=tgt_ds,
        target_records=target_records,
    )

    sub_name = f"seed_{seed}" if single_task_head is None else f"head_{single_task_head}_seed_{seed}"
    out_seed = output_dir / sub_name
    out_seed.mkdir(parents=True, exist_ok=True)

    _write_json(out_seed / "history.json", fit_info)
    _write_json(out_seed / "calibration.json", eval_info["calibration"])
    _write_json(out_seed / "metrics_dev.json", eval_info["dev_report"])
    _write_json(out_seed / "metrics_dev_raw.json", eval_info["dev_report_raw"])
    _write_json(out_seed / "metrics_dev_oof_calibrated.json", eval_info["dev_report_oof_calibrated"])
    _write_jsonl(out_seed / "predictions_dev.jsonl", eval_info["dev_predictions"])

    if "target_dev_report" in eval_info:
        _write_json(out_seed / "metrics_target_dev.json", eval_info["target_dev_report"])
        _write_jsonl(out_seed / "predictions_target_dev.jsonl", eval_info["target_dev_predictions"])

    if save_checkpoint:
        torch.save(model.state_dict(), out_seed / "best_model.pt")

    manifest = {
        **manifest_base,
        "seed": seed,
        "single_task_head": single_task_head,
        "model_config": model_cfg.to_dict(),
        "loss_config": loss_cfg,
        "train_config": run_train_cfg.to_dict(),
        "best_epoch": fit_info["best_epoch"],
        "best_selection_score": fit_info["best_selection_score"],
        "total_train_seconds": fit_info["total_train_seconds"],
        "dev_mean_pr_auc": eval_info["dev_report"]["pragmatic_dev_threshold"]["mean_pr_auc"],
        "dev_mean_positive_f1": eval_info["dev_report"]["pragmatic_dev_threshold"]["mean_positive_f1"],
        "device": str(trainer.device),
        "cuda_device_name": torch.cuda.get_device_name(0) if trainer.device.type == "cuda" else None,
    }
    _write_json(out_seed / "run_manifest.json", manifest)
    return {
        "selection_score": fit_info["best_selection_score"],
        "dev_report": eval_info["dev_report"],
        "target_dev_report": eval_info.get("target_dev_report"),
        "manifest": manifest,
    }


def _load_yaml_if_set(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PragSplit development / held-out experiment runner.")
    p.add_argument("--backbone-config", type=Path, default=None, help="YAML config under configs/backbones/")
    p.add_argument("--condition-config", type=Path, default=None, help="YAML config under configs/conditions/")
    p.add_argument("--condition", type=str, default=None, help="Condition ID: B0, B1, B2, B2_AUX_MATCHED, B3, P4, P5, P6, P7_MASKED_ONLY, P7")
    p.add_argument("--backbone", type=str, default=None, help="HuggingFace model name or local cached path")
    p.add_argument("--use-phobert-segmented", action="store_true", default=None)
    p.add_argument(
        "--sandbox",
        type=str,
        default="p1_v1_dev",
        choices=[
            "p1_v1_dev",
            "p2_h4_vigo_to_vsmec",
            "p2_h4_vsmec_to_vigo",
            "tier1_h4_vigo_to_vsmec",
            "tier1_h4_vsmec_to_vigo",
        ],
    )
    p.add_argument("--data-dir", type=Path, default=Path("data_dev"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_PILOT_SEEDS))
    p.add_argument("--single-task-head", type=str, default=None)
    p.add_argument("--backbone-lr", type=float, default=None)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--precision", type=str, default=None)
    p.add_argument("--prag-loss-type", type=str, default=None)
    p.add_argument("--asl-gamma-neg", type=float, default=None)
    p.add_argument("--asl-clip", type=float, default=None)
    p.add_argument("--fork-layers", type=int, default=None)
    p.add_argument("--eval-shared-grad-scale", type=float, default=None)
    p.add_argument("--pol-eval-nonneg-weight", type=float, default=None)
    p.add_argument("--gradient-checkpointing", action="store_true", default=False)
    p.add_argument("--save-checkpoint", action="store_true", default=False)
    p.add_argument("--hpo", action="store_true", default=False, help="Run equal-budget dev HPO on seed=17")
    p.add_argument("--frozen-asl", type=float, nargs=2, default=None, metavar=("GAMMA_NEG", "CLIP"))
    # HARD DEVELOPMENT GUARD: defaults strictly to False!
    p.add_argument("--allow-test-eval", action="store_true", default=False, help="held-out ONLY: allow reading sealed test/H6 paths")
    p.add_argument("--allow-empty-rationales", action="store_true", default=False, help="Allow B3/P5_RAT runs even if 0 training examples carry active teacher rationales")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    bb_cfg = _load_yaml_if_set(args.backbone_config)
    cond_cfg = _load_yaml_if_set(args.condition_config)

    condition = (args.condition or cond_cfg.get("condition") or "P7").upper()
    backbone = args.backbone or bb_cfg.get("backbone_name") or "uitnlp/visobert"
    if backbone == "uitnlp/visobert":
        local_viso = os.environ.get("VISOBERT_LOCAL_PATH")
        if local_viso and Path(local_viso).is_dir():
            backbone = local_viso
    use_phobert = (
        bool(args.use_phobert_segmented)
        if args.use_phobert_segmented is not None
        else bool(bb_cfg.get("use_phobert_segmented", "phobert" in backbone.lower()))
    )
    grad_ckpt = bool(args.gradient_checkpointing or bb_cfg.get("gradient_checkpointing", False))

    paths = resolve_sandbox_paths(args.data_dir, args.sandbox, allow_test_eval=args.allow_test_eval)
    assert paths["train"] is not None and paths["dev"] is not None
    train_records = load_split_jsonl(paths["train"], allow_test_eval=args.allow_test_eval)
    dev_records = load_split_jsonl(paths["dev"], allow_test_eval=args.allow_test_eval)
    target_records = (
        load_split_jsonl(paths["target_dev"], allow_test_eval=args.allow_test_eval)
        if paths["target_dev"] is not None
        else None
    )
    aux_records = (
        load_split_jsonl(paths["aux_literal"], allow_test_eval=args.allow_test_eval)
        if (paths["aux_literal"] is not None and paths["aux_literal"].is_file())
        else None
    )

    repo_root = Path(__file__).resolve().parents[2]
    protocol_v1_sha = compute_file_sha256(repo_root / "README.md")
    protocol_v2_sha = compute_file_sha256(repo_root / "README.md")
    manifest_base = {
        "condition": condition,
        "backbone_name": backbone,
        "use_phobert_segmented": use_phobert,
        "sandbox": args.sandbox,
        "allow_test_eval": bool(args.allow_test_eval),
        "test_read": bool(args.allow_test_eval and args.sandbox.lower().startswith("tier1_h4_")),
        "h6_read": False,
        "train_path": str(paths["train"]),
        "dev_path": str(paths["dev"]),
        "target_dev_path": str(paths["target_dev"]) if paths["target_dev"] else None,
        "code_hash": compute_src_code_hash(repo_root / "src"),
        "manifest_sha256": protocol_v1_sha,
        "manifest_v1_sha256": protocol_v1_sha,
        "manifest_v2_sha256": protocol_v2_sha,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }

    if condition == "B0":
        for seed in args.seeds:
            run_b0_tfidf(train_records, dev_records, target_records, args.output_dir, seed, manifest_base)
        return

    train_cfg = TrainConfig(
        max_length=int(args.max_length or bb_cfg.get("max_length", 192)),
        micro_batch_size=int(args.micro_batch_size or bb_cfg.get("micro_batch_size", 16)),
        eval_batch_size=int(bb_cfg.get("eval_batch_size", 32)),
        grad_accum_steps=int(args.grad_accum_steps or bb_cfg.get("grad_accum_steps", 2)),
        backbone_lr=float(args.backbone_lr or bb_cfg.get("backbone_lr", 3e-5)),
        max_epochs=int(args.max_epochs or bb_cfg.get("max_epochs", 15)),
        patience=int(args.patience or bb_cfg.get("patience", 4)),
        precision=str(args.precision or bb_cfg.get("precision", "bf16")),
    )

    overrides: dict[str, Any] = dict(cond_cfg.get("overrides") or {})
    if args.prag_loss_type:
        overrides["prag_loss_type"] = args.prag_loss_type
    if args.asl_gamma_neg is not None:
        overrides["asl_gamma_neg"] = float(args.asl_gamma_neg)
    if args.asl_clip is not None:
        overrides["asl_clip"] = float(args.asl_clip)
    if args.fork_layers is not None:
        overrides["fork_layers"] = int(args.fork_layers)
    if args.eval_shared_grad_scale is not None:
        overrides["eval_shared_grad_scale"] = float(args.eval_shared_grad_scale)
    if args.pol_eval_nonneg_weight is not None:
        overrides["pol_eval_nonneg_weight"] = float(args.pol_eval_nonneg_weight)

    uses_rat = condition in ("B3", "P5_RAT") or float(overrides.get("lambda_rat", 0.0)) > 0.0
    if uses_rat:
        n_active_rat = sum(
            1
            for rec in train_records
            if bool(
                (rec.get("train_only") or rec).get("teacher_rationale_mask")
                or (rec.get("train_only") or rec).get("rationale_mask")
                or (rec.get("train_only") or rec).get("teacher_rationale")
            )
        )
        if n_active_rat == 0 and not args.allow_empty_rationales:
            raise ValueError(
                f"Condition {condition} requires teacher rationale supervision (lambda_rat > 0), "
                "but 0 training rows carry active teacher_rationale_mask=True. Populate training rationales "
                "using configs/llm_prompts/vi_rationale_teacher_prompt.json (or pass --allow-empty-rationales)."
            )

    if args.hpo:
        def _trial_runner(trial: dict[str, Any]) -> dict[str, Any]:
            t_cfg = TrainConfig(**{**train_cfg.to_dict(), "backbone_lr": trial["backbone_lr"]})
            t_ov = {**overrides}
            for k in ("prag_loss_type", "asl_gamma_neg", "asl_clip"):
                if k in trial:
                    t_ov[k] = trial[k]
            res = run_single_neural_seed(
                condition=condition,
                backbone_name=backbone,
                use_phobert_segmented=use_phobert,
                train_records=train_records,
                dev_records=dev_records,
                target_records=None,
                aux_literal_records=aux_records,
                output_dir=args.output_dir / "hpo" / trial["trial_id"],
                seed=17,
                train_cfg=t_cfg,
                manifest_base=manifest_base,
                single_task_head=args.single_task_head,
                gradient_checkpointing=grad_ckpt,
                overrides=t_ov,
                save_checkpoint=False,
            )
            return {
                "selection_score": res["selection_score"],
                "dev_mean_pr_auc": res["dev_report"]["pragmatic_dev_threshold"]["mean_pr_auc"],
                "dev_mean_positive_f1": res["dev_report"]["pragmatic_dev_threshold"]["mean_positive_f1"],
            }

        run_dev_hpo(
            condition=condition,
            run_trial_fn=_trial_runner,
            output_dir=args.output_dir / "hpo",
            frozen_asl=tuple(args.frozen_asl) if args.frozen_asl else None,
        )
        return

    for seed in args.seeds:
        run_single_neural_seed(
            condition=condition,
            backbone_name=backbone,
            use_phobert_segmented=use_phobert,
            train_records=train_records,
            dev_records=dev_records,
            target_records=target_records,
            aux_literal_records=aux_records,
            output_dir=args.output_dir,
            seed=seed,
            train_cfg=train_cfg,
            manifest_base=manifest_base,
            single_task_head=args.single_task_head,
            gradient_checkpointing=grad_ckpt,
            overrides=overrides,
            save_checkpoint=args.save_checkpoint,
        )


if __name__ == "__main__":
    main()
