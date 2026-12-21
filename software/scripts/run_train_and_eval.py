#!/usr/bin/env python3
"""held-out Confirmatory P1 Training (--save-checkpoint) + One-Shot Multi-Tier Evaluator Runner.

Strict held-out Governance:
- Requires `--confirm-heldout-eval` for any held-out sealed evaluation (Tiers 2, 3B, 3C, 4).
- Uses EXACT locked ablation hyperparameters (README.md protocol lock...).
- Zero test-time tuning: trains strictly on `data_dev/p1_v1_dev/{train,dev}.jsonl`,
  freezes `v1/dev` Platt calibration + `0.01`-grid thresholds, and runs ONE-SHOT eval
  on `data_heldout/` + `data_external/`.
- Disk-safe: optionally removes `best_model.pt` ONLY AFTER `heldout_eval_manifest.json`
  is verified complete (retaining all metrics, logits, predictions, cue_attn, manifests).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CONDITION_SPECS = {
    "b2": ("configs/conditions/b2_flat_mtl.yaml", ["--prag-loss-type", "sqrt_bce"]),
    "b3": ("configs/conditions/b3_flat_rationale.yaml", ["--prag-loss-type", "sqrt_bce"]),
    "p4_v2": (
        "configs/conditions/p4_v2_loss_bal.yaml",
        ["--asl-gamma-neg", "3.0", "--asl-clip", "0.05", "--pol-eval-nonneg-weight", "2.0"],
    ),
    "p5_v2": (
        "configs/conditions/p5_v2_fork_iso.yaml",
        ["--asl-gamma-neg", "3.0", "--asl-clip", "0.05", "--pol-eval-nonneg-weight", "2.0", "--fork-layers", "3"],
    ),
    "p6_v2": (
        "configs/conditions/p6_v2_cue_det.yaml",
        ["--asl-gamma-neg", "3.0", "--asl-clip", "0.05", "--pol-eval-nonneg-weight", "2.0", "--fork-layers", "3"],
    ),
    "p7_v2": (
        "configs/conditions/p7_v2_m3_ablated.yaml",
        ["--asl-gamma-neg", "3.0", "--asl-clip", "0.05", "--pol-eval-nonneg-weight", "2.0", "--fork-layers", "3"],
    ),
}

LOCKED_LRS = {
    "phobert_base_v2": {"b2": "5e-5", "b3": "5e-5", "p4_v2": "5e-5", "p5_v2": "5e-5", "p6_v2": "3e-5", "p7_v2": "3e-5"},
    "visobert": {"b2": "5e-5", "b3": "5e-5", "p4_v2": "5e-5", "p5_v2": "5e-5", "p6_v2": "3e-5", "p7_v2": "3e-5"},
    "mdeberta_v3_base": {"b2": "3e-5", "b3": "3e-5", "p4_v2": "3e-5", "p5_v2": "3e-5", "p6_v2": "3e-5", "p7_v2": "3e-5"},
    "xlm_roberta_large": {"b2": "1.5e-5", "p6_v2": "1.5e-5", "p7_v2": "1.5e-5"},
}


def run_cmd(cmd: list[str]) -> None:
    print(f"\n[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(LOCKED_LRS.keys()))
    ap.add_argument("--conditions", nargs="+", required=True, choices=list(CONDITION_SPECS.keys()))
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43, 59, 71])
    ap.add_argument("--ckpt-root", type=Path, default=Path("runs_heldout/p1_checkpoints"))
    ap.add_argument("--eval-root", type=Path, default=Path("runs_heldout/eval_p1"))
    ap.add_argument("--data-dev-dir", type=Path, default=Path("data_dev"))
    ap.add_argument("--data-heldout-dir", type=Path, default=Path("data_heldout"))
    ap.add_argument("--data-external-dir", type=Path, default=Path("data_external"))
    ap.add_argument("--confirm-heldout-eval", action="store_true", default=False)
    ap.add_argument("--cleanup-ckpt-after-eval", action="store_true", default=False)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    args = ap.parse_args()

    bb_cfg = f"configs/backbones/{args.backbone}.yaml"
    py = sys.executable

    for cond in args.conditions:
        cond_cfg, extra_flags = CONDITION_SPECS[cond]
        lr = LOCKED_LRS[args.backbone][cond]
        for seed in args.seeds:
            run_dir = args.ckpt_root / args.backbone / cond / f"seed_{seed}"
            eval_dir = args.eval_root / args.backbone / cond / f"seed_{seed}"
            eval_manifest = eval_dir / "heldout_eval_manifest.json"
            if eval_manifest.is_file():
                print(f"[SKIP DONE] {args.backbone}/{cond}/seed_{seed} already evaluated.", flush=True)
                continue

            ckpt_file = run_dir / "best_model.pt"
            if not (ckpt_file.is_file() and (run_dir / "calibration.json").is_file() and (run_dir / "run_manifest.json").is_file()):
                cmd = [
                    py, "-u", "-m", "src.train.run_experiment",
                    "--backbone-config", bb_cfg,
                    "--condition-config", cond_cfg,
                    "--sandbox", "p1_v1_dev",
                    "--data-dir", str(args.data_dev_dir),
                    "--output-dir", str(args.ckpt_root / args.backbone / cond),
                    "--seeds", str(seed),
                    "--backbone-lr", lr,
                    "--save-checkpoint",
                    *extra_flags,
                ]
                run_cmd(cmd)

            if args.confirm_heldout_eval and (args.data_heldout_dir / "manifest.json").is_file():
                eval_cmd = [
                    py, "-u", "scripts/eval_heldout_checkpoint.py",
                    "--run-dir", str(run_dir),
                    "--data-heldout-dir", str(args.data_heldout_dir),
                    "--data-external-dir", str(args.data_external_dir),
                    "--output-dir", str(eval_dir),
                    "--batch-size", str(args.eval_batch_size),
                    "--confirm-heldout-eval",
                ]
                run_cmd(eval_cmd)
                if args.cleanup_ckpt_after_eval and eval_manifest.is_file():
                    meta = json.loads(eval_manifest.read_text(encoding="utf-8"))
                    if len(meta.get("summary", {})) >= 4 and ckpt_file.is_file():
                        ckpt_file.unlink()
                        print(f"[DISK CLEAN] Removed {ckpt_file} after verified held-out eval.", flush=True)
            else:
                print(f"[TRAINED ONLY] {run_dir} saved; waiting for data_heldout/manifest.json + --confirm-heldout-eval.", flush=True)


if __name__ == "__main__":
    main()
