#!/usr/bin/env python3
"""Multi-Seed Ablation and Control Runner (P1: v1_dev and optional Bidirectional H4-Dev)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]

BACKBONE_CONFIGS = {
    "visobert": "configs/backbones/visobert.yaml",
    "phobert_base_v2": "configs/backbones/phobert_base_v2.yaml",
    "mdeberta_v3_base": "configs/backbones/mdeberta_v3_base.yaml",
    "xlm_roberta_large": "configs/backbones/xlm_roberta_large.yaml",
}

CONDITION_CONFIGS = {
    "b1": "configs/conditions/b1_single_task.yaml",
    "b1_asl_poolmid": "configs/conditions/b1_asl_poolmid.yaml",
    "b2": "configs/conditions/b2_flat_mtl.yaml",
    "b2_pcgrad": "configs/conditions/b2_pcgrad.yaml",
    "b3": "configs/conditions/b3_flat_rationale.yaml",
    "p4_v2": "configs/conditions/p4_v2_loss_bal.yaml",
    "p4_pcgrad": "configs/conditions/p4_pcgrad.yaml",
    "p4_cap": "configs/conditions/p4_cap.yaml",
    "p4_flat_pool_mid": "configs/conditions/p4_flat_pool_mid.yaml",
    "p4_par": "configs/conditions/p4_par.yaml",
    "p4_par_asym": "configs/conditions/p4_par_asym.yaml",
    "p4_adapter": "configs/conditions/p4_adapter.yaml",
    "p4_adapter_cue": "configs/conditions/p4_adapter_cue.yaml",
    "p5_v2": "configs/conditions/p5_v2_fork_iso.yaml",
    "p5_no_gscale": "configs/conditions/p5_no_gscale.yaml",
    "p5_rand_r1": "configs/conditions/p5_rand_r1.yaml",
    "p5_rand_r2": "configs/conditions/p5_rand_r2.yaml",
    "p5_rand_r3": "configs/conditions/p5_rand_r3.yaml",
    "sym_fork_semantic": "configs/conditions/sym_fork_semantic.yaml",
    "sym_fork_rand1": "configs/conditions/sym_fork_rand1.yaml",
    "p5_rat": "configs/conditions/p5_rat.yaml",
    "p6_v2": "configs/conditions/p6_v2_cue_det.yaml",
    "p6_v2_w1": "configs/conditions/p6_v2_w1.yaml",
    "p6_shuf": "configs/conditions/p6_shuf.yaml",
    "p7_v2": "configs/conditions/p7_v2_m3_ablated.yaml",
}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_done(seed_dir: Path, expected_v2_sha: str | None, require_target_dev: bool = False) -> bool:
    man_p = seed_dir / "run_manifest.json"
    met_p = seed_dir / "metrics_dev.json"
    if not (man_p.is_file() and met_p.is_file()):
        return False
    if require_target_dev and not (seed_dir / "metrics_target_dev.json").is_file():
        return False
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if expected_v2_sha and man.get("manifest_v2_sha256") != expected_v2_sha:
        return False
    return man.get("test_read") is False and man.get("h6_read") is False


def _run_seed(
    *,
    backbone_cfg: str,
    condition_key: str,
    sandbox: str,
    out_dir: Path,
    seed: int,
    extra_args: list[str],
    expected_v2_sha: str | None,
    single_task_head: str | None = None,
    micro_batch_size: int | None = None,
    grad_accum_steps: int | None = None,
) -> None:
    sub = f"head_{single_task_head}_seed_{seed}" if single_task_head else f"seed_{seed}"
    if _is_done(out_dir / sub, expected_v2_sha, require_target_dev=(sandbox != "p1_v1_dev")):
        print(f"[ABLATION SKIP-DONE] {sandbox}/{condition_key}/{sub}", flush=True)
        return

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "src.train.run_experiment",
        "--backbone-config",
        backbone_cfg,
        "--condition-config",
        CONDITION_CONFIGS[condition_key],
        "--sandbox",
        sandbox,
        "--data-dir",
        "data_dev",
        "--output-dir",
        str(out_dir),
        "--seeds",
        str(seed),
    ]
    if single_task_head:
        cmd += ["--single-task-head", single_task_head]
    if micro_batch_size is not None:
        cmd += ["--micro-batch-size", str(micro_batch_size)]
    if grad_accum_steps is not None:
        cmd += ["--grad-accum-steps", str(grad_accum_steps)]
    cmd += extra_args

    print(f"\n[ABLATION RUN] {sandbox}/{condition_key}/{sub}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ablation run failed (rc={proc.returncode}): {sandbox}/{condition_key}/{sub}")
    met_p = out_dir / sub / ("metrics_target_dev.json" if sandbox != "p1_v1_dev" else "metrics_dev.json")
    if met_p.is_file():
        m = json.loads(met_p.read_text(encoding="utf-8"))
        pr = m["pragmatic_dev_threshold"]["mean_pr_auc"] * 100.0
        f1 = m["pragmatic_dev_threshold"]["mean_positive_f1"] * 100.0
        print(
            f"[ABLATION DONE {time.time()-t0:.0f}s] {sandbox}/{condition_key}/{sub} "
            f"PR={pr:.2f} PosF1={f1:.2f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-seed PragSplit ablation and control runner.")
    ap.add_argument("--backbone", required=True, choices=list(BACKBONE_CONFIGS.keys()))
    ap.add_argument("--output-root", type=Path, default=Path("runs_ablation"))
    ap.add_argument(
        "--sandboxes",
        nargs="+",
        default=["p1_v1_dev"],
        choices=["p1_v1_dev", "p2_h4_vigo_to_vsmec", "p2_h4_vsmec_to_vigo"],
    )
    ap.add_argument(
        "--p1-conditions",
        nargs="+",
        default=["b1", "b2", "b3", "p4_v2", "p5_v2", "p6_v2", "p7_v2"],
        choices=list(CONDITION_CONFIGS.keys()),
    )
    ap.add_argument(
        "--p2-conditions",
        nargs="+",
        default=["b2", "p6_v2", "p7_v2"],
        choices=["b2", "p4_v2", "p6_v2", "p7_v2"],
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43, 59, 71])
    ap.add_argument("--h4-seeds", type=int, nargs="+", default=[17, 29, 43])
    ap.add_argument("--fork-layers", type=int, required=True)
    ap.add_argument("--w-eval-nonneg", type=float, default=2.0)
    ap.add_argument("--asl-gamma-neg", type=float, default=3.0)
    ap.add_argument("--asl-clip", type=float, default=0.05)
    ap.add_argument("--b2-loss", type=str, default="sqrt_bce", choices=["sqrt_bce", "bce"])
    ap.add_argument("--b1-lr", type=float, default=3e-5)
    ap.add_argument("--b2-lr", type=float, default=3e-5)
    ap.add_argument("--b3-lr", type=float, default=3e-5)
    ap.add_argument("--p4-lr", type=float, default=3e-5)
    ap.add_argument("--p5-lr", type=float, default=3e-5)
    ap.add_argument("--p6-lr", type=float, default=3e-5)
    ap.add_argument("--p7-lr", type=float, default=3e-5)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=None)
    args = ap.parse_args()

    bb_cfg = BACKBONE_CONFIGS[args.backbone]
    proto_path = REPO_ROOT / "README.md"
    v2_sha = _sha256(proto_path) if proto_path.is_file() else None
    print(f"[ABLATION] backbone={args.backbone}", flush=True)

    lr_map = {
        "b1": args.b1_lr,
        "b2": args.b2_lr,
        "b2_pcgrad": args.b2_lr,
        "b3": args.b3_lr,
        "p4_v2": args.p4_lr,
        "p4_cap": args.p4_lr,
        "p4_flat_pool_mid": args.p4_lr,
        "p4_par": args.p4_lr,
        "p4_par_asym": args.p4_lr,
        "p4_adapter": args.p4_lr,
        "p5_v2": args.p5_lr,
        "p5_no_gscale": args.p5_lr,
        "p5_rand_r1": args.p5_lr,
        "p5_rand_r2": args.p5_lr,
        "p5_rand_r3": args.p5_lr,
        "p5_rat": args.p5_lr,
        "p6_v2": args.p6_lr,
        "p6_v2_w1": args.p6_lr,
        "p6_shuf": args.p6_lr,
        "p7_v2": args.p7_lr,
    }

    asl_conds = {
        "p4_v2", "p4_cap", "p4_flat_pool_mid", "p4_par", "p4_par_asym", "p4_adapter",
        "p5_v2", "p5_no_gscale", "p5_rand_r1", "p5_rand_r2", "p5_rand_r3", "p5_rat",
        "p6_v2", "p6_v2_w1", "p6_shuf", "p7_v2",
    }
    fork_conds = {
        "p4_flat_pool_mid", "p4_par", "p4_par_asym", "p4_adapter",
        "p5_v2", "p5_no_gscale", "p5_rand_r1", "p5_rand_r2", "p5_rand_r3", "p5_rat",
        "p6_v2", "p6_v2_w1", "p6_shuf", "p7_v2",
    }

    def _cond_args(ck: str) -> list[str]:
        extra = ["--backbone-lr", str(lr_map[ck])]
        if ck == "b2":
            extra += ["--prag-loss-type", args.b2_loss]
        elif ck in asl_conds:
            w_nonneg = 1.0 if ck == "p6_v2_w1" else args.w_eval_nonneg
            extra += [
                "--asl-gamma-neg", str(args.asl_gamma_neg),
                "--asl-clip", str(args.asl_clip),
                "--pol-eval-nonneg-weight", str(w_nonneg),
            ]
            if ck in fork_conds:
                extra += ["--fork-layers", str(args.fork_layers)]
        return extra

    for sandbox in args.sandboxes:
        conds = args.p1_conditions if sandbox == "p1_v1_dev" else args.p2_conditions
        seeds = args.seeds if sandbox == "p1_v1_dev" else args.h4_seeds
        for ck in conds:
            out_dir = args.output_root / args.backbone / sandbox / ck
            extra = _cond_args(ck)
            if ck == "b1":
                for head in ("idiom", "code_switch"):
                    for s in seeds:
                        _run_seed(
                            backbone_cfg=bb_cfg,
                            condition_key=ck,
                            sandbox=sandbox,
                            out_dir=out_dir,
                            seed=s,
                            extra_args=extra,
                            expected_v2_sha=v2_sha,
                            single_task_head=head,
                            micro_batch_size=args.micro_batch_size,
                            grad_accum_steps=args.grad_accum_steps,
                        )
            else:
                for s in seeds:
                    _run_seed(
                        backbone_cfg=bb_cfg,
                        condition_key=ck,
                        sandbox=sandbox,
                        out_dir=out_dir,
                        seed=s,
                        extra_args=extra,
                        expected_v2_sha=v2_sha,
                        micro_batch_size=args.micro_batch_size,
                        grad_accum_steps=args.grad_accum_steps,
                    )

    print(f"\n[ABLATION ALL COMPLETE] backbone={args.backbone}", flush=True)


if __name__ == "__main__":
    main()
