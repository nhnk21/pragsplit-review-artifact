#!/usr/bin/env python3
"""held-out Tier 1 Bidirectional H4-Test Runner (Strictly guarded by --confirm-heldout-eval)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_train_and_eval import CONDITION_SPECS, LOCKED_LRS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(LOCKED_LRS.keys()))
    ap.add_argument("--conditions", nargs="+", default=["b2", "p6_v2", "p7_v2"], choices=list(CONDITION_SPECS.keys()))
    ap.add_argument(
        "--sandboxes",
        nargs="+",
        default=["tier1_h4_vigo_to_vsmec", "tier1_h4_vsmec_to_vigo"],
        choices=["tier1_h4_vigo_to_vsmec", "tier1_h4_vsmec_to_vigo"],
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43, 59, 71])
    ap.add_argument("--data-heldout-dir", type=Path, default=Path("data_heldout"))
    ap.add_argument("--output-root", type=Path, default=Path("runs_heldout/tier1_h4"))
    ap.add_argument("--confirm-heldout-eval", action="store_true", default=False)
    args = ap.parse_args()

    if not args.confirm_heldout_eval:
        raise PermissionError("HELD-OUT EVALUATION GUARD: pass --confirm-heldout-eval after evaluation protocol sign-off!")

    bb_cfg = f"configs/backbones/{args.backbone}.yaml"
    py = sys.executable

    for sb in args.sandboxes:
        for cond in args.conditions:
            cond_cfg, extra_flags = CONDITION_SPECS[cond]
            lr = LOCKED_LRS[args.backbone][cond]
            out_dir = args.output_root / args.backbone / sb / cond
            for seed in args.seeds:
                seed_dir = out_dir / f"seed_{seed}"
                if (seed_dir / "metrics_target_dev.json").is_file() and (seed_dir / "run_manifest.json").is_file():
                    print(f"[SKIP DONE] {args.backbone}/{sb}/{cond}/seed_{seed}", flush=True)
                    continue
                cmd = [
                    py, "-u", "-m", "src.train.run_experiment",
                    "--backbone-config", bb_cfg,
                    "--condition-config", cond_cfg,
                    "--sandbox", sb,
                    "--data-dir", str(args.data_heldout_dir),
                    "--output-dir", str(out_dir),
                    "--seeds", str(seed),
                    "--backbone-lr", lr,
                    "--allow-test-eval",
                    *extra_flags,
                ]
                print(f"\n[RUN] {' '.join(cmd)}", flush=True)
                subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


if __name__ == "__main__":
    main()
