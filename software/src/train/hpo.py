"""Equal-budget dev-only hyperparameter sweep runner."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from ..constants import PRAG_HEADS


DEFAULT_LR_GRID: tuple[float, ...] = (2e-5, 3e-5, 5e-5)
DEFAULT_ASL_GRID: tuple[tuple[float, float], ...] = (
    (2.0, 0.05),
    (3.0, 0.05),
    (4.0, 0.10),
)


def build_hpo_trials(
    condition: str,
    lr_grid: Sequence[float] = DEFAULT_LR_GRID,
    asl_grid: Sequence[tuple[float, float]] = DEFAULT_ASL_GRID,
    frozen_asl: tuple[float, float] | None = None,
) -> list[dict[str, Any]]:
    """Construct equal-budget HPO trial grid strictly adhering to the experimental protocol (README.md).

    - B1, B3, P5, P6, P7_masked_only, P7: 3-point LR grid {2e-5, 3e-5, 5e-5}
      (M2/M3 auxiliary loss weights are locked a priori — ZERO extra HPO DOF!)
    - B2, B2_aux_matched: 3-point LR grid x {sqrt_bce, bce} so B2 is genuinely strong
    - P4: 3-point LR grid x 3 ASL (gamma_neg, clip) pairs; winning ASL pair is then
      frozen across P5, P6, P7_masked_only, P7.
    """
    cond = condition.upper()
    trials: list[dict[str, Any]] = []

    if cond in ("B2", "B2_AUX_MATCHED"):
        for loss_type in ("sqrt_bce", "bce"):
            for lr in lr_grid:
                trials.append(
                    {
                        "trial_id": f"{cond}_{loss_type}_lr{lr:.0e}",
                        "backbone_lr": float(lr),
                        "prag_loss_type": loss_type,
                    }
                )
    elif cond == "P4":
        for gamma_neg, clip in asl_grid:
            for lr in lr_grid:
                trials.append(
                    {
                        "trial_id": f"P4_g{gamma_neg:g}_m{clip:g}_lr{lr:.0e}",
                        "backbone_lr": float(lr),
                        "prag_loss_type": "asl",
                        "asl_gamma_neg": float(gamma_neg),
                        "asl_clip": float(clip),
                    }
                )
    elif cond == "P4_V2":
        v2_asl = ((2.0, 0.05), (3.0, 0.05)) if frozen_asl is None else (frozen_asl,)
        for gamma_neg, clip in v2_asl:
            for lr in lr_grid:
                trials.append(
                    {
                        "trial_id": f"P4_V2_g{gamma_neg:g}_m{clip:g}_lr{lr:.0e}",
                        "backbone_lr": float(lr),
                        "prag_loss_type": "asl",
                        "asl_gamma_neg": float(gamma_neg),
                        "asl_clip": float(clip),
                    }
                )
    else:
        for lr in lr_grid:
            t: dict[str, Any] = {
                "trial_id": f"{cond}_lr{lr:.0e}",
                "backbone_lr": float(lr),
            }
            if frozen_asl is not None and cond in (
                "P5", "P6", "P7_MASKED_ONLY", "P7",
                "P5_V2", "P6_V2", "P7_V2",
            ):
                t["asl_gamma_neg"] = float(frozen_asl[0])
                t["asl_clip"] = float(frozen_asl[1])
            trials.append(t)

    return trials


def run_dev_hpo(
    condition: str,
    run_trial_fn: Callable[[dict[str, Any]], dict[str, Any]],
    output_dir: str | Path,
    *,
    lr_grid: Sequence[float] = DEFAULT_LR_GRID,
    asl_grid: Sequence[tuple[float, float]] = DEFAULT_ASL_GRID,
    frozen_asl: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Execute equal-budget dev HPO on seed=17 and persist full trial ledger."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trials = build_hpo_trials(
        condition=condition,
        lr_grid=lr_grid,
        asl_grid=asl_grid,
        frozen_asl=frozen_asl,
    )

    ledger: list[dict[str, Any]] = []
    best_trial: dict[str, Any] | None = None
    best_score = -1.0

    for idx_t, trial in enumerate(trials, start=1):
        print(f"[HPO {condition.upper()} {idx_t}/{len(trials)}] START {trial}", flush=True)
        metrics = run_trial_fn(trial)
        score = float(metrics.get("selection_score", -1.0))
        print(
            f"[HPO {condition.upper()} {idx_t}/{len(trials)}] DONE {trial['trial_id']} "
            f"sel={score:.4f} pr_auc={metrics.get('dev_mean_pr_auc')} pos_f1={metrics.get('dev_mean_positive_f1')}",
            flush=True,
        )
        entry = {
            "trial": trial,
            "selection_score": score,
            "summary": metrics,
        }
        ledger.append(entry)
        if score > best_score:
            best_score = score
            best_trial = entry

    result = {
        "condition": condition.upper(),
        "n_trials": len(ledger),
        "best_trial": best_trial,
        "trials": ledger,
    }
    (out_dir / "hpo_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if best_trial is not None:
        (out_dir / "best_hparams.json").write_text(
            json.dumps(best_trial["trial"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return result
