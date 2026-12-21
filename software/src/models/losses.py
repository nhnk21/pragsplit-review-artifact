"""Loss functions for PragSplit and 1-factor ablation conditions.

Implements:
- AsymmetricLoss (Ridnik et al., 2021) for long-tail multi-label pragmatics
- SqrtPosWeightBCELoss for clean baseline B2/B3 baseline reproduction
- MaskedTokenCueLoss strictly active only on rows with human cue_texts spans
- MaskedSurfacePolarityLoss strictly active on explicit surface_polarity annotations
  or independent literal-sentiment anchor batches (NEVER imputed from y=0)
- PragSplitLoss unifying all ablation conditions cleanly without Kendall collapse
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import EVAL_INDICES, IGNORE_INDEX, LEXICAL_INDICES


def compute_sqrt_pos_weights(
    binary_labels: np.ndarray,
    min_weight: float = 1.0,
    max_weight: float = 5.0,
) -> list[float]:
    """Compute clipped sqrt(n_neg / n_pos) positive class weights per binary head."""
    arr = np.asarray(binary_labels, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array [N, C], got shape {arr.shape}")
    weights: list[float] = []
    for col in range(arr.shape[1]):
        valid = arr[:, col] >= 0
        y = arr[valid, col]
        n_pos = float((y > 0.5).sum())
        n_neg = float((y <= 0.5).sum())
        if n_pos <= 0.0:
            w = min_weight
        else:
            w = float(np.sqrt(n_neg / n_pos))
        weights.append(float(np.clip(w, min_weight, max_weight)))
    return weights


class AsymmetricLoss(nn.Module):
    """Multi-label Asymmetric Loss (Ridnik et al., 2021).

    L_ASL = - y * (1 - p)^gamma_pos * log(p)
            - (1 - y) * (p_m)^gamma_neg * log(1 - p_m)
    where p_m = max(p - clip, 0).
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 3.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        detach_focal_weight: bool = True,
    ) -> None:
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.eps = float(eps)
        self.detach_focal_weight = bool(detach_focal_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = logits.float()
        y = targets.float()

        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos

        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = -(los_pos + los_neg)

        if self.gamma_pos > 0.0 or self.gamma_neg > 0.0:
            if self.detach_focal_weight:
                with torch.no_grad():
                    pt0 = xs_pos * y
                    pt1 = xs_neg * (1.0 - y)
                    pt = pt0 + pt1
                    one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
                    one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
            else:
                pt0 = xs_pos * y
                pt1 = xs_neg * (1.0 - y)
                pt = pt0 + pt1
                one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
                one_sided_w = torch.pow((1.0 - pt).clamp(min=0.0), one_sided_gamma)
            loss = loss * one_sided_w

        if mask is not None:
            m = mask.float()
            denom = m.sum()
            if denom.item() <= 0.0:
                return x.sum() * 0.0
            # Ridnik et al. (2021) canonical class-sum / batch-mean reduction:
            # C * (loss * m).sum() / m.sum() equals loss.sum(dim=-1).mean() when all entries are valid.
            num_classes = float(x.shape[-1]) if x.ndim >= 2 else 1.0
            return num_classes * (loss * m).sum() / denom

        if loss.ndim >= 2:
            return loss.sum(dim=-1).mean()
        return loss.mean()


class SqrtPosWeightBCELoss(nn.Module):
    """Class-weighted BCE loss with optional per-element mask."""

    def __init__(self, pos_weight: Sequence[float] | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer(
                "pos_weight",
                torch.tensor([float(w) for w in pos_weight], dtype=torch.float32),
            )
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = logits.float()
        y = targets.float()
        pw = self.pos_weight.to(device=x.device, dtype=torch.float32) if self.pos_weight is not None else None
        loss = F.binary_cross_entropy_with_logits(x, y, pos_weight=pw, reduction="none")
        if mask is not None:
            m = mask.float()
            denom = m.sum()
            if denom.item() <= 0.0:
                return x.sum() * 0.0
            return (loss * m).sum() / denom
        return loss.mean()


class MaskedTokenCueLoss(nn.Module):
    """Masked token-level supervision for human verbatim cue_texts spans.

    Strictly active ONLY on rows where `cue_has_span == 1` (non-empty gold cue_texts).
    Never penalizes missing spans on rows where annotators were not required to mark cues.
    """

    def __init__(
        self,
        pos_weight: float = 2.0,
        focal_gamma: float = 0.0,
    ) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.focal_gamma = float(focal_gamma)

    def forward(
        self,
        cue_logits: torch.Tensor,
        cue_token_targets: torch.Tensor,
        cue_has_span: torch.Tensor,
        token_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked token-level BCE / focal loss.

        Args:
            cue_logits: [B, T] raw token cue logits.
            cue_token_targets: [B, T] binary float targets (1.0 inside cue span, 0.0 outside).
            cue_has_span: [B] bool/float indicator (1 iff row has non-empty gold cue_texts).
            token_valid_mask: [B, T] bool/float indicator for non-padding content tokens.
        """
        x = cue_logits.float()
        y = cue_token_targets.float()
        row_mask = cue_has_span.float().unsqueeze(-1)  # [B, 1]
        active_mask = row_mask * token_valid_mask.float()  # [B, T]
        denom = active_mask.sum()
        if denom.item() <= 0.0:
            return x.sum() * 0.0

        pw = torch.tensor(self.pos_weight, device=x.device, dtype=torch.float32)
        bce = F.binary_cross_entropy_with_logits(x, y, pos_weight=pw, reduction="none")
        if self.focal_gamma > 0.0:
            p = torch.sigmoid(x)
            pt = p * y + (1.0 - p) * (1.0 - y)
            bce = bce * torch.pow((1.0 - pt).clamp(min=0.0), self.focal_gamma)

        return (bce * active_mask).sum() / denom


class MaskedSurfacePolarityLoss(nn.Module):
    """Cross-entropy strictly masked to explicitly annotated surface_polarity or literal anchors.

    Rows with IGNORE_INDEX (-100) contribute strictly zero loss.
    """

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)

    def forward(self, surface_logits: torch.Tensor, surface_targets: torch.Tensor) -> torch.Tensor:
        x = surface_logits.float()
        y = surface_targets.long()
        valid = y != IGNORE_INDEX
        if not bool(valid.any().item()):
            return x.sum() * 0.0
        return F.cross_entropy(
            x,
            y,
            ignore_index=IGNORE_INDEX,
            label_smoothing=self.label_smoothing,
        )


class PragSplitLoss(nn.Module):
    """Unified, fixed-weight composite loss for all PragSplit v1/v2 and baseline conditions."""

    def __init__(
        self,
        prag_loss_type: str = "asl",
        lex_loss_type: str | None = None,
        eval_loss_type: str | None = None,
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 3.0,
        asl_clip: float = 0.05,
        bce_pos_weight: Sequence[float] | None = None,
        lambda_lex: float = 1.0,
        lambda_eval: float = 1.0,
        lambda_pol: float = 1.0,
        lambda_pol0: float = 0.25,
        lambda_surf: float = 0.5,
        lambda_cue: float = 0.5,
        lambda_cooc_l2: float = 1e-2,
        lambda_emo: float = 0.5,
        lambda_rat: float = 0.1,
        cue_pos_weight: float = 2.0,
        cue_focal_gamma: float = 0.0,
        pol_label_smoothing: float = 0.0,
        pol_eval_nonneg_weight: float = 1.0,
        active_prag_indices: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.prag_loss_type = prag_loss_type.lower()
        self.lex_loss_type = (lex_loss_type or prag_loss_type).lower()
        self.eval_loss_type = (eval_loss_type or prag_loss_type).lower()
        self.lambda_lex = float(lambda_lex)
        self.lambda_eval = float(lambda_eval)
        self.lambda_pol = float(lambda_pol)
        self.lambda_pol0 = float(lambda_pol0)
        self.lambda_surf = float(lambda_surf)
        self.lambda_cue = float(lambda_cue)
        self.lambda_cooc_l2 = float(lambda_cooc_l2)
        self.lambda_emo = float(lambda_emo)
        self.lambda_rat = float(lambda_rat)
        self.pol_label_smoothing = float(pol_label_smoothing)
        self.pol_eval_nonneg_weight = float(pol_eval_nonneg_weight)
        self.active_prag_indices = tuple(active_prag_indices) if active_prag_indices is not None else None

        def _make_prag_fn(ltype: str, subset_indices: Sequence[int] | None) -> nn.Module:
            if ltype == "asl":
                return AsymmetricLoss(gamma_pos=asl_gamma_pos, gamma_neg=asl_gamma_neg, clip=asl_clip)
            if ltype in ("bce", "sqrt_bce"):
                if ltype == "sqrt_bce" and bce_pos_weight is not None:
                    pw = [bce_pos_weight[i] for i in subset_indices] if subset_indices is not None else list(bce_pos_weight)
                else:
                    pw = None
                return SqrtPosWeightBCELoss(pos_weight=pw)
            raise ValueError(f"Unsupported prag loss type: {ltype}")

        self.lex_loss_fn: nn.Module = _make_prag_fn(self.lex_loss_type, LEXICAL_INDICES)
        self.eval_loss_fn: nn.Module = _make_prag_fn(self.eval_loss_type, EVAL_INDICES)
        self.full_prag_loss_fn: nn.Module = _make_prag_fn(self.prag_loss_type, self.active_prag_indices)

        self.cue_loss_fn = MaskedTokenCueLoss(pos_weight=cue_pos_weight, focal_gamma=cue_focal_gamma)
        self.surf_loss_fn = MaskedSurfacePolarityLoss(label_smoothing=0.0)

    def _compute_polarity_ce(
        self,
        pol_logits: torch.Tensor,
        y_pol: torch.Tensor,
        prag_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Polarity cross-entropy with optional M4_v2 anti-shortcut upweighting on (is_eval=1 & pol!=neg)."""
        valid = y_pol != IGNORE_INDEX
        if not bool(valid.any().item()):
            return pol_logits.float().sum() * 0.0

        if self.pol_eval_nonneg_weight == 1.0 or prag_labels is None:
            return F.cross_entropy(
                pol_logits.float(),
                y_pol,
                ignore_index=IGNORE_INDEX,
                label_smoothing=self.pol_label_smoothing,
            )

        per_ex = F.cross_entropy(
            pol_logits.float(),
            y_pol,
            ignore_index=IGNORE_INDEX,
            label_smoothing=self.pol_label_smoothing,
            reduction="none",
        )
        eval_idx = list(EVAL_INDICES)
        is_eval = prag_labels[:, eval_idx].sum(dim=-1) > 0.5
        is_nonneg = y_pol != 0  # POLARITY_LABELS[0] == "negative"
        weights = torch.where(
            valid & is_eval & is_nonneg,
            torch.full_like(per_ex, self.pol_eval_nonneg_weight),
            valid.float(),
        )
        return (per_ex * weights).sum() / weights.sum().clamp(min=1.0)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        model: nn.Module | None = None,
        literal_anchor_only: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total training loss and per-term detached diagnostics.

        If `literal_anchor_only=True` (independent UIT-VSFC/AIVIVN anchor batch),
        supervises STRICTLY `surface_logits` so auxiliary neutral-prior skew never
        distorts `polarity_intended` or pragmatic heads.
        """
        device = outputs["surface_logits"].device if literal_anchor_only and "surface_logits" in outputs else outputs["prag_logits"].device
        total = torch.zeros((), device=device, dtype=torch.float32)
        stats: dict[str, float] = {}

        if literal_anchor_only:
            if "surface_logits" in outputs and "surface_polarity" in batch:
                l_surf = self.surf_loss_fn(outputs["surface_logits"], batch["surface_polarity"])
                total = total + self.lambda_surf * l_surf
                stats["loss_surf_anchor"] = float(l_surf.detach().item())
            stats["loss_total"] = float(total.detach().item())
            return total, stats

        # 1. Pragmatic heads
        if "prag_labels" in batch and batch["prag_labels"] is not None:
            prag_logits = outputs["prag_logits"]
            prag_labels = batch["prag_labels"]
            prag_mask = batch.get("prag_mask")
            if prag_mask is None:
                prag_mask = (prag_labels >= 0).float()

            if self.active_prag_indices is not None:
                idx = list(self.active_prag_indices)
                l_prag = self.full_prag_loss_fn(
                    prag_logits[:, idx], prag_labels[:, idx], prag_mask[:, idx]
                )
                total = total + l_prag
                stats["loss_prag"] = float(l_prag.detach().item())
            else:
                lex_idx = list(LEXICAL_INDICES)
                eval_idx = list(EVAL_INDICES)
                l_lex = self.lex_loss_fn(
                    prag_logits[:, lex_idx], prag_labels[:, lex_idx], prag_mask[:, lex_idx]
                )
                l_eval = self.eval_loss_fn(
                    prag_logits[:, eval_idx], prag_labels[:, eval_idx], prag_mask[:, eval_idx]
                )
                n_total_heads = float(len(lex_idx) + len(eval_idx))
                # Per-branch scaling: ASL already uses Ridnik class-sum (C * mean), while BCE returns mean over C.
                w_lex = self.lambda_lex if self.lex_loss_type == "asl" else (len(lex_idx) / n_total_heads) * self.lambda_lex
                w_eval = self.lambda_eval if self.eval_loss_type == "asl" else (len(eval_idx) / n_total_heads) * self.lambda_eval
                total = total + w_lex * l_lex + w_eval * l_eval
                stats["loss_lex"] = float(l_lex.detach().item())
                stats["loss_eval"] = float(l_eval.detach().item())

        # 2. Intended polarity (final + optional pre-refinement auxiliary)
        if "polarity_logits" in outputs and "polarity_intended" in batch and batch["polarity_intended"] is not None:
            y_pol = batch["polarity_intended"].long()
            if bool((y_pol != IGNORE_INDEX).any().item()):
                l_pol = self._compute_polarity_ce(
                    outputs["polarity_logits"], y_pol, batch.get("prag_labels")
                )
                total = total + self.lambda_pol * l_pol
                stats["loss_pol"] = float(l_pol.detach().item())

                if "polarity_logits_0" in outputs and self.lambda_pol0 > 0.0:
                    l_pol0 = self._compute_polarity_ce(
                        outputs["polarity_logits_0"], y_pol, batch.get("prag_labels")
                    )
                    total = total + self.lambda_pol0 * l_pol0
                    stats["loss_pol0"] = float(l_pol0.detach().item())

        # 3. Masked human surface_polarity (STRICTLY non-circular: -100 where unannotated!)
        # Prefer detached-trunk surface_logits_aux (PragSplit v2) when present so surf_loss never touches shared trunk/lex
        surf_logits_for_loss = outputs.get("surface_logits_aux", outputs.get("surface_logits"))
        if surf_logits_for_loss is not None and "surface_polarity" in batch and batch["surface_polarity"] is not None:
            l_surf = self.surf_loss_fn(surf_logits_for_loss, batch["surface_polarity"])
            total = total + self.lambda_surf * l_surf
            stats["loss_surf"] = float(l_surf.detach().item())

        # 4. Masked human cue_texts token span loss (Module M2 / M2_v2)
        # Prefer detached-trunk cue_logits_aux (PragSplit v2) when present so cue_loss never touches shared trunk/lex
        cue_logits_for_loss = outputs.get("cue_logits_aux", outputs.get("cue_logits"))
        if (
            cue_logits_for_loss is not None
            and "cue_token_mask" in batch
            and "cue_has_span" in batch
            and batch["cue_token_mask"] is not None
        ):
            valid_tok = batch.get("cue_valid_token_mask", batch["attention_mask"])
            l_cue = self.cue_loss_fn(
                cue_logits_for_loss,
                batch["cue_token_mask"],
                batch["cue_has_span"],
                valid_tok,
            )
            total = total + self.lambda_cue * l_cue
            stats["loss_cue"] = float(l_cue.detach().item())

        # 5. Off-diagonal L2 regularization on W_cooc (Module M3)
        if model is not None and hasattr(model, "get_cooc_matrix") and self.lambda_cooc_l2 > 0.0:
            w_cooc = model.get_cooc_matrix()
            if w_cooc is not None:
                l_reg = torch.sum(w_cooc.float() ** 2)
                total = total + self.lambda_cooc_l2 * l_reg
                stats["loss_cooc_l2"] = float(l_reg.detach().item())

        # 6. Optional emotion head (off by default in clean B2/PragSplit)
        if "emotion_logits" in outputs and "emotion" in batch and batch["emotion"] is not None:
            y_emo = batch["emotion"].long()
            if bool((y_emo != IGNORE_INDEX).any().item()):
                l_emo = F.cross_entropy(outputs["emotion_logits"].float(), y_emo, ignore_index=IGNORE_INDEX)
                total = total + self.lambda_emo * l_emo
                stats["loss_emo"] = float(l_emo.detach().item())

        # 7. Optional baseline pooled rationale decoder loss (B3 ablation only)
        if (
            "rationale_logits" in outputs
            and "rationale_labels" in batch
            and batch["rationale_labels"] is not None
        ):
            rat_logits = outputs["rationale_logits"].float()  # [B, L_r, V]
            rat_labels = batch["rationale_labels"].long()     # [B, L_r]
            rat_mask = batch.get("rationale_mask")            # [B]
            if rat_mask is not None:
                masked_labels = rat_labels.clone()
                masked_labels[rat_mask <= 0.5] = IGNORE_INDEX
            else:
                masked_labels = rat_labels
            if bool((masked_labels != IGNORE_INDEX).any().item()):
                l_rat = F.cross_entropy(
                    rat_logits.reshape(-1, rat_logits.size(-1)),
                    masked_labels.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                )
                total = total + self.lambda_rat * l_rat
                stats["loss_rat"] = float(l_rat.detach().item())

        stats["loss_total"] = float(total.detach().item())
        return total, stats

    def compute_task_group_losses(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        model: nn.Module | None = None,
    ) -> tuple[list[torch.Tensor], dict[str, float]]:
        """Return separate 3-group task losses [L_eval, L_lex, L_pol] for PCGrad (Yu et al., 2020)."""
        device = outputs["prag_logits"].device
        stats: dict[str, float] = {}
        task_losses: list[torch.Tensor] = []

        if "prag_labels" in batch and batch["prag_labels"] is not None:
            prag_logits = outputs["prag_logits"]
            prag_labels = batch["prag_labels"]
            prag_mask = batch.get("prag_mask")
            if prag_mask is None:
                prag_mask = (prag_labels >= 0).float()
            lex_idx = list(LEXICAL_INDICES)
            eval_idx = list(EVAL_INDICES)
            l_lex = self.lex_loss_fn(prag_logits[:, lex_idx], prag_labels[:, lex_idx], prag_mask[:, lex_idx])
            l_eval = self.eval_loss_fn(prag_logits[:, eval_idx], prag_labels[:, eval_idx], prag_mask[:, eval_idx])
            n_total_heads = float(len(lex_idx) + len(eval_idx))
            w_lex = self.lambda_lex if self.lex_loss_type == "asl" else (len(lex_idx) / n_total_heads) * self.lambda_lex
            w_eval = self.lambda_eval if self.eval_loss_type == "asl" else (len(eval_idx) / n_total_heads) * self.lambda_eval
            task_losses.append(w_eval * l_eval)
            task_losses.append(w_lex * l_lex)
            stats["loss_eval"] = float(l_eval.detach().item())
            stats["loss_lex"] = float(l_lex.detach().item())

        if "polarity_logits" in outputs and "polarity_intended" in batch and batch["polarity_intended"] is not None:
            y_pol = batch["polarity_intended"].long()
            if bool((y_pol != IGNORE_INDEX).any().item()):
                l_pol = self._compute_polarity_ce(outputs["polarity_logits"], y_pol, batch.get("prag_labels"))
                task_losses.append(self.lambda_pol * l_pol)
                stats["loss_pol"] = float(l_pol.detach().item())

        if not task_losses:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            task_losses.append(zero)
        stats["loss_total"] = float(sum(t.detach().item() for t in task_losses))
        return task_losses, stats
