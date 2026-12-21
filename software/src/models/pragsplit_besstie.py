"""PragSplit-BESSTIE: No-Cue Task-Fork (Sentiment vs. Sarcasm) + ASL + Zero-Init Coupling + Anti-Shortcut Weighting.

Strictly adheres to the experimental protocol (README.md) (Tier 3A English cross-dialect & cross-domain benchmark):
- NEVER claims to test M2 cue-span grounding or lexical-vs-evaluative bifurcation.
- Supports both `B2_BESSTIE` (flat multi-task baseline) and `PRAGSPLIT_BESSTIE` (task-forked + ASL +
  zero-init residual coupling + training-only w_sarc_pos anti-shortcut weighting).
- Zero inference-time leakage: forward(input_ids, attention_mask) accepts raw tokenized text only.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModel

from .losses import AsymmetricLoss
from .pragsplit import TokenAttentionPool, grad_scale


@dataclass
class BesstieModelConfig:
    backbone_name: str = "microsoft/mdeberta-v3-base"
    condition: str = "PRAGSPLIT_BESSTIE"  # "B2_BESSTIE" or "PRAGSPLIT_BESSTIE"
    use_task_fork: bool = True
    fork_layers: int = 3
    sarc_shared_grad_scale: float = 0.5
    use_residual_coupling: bool = True
    dropout: float = 0.1
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PragSplitBesstieModel(nn.Module):
    """Multi-task Sentiment + Sarcasm encoder for BESSTIE (English AU/IN/UK × Google/Reddit)."""

    def __init__(
        self,
        config: BesstieModelConfig,
        *,
        backbone_config: Any | None = None,
        pretrained_backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if pretrained_backbone is not None:
            self.backbone = pretrained_backbone
            self.hf_config = pretrained_backbone.config
        elif backbone_config is not None:
            self.hf_config = backbone_config
            self.backbone = AutoModel.from_config(backbone_config)
        else:
            self.hf_config = AutoConfig.from_pretrained(config.backbone_name)
            self.backbone = AutoModel.from_pretrained(config.backbone_name, config=self.hf_config)

        self.hidden_size: int = int(self.hf_config.hidden_size)
        self.model_type: str = str(getattr(self.hf_config, "model_type", "deberta-v2")).lower()
        self.is_deberta_v2: bool = "deberta-v2" in self.model_type or "deberta_v2" in self.model_type
        self.dropout = nn.Dropout(config.dropout)

        self.sent_layers: nn.ModuleList | None = None
        self.sarc_layers: nn.ModuleList | None = None
        self.shared_num_layers: int = 0

        if config.use_task_fork:
            all_layers = self.backbone.encoder.layer
            total = len(all_layers)
            k = max(1, min(int(config.fork_layers), total - 1))
            self.shared_num_layers = total - k
            top_k = [all_layers[i] for i in range(self.shared_num_layers, total)]
            self.sent_layers = nn.ModuleList([copy.deepcopy(layer) for layer in top_k])
            self.sarc_layers = nn.ModuleList([copy.deepcopy(layer) for layer in top_k])
            self.backbone.encoder.layer = nn.ModuleList([all_layers[i] for i in range(self.shared_num_layers)])
            self.sent_pool = TokenAttentionPool(self.hidden_size, config.dropout)
            self.sarc_pool = TokenAttentionPool(self.hidden_size, config.dropout)
        elif config.gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.sarc_head = nn.Linear(self.hidden_size, 1)
        self.sent_head = nn.Linear(self.hidden_size, 2)

        if config.use_residual_coupling:
            self.sarc_to_sent = nn.Linear(3, 2)  # [sigmoid(z_sarc), z_sent_base(2)] -> delta(2)
            self.gate_sent = nn.Parameter(torch.zeros(1))
        else:
            self.sarc_to_sent = None
            self.gate_sent = None

    def get_parameter_groups(self, backbone_lr: float, head_lr: float, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias", "gate_sent")
        bb_pref = ("backbone.", "sent_layers.", "sarc_layers.")
        groups: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("backbone", True): [], ("backbone", False): [], ("head", True): [], ("head", False): []
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            kind = "backbone" if name.startswith(bb_pref) else "head"
            decay = not any(nd in name for nd in no_decay)
            groups[(kind, decay)].append(p)
        return [
            {"params": ps, "lr": backbone_lr if k == "backbone" else head_lr, "weight_decay": weight_decay if d else 0.0}
            for (k, d), ps in groups.items() if ps
        ]

    def _run_layer(self, layer: nn.Module, h: torch.Tensor, ext_mask: torch.Tensor, rel_pos=None, rel_emb=None) -> torch.Tensor:
        if self.is_deberta_v2:
            if self.config.gradient_checkpointing and self.training:
                def _fn(x: torch.Tensor) -> torch.Tensor:
                    o = layer(x, ext_mask, relative_pos=rel_pos, rel_embeddings=rel_emb)
                    return o[0] if isinstance(o, tuple) else o
                return checkpoint(_fn, h, use_reentrant=False)
            o = layer(h, ext_mask, relative_pos=rel_pos, rel_embeddings=rel_emb)
            return o[0] if isinstance(o, tuple) else o
        if self.config.gradient_checkpointing and self.training:
            def _fn(x: torch.Tensor) -> torch.Tensor:
                o = layer(x, attention_mask=ext_mask)
                return o[0] if isinstance(o, tuple) else o
            return checkpoint(_fn, h, use_reentrant=False)
        o = layer(h, attention_mask=ext_mask)
        return o[0] if isinstance(o, tuple) else o

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        if not self.config.use_task_fork:
            h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            cls = self.dropout(h[:, 0, :])
            z_sarc = self.sarc_head(cls).squeeze(-1)
            z_sent = self.sent_head(cls)
            return {"sarcasm_logits": z_sarc, "sentiment_logits": z_sent}

        enc = self.backbone.encoder
        if self.is_deberta_v2:
            emb = self.backbone.embeddings(input_ids=input_ids, mask=attention_mask)
            ext_mask = enc.get_attention_mask(attention_mask)
            rel_emb = enc.get_rel_embedding()
            rel_pos = enc.get_rel_pos(emb, None, None)
            h = emb
            for i, layer in enumerate(enc.layer):
                out = self._run_layer(layer, h, ext_mask, rel_pos, rel_emb)
                if i == 0 and getattr(enc, "conv", None) is not None:
                    out = enc.conv(emb, out, attention_mask)
                h = out
            h_sent = h
            for layer in self.sent_layers:
                h_sent = self._run_layer(layer, h_sent, ext_mask, rel_pos, rel_emb)
            h_sarc = grad_scale(h, self.config.sarc_shared_grad_scale)
            rel_sarc = grad_scale(rel_emb, self.config.sarc_shared_grad_scale) if rel_emb is not None else None
            for layer in self.sarc_layers:
                h_sarc = self._run_layer(layer, h_sarc, ext_mask, rel_pos, rel_sarc)
        else:
            h = self.backbone.embeddings(input_ids=input_ids)
            ext_mask = self.backbone.get_extended_attention_mask(attention_mask, input_ids.size()).to(dtype=h.dtype)
            for layer in enc.layer:
                h = self._run_layer(layer, h, ext_mask)
            h_sent = h
            for layer in self.sent_layers:
                h_sent = self._run_layer(layer, h_sent, ext_mask)
            h_sarc = grad_scale(h, self.config.sarc_shared_grad_scale)
            for layer in self.sarc_layers:
                h_sarc = self._run_layer(layer, h_sarc, ext_mask)

        rep_sent = self.dropout(0.5 * (h_sent[:, 0, :] + self.sent_pool(h_sent, attention_mask)[0]))
        rep_sarc = self.dropout(0.5 * (h_sarc[:, 0, :] + self.sarc_pool(h_sarc, attention_mask)[0]))

        z_sarc = self.sarc_head(rep_sarc).squeeze(-1)
        z_sent_base = self.sent_head(rep_sent)
        z_sent = z_sent_base
        if self.config.use_residual_coupling and self.sarc_to_sent is not None and self.gate_sent is not None:
            coup_in = torch.cat([torch.sigmoid(z_sarc).unsqueeze(-1), z_sent_base], dim=-1)
            z_sent = z_sent_base + torch.tanh(self.gate_sent) * self.sarc_to_sent(coup_in)

        return {"sarcasm_logits": z_sarc, "sentiment_logits": z_sent}


class PragSplitBesstieLoss(nn.Module):
    """Joint Sarcasm (ASL or sqrt_bce) + Anti-Shortcut Weighted Sentiment CE."""

    def __init__(
        self,
        *,
        sarc_loss_type: str = "asl",
        asl_gamma_neg: float = 3.0,
        asl_clip: float = 0.05,
        sarc_pos_weight: float = 2.45,
        w_sarc_pos: float = 2.0,
        lambda_sent: float = 1.0,
    ) -> None:
        super().__init__()
        self.sarc_loss_type = sarc_loss_type
        self.asl = AsymmetricLoss(gamma_pos=0.0, gamma_neg=asl_gamma_neg, clip=asl_clip)
        self.register_buffer("sarc_pw", torch.tensor([sarc_pos_weight], dtype=torch.float32))
        self.w_sarc_pos = float(w_sarc_pos)
        self.lambda_sent = float(lambda_sent)

    def forward(self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        z_sarc = out["sarcasm_logits"]
        z_sent = out["sentiment_logits"]
        y_sarc = batch["sarcasm"].to(device=z_sarc.device, dtype=torch.float32)
        y_sent = batch["sentiment"].to(device=z_sent.device, dtype=torch.long)

        if self.sarc_loss_type == "asl":
            l_sarc = self.asl(z_sarc.unsqueeze(-1), y_sarc.unsqueeze(-1))
        else:
            l_sarc = F.binary_cross_entropy_with_logits(
                z_sarc, y_sarc, pos_weight=self.sarc_pw.to(device=z_sarc.device, dtype=z_sarc.dtype)
            )

        ce = F.cross_entropy(z_sent, y_sent, reduction="none")
        if self.w_sarc_pos != 1.0:
            weights = torch.ones_like(ce)
            sarc_pos = (y_sarc > 0.5) & (y_sent == 1)
            weights = torch.where(sarc_pos, torch.full_like(weights, self.w_sarc_pos), weights)
            l_sent = (ce * weights).sum() / weights.sum().clamp_min(1.0)
        else:
            l_sent = ce.mean()

        total = l_sarc + self.lambda_sent * l_sent
        return total, {
            "loss_sarc": float(l_sarc.detach().item()),
            "loss_sent": float(l_sent.detach().item()),
            "loss_total": float(total.detach().item()),
        }
