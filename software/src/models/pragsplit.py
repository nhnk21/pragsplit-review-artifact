"""PragSplit architecture: Decoupled Lexical-vs-Evaluative Pragmatic Sentiment Model.

Implements the complete 1-factor ablation ladder in a single clean PyTorch module:
- B1: Single-task encoder
- B2: Clean Equal-HPO Flat Multi-Task encoder (clean tokenization, fine 0.01 thresholding)
- B3: B2 + baseline 2-layer 128-d pooled GPT-4o-mini rationale decoder (training-only)
- P4: B2 + M4 (ASL + calibration)
- P5: P4 + M1 (Top-3-layer Functional Fork: Lexical branch vs. Evaluative branch)
- P6: P5 + M2 (Masked human cue_texts token-span supervision -> evidence-weighted cue pooling)
- P7: Full PragSplit (P6 + M3 Non-Circular Surface-vs-Intended Contrast + residual coupling)

ANTI-LEAKAGE GUARANTEE:
- At eval/inference (`model.eval()`), `forward()` accepts ONLY `input_ids` and `attention_mask`.
- Gold `cue_texts`, `surface_polarity`, and `teacher_rationale` are NEVER inference inputs.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModel, PretrainedConfig

from ..constants import (
    EMOTION_LABELS,
    EVAL_INDICES,
    LEXICAL_INDICES,
    POLARITY_LABELS,
    PRAG_HEADS,
)


class _GradScaleFn(torch.autograd.Function):
    """Identity in forward pass; scales gradients by `scale` in backward pass."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output * ctx.scale, None


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return x
    return _GradScaleFn.apply(x, scale)


class TokenAttentionPool(nn.Module):
    """Masked additive attention pooling over token states [B, T, D] -> [B, D]."""

    def __init__(self, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.proj(self.dropout(hidden_states)))
        logits = self.score(h).squeeze(-1).float()  # [B, T]
        mask_bool = attention_mask.to(dtype=torch.bool)
        logits = logits.masked_fill(~mask_bool, -1e4)
        attn = torch.softmax(logits, dim=-1).to(dtype=hidden_states.dtype)  # [B, T]
        pooled = torch.bmm(attn.unsqueeze(1), hidden_states).squeeze(1)  # [B, D]
        return pooled, attn


class BottleneckAdapter(nn.Module):
    """Zero-initialized residual bottleneck adapter (PALs / Houlsby style) for P4_ADAPTER."""

    def __init__(self, hidden_size: int, bottleneck_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, bottleneck_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, hidden_size)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.dropout(self.act(self.down(self.norm(x)))))


class PooledRationaleDecoder(nn.Module):
    """Faithful reproduction of baseline Gen 2 pooled 2-layer 128-d Transformer rationale decoder.

    Used strictly for condition B3 (controlled ablation against PragSplit M2 cue grounding).
    Never invoked at eval/inference time.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 96,
        pad_token_id: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.pad_token_id = pad_token_id

        self.mem_proj = nn.Linear(hidden_size, d_model)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        pooled_rep: torch.Tensor,
        rationale_input_ids: torch.Tensor,
        rationale_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = rationale_input_ids.shape
        if seq_len > self.max_len:
            rationale_input_ids = rationale_input_ids[:, : self.max_len]
            if rationale_attention_mask is not None:
                rationale_attention_mask = rationale_attention_mask[:, : self.max_len]
            seq_len = self.max_len

        memory = self.mem_proj(pooled_rep).unsqueeze(1)  # [B, 1, d_model]
        pos = torch.arange(seq_len, device=rationale_input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        tgt = self.tok_emb(rationale_input_ids) + self.pos_emb(pos)

        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=rationale_input_ids.device, dtype=tgt.dtype),
            diagonal=1,
        )
        if rationale_attention_mask is not None:
            tgt_key_padding_mask = torch.zeros_like(rationale_attention_mask, dtype=tgt.dtype)
            tgt_key_padding_mask = tgt_key_padding_mask.masked_fill(rationale_attention_mask == 0, float("-inf"))
        else:
            tgt_key_padding_mask = None
        dec_out = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.out_proj(dec_out)


@dataclass
class PragSplitConfig:
    """Configuration for PragSplit and all baseline / 1-factor ablation conditions."""

    backbone_name: str = "uitnlp/visobert"
    condition: str = "P7"
    dropout: float = 0.1
    # Module M1: Top-k-layer Functional Fork
    use_functional_fork: bool = True
    fork_layers: int = 2
    use_lexical_mid_mix: bool = True
    use_symmetric_branches: bool = False
    lex_shared_grad_scale: float = 1.0
    eval_shared_grad_scale: float = 1.0
    branch_a_indices: tuple[int, ...] | None = None
    branch_b_indices: tuple[int, ...] | None = None
    # Capacity-matched flat controls (P4_CAP serial; P4_PAR / P4_PAR_ASYM parallel unforked; P4_FLAT_POOL_MID depth-12)
    extra_flat_layers: int = 0
    use_flat_per_head_attn: bool = False
    use_flat_mid_mix: bool = False
    use_parallel_unforked: bool = False
    use_parallel_asym: bool = False
    # Lightweight task-specific branch adapter control (P4_ADAPTER: shared trunk + parallel bottleneck adapters)
    use_branch_adapters: bool = False
    adapter_bottleneck_dim: int = 64
    # Module M2 / M2_v2: Masked extractive human cue_texts grounding
    use_cue_grounding: bool = True
    cue_dropout: float = 0.1
    detach_aux_below_eval_fork: bool = False
    # Module M3 / M3_v2: Non-circular Surface-vs-Intended contrast + residual coupling
    use_surface_contrast: bool = True
    use_residual_coupling: bool = True
    use_gated_residual_m3: bool = False
    contrast_dim: int = 256
    # Heads
    use_polarity_head: bool = True
    use_aux_surface_head: bool = False
    use_emotion_head: bool = False
    single_task_head: str | None = None
    # Baseline B3 pooled rationale decoder (training-only)
    use_rationale_decoder: bool = False
    rationale_d_model: int = 128
    rationale_max_len: int = 96
    # Memory / compute
    gradient_checkpointing: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PragSplitModel(nn.Module):
    """Unified PragSplit / Baseline encoder supporting RoBERTa, XLM-R, ViSoBERT, PhoBERT, and mDeBERTa-v3."""

    def __init__(
        self,
        config: PragSplitConfig,
        backbone_config: PretrainedConfig | None = None,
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

        # Disable unused pooler to avoid unused-parameter issues
        self.hidden_size: int = int(self.hf_config.hidden_size)
        self.model_type: str = str(getattr(self.hf_config, "model_type", "roberta")).lower()
        self.is_deberta_v2: bool = "deberta-v2" in self.model_type or "deberta_v2" in self.model_type
        self.dropout = nn.Dropout(config.dropout)

        # Set up Module M1: Functional Fork of top-k transformer layers
        self.lex_layers: nn.ModuleList | None = None
        self.eval_layers: nn.ModuleList | None = None
        self.shared_num_layers: int = 0
        self.mid_layer_idx: int = 0

        self.flat_extra_layers: nn.ModuleList | None = None
        self.lex_adapters: nn.ModuleList | None = None
        self.eval_adapters: nn.ModuleList | None = None
        if config.use_functional_fork or config.use_parallel_unforked:
            self._init_functional_fork(config.fork_layers)
        elif config.use_branch_adapters:
            all_layers = self._get_encoder_layers()
            total_layers = len(all_layers)
            k = max(1, min(int(config.fork_layers), total_layers - 1))
            self.shared_num_layers = total_layers - k
            self.mid_layer_idx = max(0, self.shared_num_layers - 2)
            self.lex_adapters = nn.ModuleList(
                [BottleneckAdapter(self.hidden_size, config.adapter_bottleneck_dim, config.dropout) for _ in range(k)]
            )
            self.eval_adapters = nn.ModuleList(
                [BottleneckAdapter(self.hidden_size, config.adapter_bottleneck_dim, config.dropout) for _ in range(k)]
            )
        else:
            if config.use_flat_mid_mix:
                all_layers = self._get_encoder_layers()
                total_layers = len(all_layers)
                k = max(1, min(int(config.fork_layers), total_layers - 1))
                self.shared_num_layers = total_layers - k
                self.mid_layer_idx = max(0, self.shared_num_layers - 2)
            if config.extra_flat_layers > 0:
                all_layers = self._get_encoder_layers()
                k = max(1, min(int(config.extra_flat_layers), len(all_layers)))
                self.flat_extra_layers = nn.ModuleList(
                    [copy.deepcopy(all_layers[i]) for i in range(len(all_layers) - k, len(all_layers))]
                )
            if config.gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )

        # Lexical branch heads (idiom, code_switch)
        self.flat_mid_alpha: nn.Parameter | None = None
        self.eval_mid_alpha: nn.Parameter | None = None
        self.eval_head_attn_pools: nn.ModuleList | None = None
        self.eval_head_classifiers: nn.ModuleList | None = None
        self.par_proj_a: nn.Linear | None = None
        self.par_proj_b: nn.Linear | None = None
        self.par_branch_gate: nn.Linear | None = None
        uses_dual_branch = bool(config.use_functional_fork or config.use_branch_adapters)
        if uses_dual_branch:
            self.lex_mid_alpha = nn.Parameter(torch.full((len(LEXICAL_INDICES),), -1.5))
            self.lex_attn_pools = nn.ModuleList(
                [TokenAttentionPool(self.hidden_size, config.dropout) for _ in LEXICAL_INDICES]
            )
            self.lex_classifiers = nn.ModuleList(
                [nn.Linear(self.hidden_size, 1) for _ in LEXICAL_INDICES]
            )
            if config.use_symmetric_branches:
                self.eval_mid_alpha = nn.Parameter(torch.full((len(EVAL_INDICES),), -1.5))
                self.eval_head_attn_pools = nn.ModuleList(
                    [TokenAttentionPool(self.hidden_size, config.dropout) for _ in EVAL_INDICES]
                )
                self.eval_head_classifiers = nn.ModuleList(
                    [nn.Linear(self.hidden_size, 1) for _ in EVAL_INDICES]
                )
            self.eval_attn_pool = TokenAttentionPool(self.hidden_size, config.dropout)
            self.eval_uttr_norm = nn.LayerNorm(self.hidden_size)
        elif config.use_parallel_unforked:
            self.eval_attn_pool = TokenAttentionPool(self.hidden_size, config.dropout)
            self.eval_uttr_norm = nn.LayerNorm(self.hidden_size)
            if config.use_parallel_asym:
                # Broken-symmetry parallel unforked control (P4_PAR_ASYM): distinct random residual
                # projections + learned input-dependent branch gate + matched per-head pooling & H_mid skip.
                self.par_proj_a = nn.Linear(self.hidden_size, self.hidden_size)
                self.par_proj_b = nn.Linear(self.hidden_size, self.hidden_size)
                nn.init.normal_(self.par_proj_a.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.par_proj_a.bias)
                nn.init.normal_(self.par_proj_b.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.par_proj_b.bias)
                self.par_branch_gate = nn.Linear(2 * self.hidden_size, 1)
                if config.use_flat_mid_mix:
                    self.flat_mid_alpha = nn.Parameter(torch.full((len(PRAG_HEADS),), -1.5))
                self.flat_head_attn_pools = nn.ModuleList(
                    [TokenAttentionPool(self.hidden_size, config.dropout) for _ in PRAG_HEADS]
                )
                self.flat_head_classifiers = nn.ModuleList(
                    [nn.Linear(self.hidden_size, 1) for _ in PRAG_HEADS]
                )
            else:
                self.flat_prag_head = nn.Linear(self.hidden_size, len(PRAG_HEADS))
        elif config.use_flat_per_head_attn:
            if config.use_flat_mid_mix:
                self.flat_mid_alpha = nn.Parameter(torch.full((len(PRAG_HEADS),), -1.5))
            self.flat_head_attn_pools = nn.ModuleList(
                [TokenAttentionPool(self.hidden_size, config.dropout) for _ in PRAG_HEADS]
            )
            self.flat_head_classifiers = nn.ModuleList(
                [nn.Linear(self.hidden_size, 1) for _ in PRAG_HEADS]
            )
            self.flat_pol_attn_pool = TokenAttentionPool(self.hidden_size, config.dropout)
            self.flat_pol_norm = nn.LayerNorm(self.hidden_size)
        else:
            self.flat_prag_head = nn.Linear(self.hidden_size, len(PRAG_HEADS))

        # Module M2 / M2_v2: Extractive token-level cue-span scoring & evidence pooling
        if config.use_cue_grounding:
            self.cue_dropout_layer = nn.Dropout(config.cue_dropout)
            self.cue_proj = nn.Linear(self.hidden_size, self.hidden_size // 2)
            self.cue_scorer = nn.Linear(self.hidden_size // 2, 1, bias=False)

        eval_rep_dim = self.hidden_size * 2 if config.use_cue_grounding else self.hidden_size

        # Module M3 / M3_v2: Non-circular Latent Surface-vs-Intended Polarity Contrast + Residual Coupling
        if config.use_surface_contrast and config.use_gated_residual_m3:
            # M3_v2 (PragSplit v2): Preserves P6's exact full-width (2D=1536-d) eval_head & pol_head
            # with zero-initialized gated residual sidecars -> EXACT step-0 identity with P6_v2!
            c_dim = int(config.contrast_dim)
            self.eval_head = nn.Linear(eval_rep_dim, len(EVAL_INDICES))
            self.pol_head = nn.Linear(eval_rep_dim, len(POLARITY_LABELS))

            self.phi_surf = nn.Sequential(
                nn.Linear(eval_rep_dim, c_dim),
                nn.LayerNorm(c_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.phi_int = nn.Sequential(
                nn.Linear(eval_rep_dim, c_dim),
                nn.LayerNorm(c_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.surf_head = nn.Linear(c_dim, len(POLARITY_LABELS))
            self.incongruity_mlp = nn.Sequential(
                nn.Linear(c_dim * 4, c_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(c_dim, c_dim),
                nn.LayerNorm(c_dim),
            )
            self.inc_to_eval = nn.Linear(c_dim + 1, len(EVAL_INDICES))
            self.gate_inc = nn.Parameter(torch.zeros(1))

            if config.use_residual_coupling:
                self.w_cooc = nn.Parameter(torch.zeros(len(EVAL_INDICES), len(EVAL_INDICES)))
                self.register_buffer("cooc_offdiag_mask", 1.0 - torch.eye(len(EVAL_INDICES)))
                self.w_prag_to_pol = nn.Linear(len(EVAL_INDICES) + len(POLARITY_LABELS), len(POLARITY_LABELS))
                self.gate_pol = nn.Parameter(torch.zeros(1))
            else:
                self.w_cooc = None
                self.w_prag_to_pol = None
                self.gate_pol = None
        elif config.use_surface_contrast:
            c_dim = int(config.contrast_dim)
            self.phi_surf = nn.Sequential(
                nn.Linear(eval_rep_dim, c_dim),
                nn.LayerNorm(c_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.phi_int = nn.Sequential(
                nn.Linear(eval_rep_dim, c_dim),
                nn.LayerNorm(c_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.surf_head = nn.Linear(c_dim, len(POLARITY_LABELS))
            self.int0_head = nn.Linear(c_dim, len(POLARITY_LABELS))

            self.incongruity_mlp = nn.Sequential(
                nn.Linear(c_dim * 4, c_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(c_dim, c_dim),
                nn.LayerNorm(c_dim),
            )
            eval_in_dim = eval_rep_dim + c_dim + 1  # [e_rep; z_inc; d_rev]
            self.eval_head = nn.Linear(eval_in_dim, len(EVAL_INDICES))

            if config.use_residual_coupling:
                # 4x4 label co-occurrence refinement (zero diagonal enforced at forward!)
                self.w_cooc = nn.Parameter(torch.empty(len(EVAL_INDICES), len(EVAL_INDICES)))
                nn.init.normal_(self.w_cooc, mean=0.0, std=0.01)
                self.register_buffer("cooc_offdiag_mask", 1.0 - torch.eye(len(EVAL_INDICES)))

                # Evaluative cues + surface polarity -> intended polarity residual adjustment
                self.w_prag_to_pol = nn.Linear(len(EVAL_INDICES) + len(POLARITY_LABELS), len(POLARITY_LABELS))
                nn.init.normal_(self.w_prag_to_pol.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.w_prag_to_pol.bias)
            else:
                self.w_cooc = None
                self.w_prag_to_pol = None
        else:
            if uses_dual_branch and not config.use_symmetric_branches:
                self.eval_head = nn.Linear(eval_rep_dim, len(EVAL_INDICES))
            if config.use_polarity_head:
                self.pol_head = nn.Linear(eval_rep_dim if uses_dual_branch else self.hidden_size, len(POLARITY_LABELS))
            if config.use_aux_surface_head:
                self.aux_surf_head = nn.Linear(eval_rep_dim if uses_dual_branch else self.hidden_size, len(POLARITY_LABELS))

        # Optional emotion head (strictly inside evaluative branch; disabled by default)
        if config.use_emotion_head:
            emo_in = eval_rep_dim if uses_dual_branch else self.hidden_size
            self.emotion_head = nn.Linear(emo_in, len(EMOTION_LABELS))

        # Optional baseline B3 pooled rationale decoder (training-only)
        if config.use_rationale_decoder:
            vocab_size = int(getattr(self.hf_config, "vocab_size", 32000))
            pad_id = int(getattr(self.hf_config, "pad_token_id", 1) or 0)
            self.rationale_decoder = PooledRationaleDecoder(
                hidden_size=self.hidden_size,
                vocab_size=vocab_size,
                d_model=config.rationale_d_model,
                max_len=config.rationale_max_len,
                pad_token_id=pad_id,
            )
        else:
            self.rationale_decoder = None

    def _get_encoder_layers(self) -> nn.ModuleList:
        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            return self.backbone.encoder.layer
        raise ValueError(
            f"Unsupported backbone encoder structure for model_type={self.model_type}: "
            "expected backbone.encoder.layer"
        )

    def _init_functional_fork(self, fork_layers: int) -> None:
        all_layers = self._get_encoder_layers()
        total_layers = len(all_layers)
        k = max(1, min(int(fork_layers), total_layers - 1))
        self.shared_num_layers = total_layers - k
        self.mid_layer_idx = max(0, self.shared_num_layers - 2)

        top_k = [all_layers[i] for i in range(self.shared_num_layers, total_layers)]
        # Clone pretrained top-k layers into two independent specialized branches
        self.lex_layers = nn.ModuleList([copy.deepcopy(layer) for layer in top_k])
        self.eval_layers = nn.ModuleList([copy.deepcopy(layer) for layer in top_k])
        # Trim original encoder layers to shared trunk so no unused orphan layers remain
        self.backbone.encoder.layer = nn.ModuleList(
            [all_layers[i] for i in range(self.shared_num_layers)]
        )

    def get_cooc_matrix(self) -> torch.Tensor | None:
        """Return effective off-diagonal W_cooc matrix (strictly zero diagonal)."""
        if self.config.use_surface_contrast and self.config.use_residual_coupling and self.w_cooc is not None:
            return self.w_cooc * self.cooc_offdiag_mask.to(dtype=self.w_cooc.dtype)
        return None

    def get_parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Differential learning rate groups: pretrained transformer layers vs new heads."""
        no_decay_terms = (
            "bias",
            "LayerNorm.weight",
            "LayerNorm.bias",
            "layer_norm.weight",
            "layer_norm.bias",
            "gate_inc",
            "gate_pol",
            "lex_mid_alpha",
            "eval_mid_alpha",
            "flat_mid_alpha",
        )
        backbone_prefixes = ("backbone.", "lex_layers.", "eval_layers.", "flat_extra_layers.")

        groups: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("backbone", True): [],
            ("backbone", False): [],
            ("head", True): [],
            ("head", False): [],
        }

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_backbone = name.startswith(backbone_prefixes)
            has_decay = not any(nd in name for nd in no_decay_terms)
            groups[("backbone" if is_backbone else "head", has_decay)].append(param)

        param_groups: list[dict[str, Any]] = []
        for (kind, has_decay), params in groups.items():
            if not params:
                continue
            param_groups.append(
                {
                    "params": params,
                    "lr": backbone_lr if kind == "backbone" else head_lr,
                    "weight_decay": weight_decay if has_decay else 0.0,
                }
            )
        return param_groups

    def _run_roberta_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        ext_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.gradient_checkpointing and self.training:
            def _fn(h: torch.Tensor) -> torch.Tensor:
                out = layer(h, attention_mask=ext_mask)
                return out[0] if isinstance(out, tuple) else out
            return checkpoint(_fn, hidden_states, use_reentrant=False)
        out = layer(hidden_states, attention_mask=ext_mask)
        return out[0] if isinstance(out, tuple) else out

    def _run_deberta_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        ext_mask: torch.Tensor,
        relative_pos: torch.Tensor | None,
        rel_embeddings: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.config.gradient_checkpointing and self.training:
            def _fn(h: torch.Tensor) -> torch.Tensor:
                out = layer(
                    h,
                    ext_mask,
                    relative_pos=relative_pos,
                    rel_embeddings=rel_embeddings,
                )
                return out[0] if isinstance(out, tuple) else out
            return checkpoint(_fn, hidden_states, use_reentrant=False)
        out = layer(
            hidden_states,
            ext_mask,
            relative_pos=relative_pos,
            rel_embeddings=rel_embeddings,
        )
        return out[0] if isinstance(out, tuple) else out

    def _encode_forked(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        skip_lexical: bool = False,
        return_detached_eval: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """Run shared trunk (layers 0..L-k-1) then parallel Lexical and Evaluative forks.

        When `return_detached_eval=True` (PragSplit v2 training), also computes `h_eval_aux`
        by running `eval_layers` on `hidden.detach()`, so auxiliary span/surface losses update
        `eval_layers` cleanly while delivering exact 0.0 gradient to shared trunk `0..L-k-1` & `lex_layers`.
        """
        enc = self.backbone.encoder

        if self.is_deberta_v2:
            embedding_output = self.backbone.embeddings(input_ids=input_ids, mask=attention_mask)
            ext_mask = enc.get_attention_mask(attention_mask)
            rel_embeddings = enc.get_rel_embedding()
            relative_pos = enc.get_rel_pos(embedding_output, None, None)

            hidden = embedding_output
            h_mid = hidden
            for i, layer in enumerate(enc.layer):
                output_states = self._run_deberta_layer(
                    layer, hidden, ext_mask, relative_pos, rel_embeddings
                )
                if i == 0 and getattr(enc, "conv", None) is not None:
                    output_states = enc.conv(embedding_output, output_states, attention_mask)
                hidden = output_states
                if i == self.mid_layer_idx:
                    h_mid = hidden

            h_lex: torch.Tensor | None = None
            if not skip_lexical:
                h_lex = grad_scale(hidden, self.config.lex_shared_grad_scale)
                rel_emb_lex = (
                    grad_scale(rel_embeddings, self.config.lex_shared_grad_scale)
                    if rel_embeddings is not None
                    else None
                )
                assert self.lex_layers is not None
                for layer in self.lex_layers:
                    h_lex = self._run_deberta_layer(layer, h_lex, ext_mask, relative_pos, rel_emb_lex)

            h_eval = grad_scale(hidden, self.config.eval_shared_grad_scale)
            rel_emb_eval = (
                grad_scale(rel_embeddings, self.config.eval_shared_grad_scale)
                if rel_embeddings is not None
                else None
            )
            assert self.eval_layers is not None
            for layer in self.eval_layers:
                h_eval = self._run_deberta_layer(layer, h_eval, ext_mask, relative_pos, rel_emb_eval)

            h_eval_aux: torch.Tensor | None = None
            if return_detached_eval:
                h_eval_aux = hidden.detach()
                rel_emb_aux = rel_embeddings.detach() if rel_embeddings is not None else None
                for layer in self.eval_layers:
                    h_eval_aux = self._run_deberta_layer(
                        layer, h_eval_aux, ext_mask, relative_pos, rel_emb_aux
                    )
            return h_mid, h_lex, h_eval, h_eval_aux

        # Standard RoBERTa / XLM-RoBERTa / ViSoBERT / PhoBERT / CamemBERT path
        hidden = self.backbone.embeddings(input_ids=input_ids)
        ext_mask = self.backbone.get_extended_attention_mask(attention_mask, input_ids.size())
        ext_mask = ext_mask.to(dtype=hidden.dtype)

        h_mid = hidden
        for i, layer in enumerate(enc.layer):
            hidden = self._run_roberta_layer(layer, hidden, ext_mask)
            if i == self.mid_layer_idx:
                h_mid = hidden

        h_lex = None
        if not skip_lexical:
            h_lex = grad_scale(hidden, self.config.lex_shared_grad_scale)
            assert self.lex_layers is not None
            for layer in self.lex_layers:
                h_lex = self._run_roberta_layer(layer, h_lex, ext_mask)

        h_eval = grad_scale(hidden, self.config.eval_shared_grad_scale)
        assert self.eval_layers is not None
        for layer in self.eval_layers:
            h_eval = self._run_roberta_layer(layer, h_eval, ext_mask)

        h_eval_aux = None
        if return_detached_eval:
            h_eval_aux = hidden.detach()
            for layer in self.eval_layers:
                h_eval_aux = self._run_roberta_layer(layer, h_eval_aux, ext_mask)

        return h_mid, h_lex, h_eval, h_eval_aux

    def _encode_branch_adapters(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        skip_lexical: bool = False,
        return_detached_eval: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """Run shared 12-layer encoder with parallel lightweight branch adapters on top-k layers.

        When `return_detached_eval=True` (P4_ADAPTER_CUE training), builds `h_eval_aux` from
        `hidden.detach()` and detached per-layer shared-transformer deltas while running
        `self.eval_adapters` live: `h_eval_aux` matches `h_eval` numerically in forward while
        auxiliary cue supervision updates ONLY `eval_adapters` + `cue_proj`/`cue_scorer` with
        exact 0.0 gradient to all shared `backbone.*` layers and all lexical modules.
        """
        enc = self.backbone.encoder
        assert self.lex_adapters is not None and self.eval_adapters is not None

        if self.is_deberta_v2:
            embedding_output = self.backbone.embeddings(input_ids=input_ids, mask=attention_mask)
            ext_mask = enc.get_attention_mask(attention_mask)
            rel_embeddings = enc.get_rel_embedding()
            relative_pos = enc.get_rel_pos(embedding_output, None, None)

            hidden = embedding_output
            h_mid = hidden
            for i in range(self.shared_num_layers):
                output_states = self._run_deberta_layer(
                    enc.layer[i], hidden, ext_mask, relative_pos, rel_embeddings
                )
                if i == 0 and getattr(enc, "conv", None) is not None:
                    output_states = enc.conv(embedding_output, output_states, attention_mask)
                hidden = output_states
                if i == self.mid_layer_idx:
                    h_mid = hidden

            h_lex: torch.Tensor | None = None
            if not skip_lexical:
                h_lex = grad_scale(hidden, self.config.lex_shared_grad_scale)
                rel_emb_lex = (
                    grad_scale(rel_embeddings, self.config.lex_shared_grad_scale)
                    if rel_embeddings is not None
                    else None
                )
                for idx, layer in enumerate(enc.layer[self.shared_num_layers :]):
                    h_lex = self._run_deberta_layer(layer, h_lex, ext_mask, relative_pos, rel_emb_lex)
                    h_lex = h_lex + self.lex_adapters[idx](h_lex)

            h_eval = grad_scale(hidden, self.config.eval_shared_grad_scale)
            h_eval_aux: torch.Tensor | None = hidden.detach() if return_detached_eval else None
            rel_emb_eval = (
                grad_scale(rel_embeddings, self.config.eval_shared_grad_scale)
                if rel_embeddings is not None
                else None
            )
            for idx, layer in enumerate(enc.layer[self.shared_num_layers :]):
                h_in = h_eval
                h_layer = self._run_deberta_layer(layer, h_in, ext_mask, relative_pos, rel_emb_eval)
                h_eval = h_layer + self.eval_adapters[idx](h_layer)
                if h_eval_aux is not None:
                    delta_detached = (h_layer - h_in).detach()
                    h_aux_layer = h_eval_aux + delta_detached
                    h_eval_aux = h_aux_layer + self.eval_adapters[idx](h_aux_layer)

            return h_mid, h_lex, h_eval, h_eval_aux

        # Standard RoBERTa / PhoBERT / ViSoBERT / XLM-R path
        hidden = self.backbone.embeddings(input_ids=input_ids)
        ext_mask = self.backbone.get_extended_attention_mask(attention_mask, input_ids.size())
        ext_mask = ext_mask.to(dtype=hidden.dtype)

        h_mid = hidden
        for i in range(self.shared_num_layers):
            hidden = self._run_roberta_layer(enc.layer[i], hidden, ext_mask)
            if i == self.mid_layer_idx:
                h_mid = hidden

        h_lex = None
        if not skip_lexical:
            h_lex = grad_scale(hidden, self.config.lex_shared_grad_scale)
            for idx, layer in enumerate(enc.layer[self.shared_num_layers :]):
                h_lex = self._run_roberta_layer(layer, h_lex, ext_mask)
                h_lex = h_lex + self.lex_adapters[idx](h_lex)

        h_eval = grad_scale(hidden, self.config.eval_shared_grad_scale)
        h_eval_aux = hidden.detach() if return_detached_eval else None
        for idx, layer in enumerate(enc.layer[self.shared_num_layers :]):
            h_in = h_eval
            h_layer = self._run_roberta_layer(layer, h_in, ext_mask)
            h_eval = h_layer + self.eval_adapters[idx](h_layer)
            if h_eval_aux is not None:
                delta_detached = (h_layer - h_in).detach()
                h_aux_layer = h_eval_aux + delta_detached
                h_eval_aux = h_aux_layer + self.eval_adapters[idx](h_aux_layer)

        return h_mid, h_lex, h_eval, h_eval_aux

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        rationale_input_ids: torch.Tensor | None = None,
        rationale_attention_mask: torch.Tensor | None = None,
        literal_anchor_only: bool = False,
        c_eval_mode: str = "normal",
        c_eval_perm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass strictly from tokenized raw text (`input_ids`, `attention_mask`).

        Gold `cue_texts` spans and `surface_polarity` are NEVER accepted as inputs.
        `rationale_input_ids` and `literal_anchor_only` are strictly forbidden in eval mode.
        """
        if not self.training and (rationale_input_ids is not None or literal_anchor_only):
            raise ValueError(
                "ZERO-LEAKAGE VIOLATION: training-only kwargs cannot be passed during eval/inference!"
            )

        outputs: dict[str, torch.Tensor] = {}

        if self.config.use_parallel_unforked:
            # Parallel-branch unforked capacity control (P4_PAR / P4_PAR_ASYM): identical top-k
            # parallel branches to +Fork, fused into one shared representation for all heads.
            h_mid, h_a, h_b, _ = self._encode_forked(
                input_ids, attention_mask, skip_lexical=False, return_detached_eval=False
            )
            assert h_a is not None
            if self.config.use_parallel_asym:
                assert self.par_proj_a is not None and self.par_proj_b is not None and self.par_branch_gate is not None
                h_a_asym = h_a + self.dropout(self.par_proj_a(h_a))
                h_b_asym = h_b + self.dropout(self.par_proj_b(h_b))
                gate = torch.sigmoid(self.par_branch_gate(torch.cat([h_a_asym, h_b_asym], dim=-1)))
                seq_states = gate * h_a_asym + (1.0 - gate) * h_b_asym
                p_list = []
                for idx in range(len(PRAG_HEADS)):
                    if self.config.use_flat_mid_mix and self.flat_mid_alpha is not None:
                        alpha_m = torch.sigmoid(self.flat_mid_alpha[idx])
                        h_j = alpha_m * h_mid + (1.0 - alpha_m) * seq_states
                    else:
                        h_j = seq_states
                    u_j, _ = self.flat_head_attn_pools[idx](h_j, attention_mask)
                    p_list.append(self.flat_head_classifiers[idx](self.dropout(u_j)))
                outputs["prag_logits"] = torch.cat(p_list, dim=-1)
                par_pool, par_pool_attn = self.eval_attn_pool(seq_states, attention_mask)
                outputs["eval_pool_attn"] = par_pool_attn
                h_cls = self.dropout(self.eval_uttr_norm(seq_states[:, 0, :] + par_pool))
            else:
                seq_states = 0.5 * (h_a + h_b)
                par_pool, par_pool_attn = self.eval_attn_pool(seq_states, attention_mask)
                outputs["eval_pool_attn"] = par_pool_attn
                h_cls = self.dropout(self.eval_uttr_norm(seq_states[:, 0, :] + par_pool))
                outputs["prag_logits"] = self.flat_prag_head(h_cls)
            if self.config.use_polarity_head:
                outputs["polarity_logits"] = self.pol_head(h_cls)
            if self.config.use_aux_surface_head:
                outputs["surface_logits"] = self.aux_surf_head(h_cls)
            if self.config.use_emotion_head:
                outputs["emotion_logits"] = self.emotion_head(h_cls)
            return outputs

        if not (self.config.use_functional_fork or self.config.use_branch_adapters):
            enc_out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=bool(self.config.use_flat_mid_mix),
                return_dict=True,
            )
            seq_states = enc_out.last_hidden_state  # [B, T, D]
            h_mid_flat = enc_out.hidden_states[self.mid_layer_idx + 1] if self.config.use_flat_mid_mix else None
            if self.flat_extra_layers is not None:
                ext_mask = self.backbone.get_extended_attention_mask(attention_mask, input_ids.size()).to(dtype=seq_states.dtype)
                for layer in self.flat_extra_layers:
                    seq_states = self._run_roberta_layer(layer, seq_states, ext_mask)
            h_cls = self.dropout(seq_states[:, 0, :])

            if literal_anchor_only and self.config.use_aux_surface_head:
                outputs["surface_logits"] = self.aux_surf_head(h_cls)
                return outputs

            if self.config.use_flat_per_head_attn:
                p_list = []
                for idx in range(len(PRAG_HEADS)):
                    if self.config.use_flat_mid_mix and h_mid_flat is not None and self.flat_mid_alpha is not None:
                        alpha_m = torch.sigmoid(self.flat_mid_alpha[idx])
                        h_j = alpha_m * h_mid_flat + (1.0 - alpha_m) * seq_states
                    else:
                        h_j = seq_states
                    u_j, _ = self.flat_head_attn_pools[idx](h_j, attention_mask)
                    p_list.append(self.flat_head_classifiers[idx](self.dropout(u_j)))
                outputs["prag_logits"] = torch.cat(p_list, dim=-1)
                pol_pool, _ = self.flat_pol_attn_pool(seq_states, attention_mask)
                h_pol = self.dropout(self.flat_pol_norm(seq_states[:, 0, :] + pol_pool))
            else:
                outputs["prag_logits"] = self.flat_prag_head(h_cls)
                h_pol = h_cls
            if self.config.use_polarity_head:
                outputs["polarity_logits"] = self.pol_head(h_pol)
            if self.config.use_aux_surface_head:
                outputs["surface_logits"] = self.aux_surf_head(h_cls)
            if self.config.use_emotion_head:
                outputs["emotion_logits"] = self.emotion_head(h_cls)
            if (
                self.training
                and self.rationale_decoder is not None
                and rationale_input_ids is not None
            ):
                outputs["rationale_logits"] = self.rationale_decoder(
                    h_cls, rationale_input_ids, rationale_attention_mask
                )
            return outputs

        # --- Forked PragSplit Path (P5..P7 / P5_v2..P7_v2) ---
        if literal_anchor_only and self.config.use_surface_contrast:
            # Locked trunk-gradient rule: aux_literal flows strictly through
            # h_surf -> Evaluative Branch (L-k..L-1) -> shared trunk (0..L-k-1).
            # Lexical Branch and h_int are completely untouched!
            _, _, h_eval, _ = self._encode_forked(input_ids, attention_mask, skip_lexical=True)
            eval_pool, _ = self.eval_attn_pool(h_eval, attention_mask)
            h_cls = self.eval_uttr_norm(h_eval[:, 0, :] + eval_pool)
            if self.config.use_cue_grounding:
                cue_hidden = torch.tanh(self.cue_proj(self.cue_dropout_layer(h_eval)))
                cue_logits = self.cue_scorer(cue_hidden).squeeze(-1)
                mask_bool = attention_mask.to(dtype=torch.bool)
                masked_cue_logits = cue_logits.float().masked_fill(~mask_bool, -1e4)
                cue_attn = torch.softmax(masked_cue_logits, dim=-1).to(dtype=h_eval.dtype)
                c_eval = torch.bmm(cue_attn.unsqueeze(1), h_eval).squeeze(1)
                e_rep = torch.cat([h_cls, c_eval], dim=-1)
            else:
                e_rep = h_cls
            h_surf = self.phi_surf(e_rep)
            outputs["surface_logits"] = self.surf_head(h_surf)
            return outputs

        want_detached_aux = bool(
            self.training
            and self.config.detach_aux_below_eval_fork
            and (self.config.use_cue_grounding or self.config.use_surface_contrast)
        )
        if self.config.use_branch_adapters:
            h_mid, h_lex, h_eval, h_eval_aux = self._encode_branch_adapters(
                input_ids, attention_mask, skip_lexical=False, return_detached_eval=want_detached_aux
            )
        else:
            h_mid, h_lex, h_eval, h_eval_aux = self._encode_forked(
                input_ids, attention_mask, skip_lexical=False, return_detached_eval=want_detached_aux
            )

        # Branch A: Lexical-Form Heads (`idiom`, `code_switch`)
        lex_logits_list: list[torch.Tensor] = []
        lex_attns: list[torch.Tensor] = []
        for idx in range(len(LEXICAL_INDICES)):
            if self.config.use_lexical_mid_mix:
                alpha_m = torch.sigmoid(self.lex_mid_alpha[idx])
                h_j = alpha_m * h_mid + (1.0 - alpha_m) * h_lex
            else:
                h_j = h_lex
            u_j, attn_j = self.lex_attn_pools[idx](h_j, attention_mask)
            lex_attns.append(attn_j)
            lex_logits_list.append(self.lex_classifiers[idx](self.dropout(u_j)))
        lex_logits = torch.cat(lex_logits_list, dim=-1)  # [B, 2]
        outputs["lex_attn"] = torch.stack(lex_attns, dim=1)  # [B, 2, T]

        # Branch B: Evaluative & Affective Utterance Representation
        eval_pool, eval_pool_attn = self.eval_attn_pool(h_eval, attention_mask)
        outputs["eval_pool_attn"] = eval_pool_attn
        h_cls = self.eval_uttr_norm(h_eval[:, 0, :] + eval_pool)

        # Module M2 / M2_v2: Extractive Human Cue-Span Grounding -> Evidence-Weighted Cue Vector
        e_rep_aux: torch.Tensor | None = None
        if self.config.use_cue_grounding:
            cue_hidden = torch.tanh(self.cue_proj(self.cue_dropout_layer(h_eval)))
            cue_logits = self.cue_scorer(cue_hidden).squeeze(-1)  # [B, T]
            mask_bool = attention_mask.to(dtype=torch.bool)
            masked_cue_logits = cue_logits.float().masked_fill(~mask_bool, -1e4)
            cue_attn = torch.softmax(masked_cue_logits, dim=-1).to(dtype=h_eval.dtype)  # [B, T]
            c_eval = torch.bmm(cue_attn.unsqueeze(1), h_eval).squeeze(1)  # [B, D]
            if c_eval_mode == "zero":
                c_eval = torch.zeros_like(c_eval)
            elif c_eval_mode == "permute" and c_eval_perm is not None:
                c_eval = c_eval[c_eval_perm]
            e_rep = torch.cat([h_cls, c_eval], dim=-1)  # [B, 2D]
            outputs["cue_logits"] = cue_logits
            outputs["cue_attn"] = cue_attn

            if h_eval_aux is not None:
                # Detached below eval_layers: cue_loss updates eval_layers + cue_proj/scorer with EXACT 0 grad to shared trunk & lex!
                cue_hidden_aux = torch.tanh(self.cue_proj(self.cue_dropout_layer(h_eval_aux)))
                cue_logits_aux = self.cue_scorer(cue_hidden_aux).squeeze(-1)
                outputs["cue_logits_aux"] = cue_logits_aux
                masked_cue_aux = cue_logits_aux.float().masked_fill(~mask_bool, -1e4)
                cue_attn_aux = torch.softmax(masked_cue_aux, dim=-1).to(dtype=h_eval_aux.dtype)
                c_eval_aux = torch.bmm(cue_attn_aux.unsqueeze(1), h_eval_aux).squeeze(1)
                eval_pool_aux, _ = self.eval_attn_pool(h_eval_aux, attention_mask)
                h_cls_aux = self.eval_uttr_norm(h_eval_aux[:, 0, :] + eval_pool_aux)
                e_rep_aux = torch.cat([h_cls_aux, c_eval_aux], dim=-1)
        else:
            e_rep = h_cls
            if h_eval_aux is not None:
                eval_pool_aux, _ = self.eval_attn_pool(h_eval_aux, attention_mask)
                e_rep_aux = self.eval_uttr_norm(h_eval_aux[:, 0, :] + eval_pool_aux)

        # Module M3 / M3_v2: Latent Surface-vs-Intended Polarity Contrast + Residual Coupling
        if self.config.use_surface_contrast and self.config.use_gated_residual_m3:
            # M3_v2: Full-width P6 base heads + zero-init gated residual sidecars (exact step-0 identity with P6_v2!)
            e_drop = self.dropout(e_rep)
            eval_logits_base = self.eval_head(e_drop)      # [B, 4]
            pol_logits_base = self.pol_head(e_drop)        # [B, 3]

            h_surf = self.phi_surf(e_rep)
            h_int_side = self.phi_int(e_rep)
            surface_logits = self.surf_head(h_surf)        # [B, 3]
            if e_rep_aux is not None:
                outputs["surface_logits_aux"] = self.surf_head(self.phi_surf(e_rep_aux))

            inc_feats = torch.cat(
                [h_surf, h_int_side, torch.abs(h_surf - h_int_side), h_surf * h_int_side],
                dim=-1,
            )
            z_inc = self.incongruity_mlp(inc_feats)
            p_surf = torch.softmax(surface_logits.float(), dim=-1)
            p_int_base = torch.softmax(pol_logits_base.float(), dim=-1)
            d_rev = (1.0 - torch.sum(p_surf * p_int_base, dim=-1, keepdim=True)).to(dtype=e_rep.dtype)

            inc_delta = self.inc_to_eval(torch.cat([z_inc, d_rev], dim=-1))
            eval_logits_0 = eval_logits_base + torch.tanh(self.gate_inc) * inc_delta

            if (
                self.config.use_residual_coupling
                and self.w_cooc is not None
                and self.w_prag_to_pol is not None
                and self.gate_pol is not None
            ):
                w_eff = self.get_cooc_matrix()
                assert w_eff is not None
                eval_logits = eval_logits_0 + F.linear(torch.sigmoid(eval_logits_0), w_eff)
                prag_pol_in = torch.cat(
                    [torch.sigmoid(eval_logits), torch.softmax(surface_logits, dim=-1)],
                    dim=-1,
                )
                polarity_logits = pol_logits_base + torch.tanh(self.gate_pol) * self.w_prag_to_pol(prag_pol_in)
            else:
                eval_logits = eval_logits_0
                polarity_logits = pol_logits_base

            outputs["surface_logits"] = surface_logits
            outputs["polarity_logits_0"] = pol_logits_base
            outputs["polarity_logits"] = polarity_logits
            outputs["polarity_divergence"] = d_rev.squeeze(-1)
        elif self.config.use_surface_contrast:
            h_surf = self.phi_surf(e_rep)
            h_int0 = self.phi_int(e_rep)
            surface_logits = self.surf_head(h_surf)        # [B, 3]
            polarity_logits_0 = self.int0_head(h_int0)     # [B, 3]

            # Explicit incongruity representation + scalar reversal divergence
            inc_feats = torch.cat(
                [h_surf, h_int0, torch.abs(h_surf - h_int0), h_surf * h_int0],
                dim=-1,
            )
            z_inc = self.incongruity_mlp(inc_feats)
            p_surf = torch.softmax(surface_logits.float(), dim=-1)
            p_int0 = torch.softmax(polarity_logits_0.float(), dim=-1)
            d_rev = (1.0 - torch.sum(p_surf * p_int0, dim=-1, keepdim=True)).to(dtype=e_rep.dtype)

            eval_in = torch.cat([self.dropout(e_rep), z_inc, d_rev], dim=-1)
            eval_logits_0 = self.eval_head(eval_in)  # [B, 4]

            if self.config.use_residual_coupling and self.w_cooc is not None and self.w_prag_to_pol is not None:
                w_eff = self.get_cooc_matrix()
                assert w_eff is not None
                eval_probs_0 = torch.sigmoid(eval_logits_0)
                eval_logits = eval_logits_0 + F.linear(eval_probs_0, w_eff)

                prag_pol_in = torch.cat(
                    [torch.sigmoid(eval_logits), torch.softmax(surface_logits, dim=-1)],
                    dim=-1,
                )
                polarity_logits = polarity_logits_0 + self.w_prag_to_pol(prag_pol_in)
            else:
                eval_logits = eval_logits_0
                polarity_logits = polarity_logits_0

            outputs["surface_logits"] = surface_logits
            outputs["polarity_logits_0"] = polarity_logits_0
            outputs["polarity_logits"] = polarity_logits
            outputs["polarity_divergence"] = d_rev.squeeze(-1)
        else:
            if self.config.use_symmetric_branches:
                assert self.eval_head_attn_pools is not None and self.eval_head_classifiers is not None
                eval_logits_list: list[torch.Tensor] = []
                for idx in range(len(EVAL_INDICES)):
                    if self.config.use_lexical_mid_mix and self.eval_mid_alpha is not None:
                        alpha_e = torch.sigmoid(self.eval_mid_alpha[idx])
                        h_ej = alpha_e * h_mid + (1.0 - alpha_e) * h_eval
                    else:
                        h_ej = h_eval
                    u_ej, _ = self.eval_head_attn_pools[idx](h_ej, attention_mask)
                    eval_logits_list.append(self.eval_head_classifiers[idx](self.dropout(u_ej)))
                eval_logits = torch.cat(eval_logits_list, dim=-1)
            else:
                eval_logits = self.eval_head(self.dropout(e_rep))
            if self.config.use_polarity_head:
                outputs["polarity_logits"] = self.pol_head(self.dropout(e_rep))

        # Reassemble full 6-head pragmatic logits in canonical PRAG_HEADS order
        prag_logits = torch.empty(
            (input_ids.size(0), len(PRAG_HEADS)),
            device=input_ids.device,
            dtype=eval_logits.dtype,
        )
        ba_indices = self.config.branch_a_indices if self.config.branch_a_indices is not None else LEXICAL_INDICES
        bb_indices = self.config.branch_b_indices if self.config.branch_b_indices is not None else EVAL_INDICES
        for j, canonical_idx in enumerate(ba_indices):
            prag_logits[:, canonical_idx] = lex_logits[:, j]
        for j, canonical_idx in enumerate(bb_indices):
            prag_logits[:, canonical_idx] = eval_logits[:, j]
        outputs["prag_logits"] = prag_logits

        if self.config.use_emotion_head:
            outputs["emotion_logits"] = self.emotion_head(self.dropout(e_rep))
        if (
            self.training
            and self.rationale_decoder is not None
            and rationale_input_ids is not None
        ):
            outputs["rationale_logits"] = self.rationale_decoder(
                self.dropout(h_cls), rationale_input_ids, rationale_attention_mask
            )

        return outputs
