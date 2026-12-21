"""Unit tests for all architectural, gradient-surgery, and cue-supervision control conditions."""
from __future__ import annotations

import pytest
import torch
from transformers import DebertaV2Config, RobertaConfig

from src.models.baselines import build_condition_config
from src.models.losses import PragSplitLoss
from src.models.pragsplit import PragSplitModel


def _tiny_roberta_cfg() -> RobertaConfig:
    return RobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        type_vocab_size=1,
    )


def _synthetic_batch(bs: int = 4, seq_len: int = 12) -> dict[str, torch.Tensor]:
    input_ids = torch.randint(5, 200, (bs, seq_len))
    input_ids[:, 0] = 0
    input_ids[:, -1] = 2
    attention_mask = torch.ones((bs, seq_len), dtype=torch.long)
    cue_valid = attention_mask.clone().float()
    cue_valid[:, 0] = 0.0
    cue_valid[:, -1] = 0.0
    cue_mask = torch.zeros((bs, seq_len), dtype=torch.float32)
    cue_mask[:, 2:5] = 1.0
    cue_has_span = torch.ones((bs,), dtype=torch.float32)
    prag_labels = torch.tensor(
        [
            [1, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
    )[:bs]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "prag_labels": prag_labels,
        "prag_mask": torch.ones_like(prag_labels),
        "polarity_intended": torch.tensor([0, 1, 2, 0], dtype=torch.long)[:bs],
        "cue_token_mask": cue_mask,
        "cue_valid_token_mask": cue_valid,
        "cue_has_span": cue_has_span,
        "rationale_input_ids": torch.randint(5, 200, (bs, 8)),
        "rationale_attention_mask": torch.ones((bs, 8), dtype=torch.long),
        "rationale_labels": torch.randint(5, 200, (bs, 8)),
        "rationale_mask": torch.ones((bs,), dtype=torch.float32),
    }


@pytest.mark.parametrize(
    "cond",
    ["P4_CAP", "P4_PAR", "P4_ADAPTER", "P5_RAND", "P5_RAND_R2", "P5_RAND_R3", "P5_NO_GSCALE", "P5_RAT", "P6_SHUF", "B2_PCGRAD", "P4_PCGRAD"],
)
def test_control_conditions_full_losses_and_gradients(cond: str) -> None:
    mcfg, lcfg = build_condition_config(cond, "vinai/phobert-base-v2")
    model = PragSplitModel(mcfg, backbone_config=_tiny_roberta_cfg())
    loss_fn = PragSplitLoss(
        prag_loss_type=lcfg["prag_loss_type"],
        lex_loss_type=lcfg.get("lex_loss_type"),
        eval_loss_type=lcfg.get("eval_loss_type"),
        lambda_cue=lcfg["lambda_cue"],
        lambda_pol=lcfg["lambda_pol"],
        lambda_rat=lcfg["lambda_rat"],
        pol_eval_nonneg_weight=float(lcfg.get("pol_eval_nonneg_weight", 1.0)),
    )
    batch = _synthetic_batch()
    fwd_kwargs = {}
    if mcfg.use_rationale_decoder:
        fwd_kwargs["rationale_input_ids"] = batch["rationale_input_ids"]
        fwd_kwargs["rationale_attention_mask"] = batch["rationale_attention_mask"]

    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], **fwd_kwargs)
    if lcfg.get("use_pcgrad", False):
        task_losses, stats = loss_fn.compute_task_group_losses(out, batch, model=model)
        assert len(task_losses) == 3, f"PCGrad must produce 3 task losses [eval, lex, pol], got {len(task_losses)}"
        assert stats["loss_eval"] > 0.0 and stats["loss_lex"] > 0.0 and stats["loss_pol"] > 0.0
        loss = sum(task_losses)
    else:
        loss, stats = loss_fn(out, batch, model=model)
        assert stats["loss_pol"] > 0.0, f"{cond} polarity loss must be active"
        if mcfg.use_cue_grounding:
            assert stats.get("loss_cue", 0.0) > 0.0, f"{cond} cue loss must be active"
        if mcfg.use_rationale_decoder:
            assert stats.get("loss_rat", 0.0) > 0.0, f"{cond} rationale loss must be active"

    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())
    assert has_grad, f"{cond} produced zero gradients"


def test_p4_cap_flat_extra_layers_use_backbone_lr() -> None:
    """Verify P4_CAP cloned transformer layers receive backbone_lr, never 5x head_lr."""
    mcfg, _ = build_condition_config("P4_CAP", "vinai/phobert-base-v2")
    model = PragSplitModel(mcfg, backbone_config=_tiny_roberta_cfg())
    groups = model.get_parameter_groups(backbone_lr=5e-5, head_lr=2.5e-4, weight_decay=0.01)
    lr_by_id = {id(p): g["lr"] for g in groups for p in g["params"]}
    extra_params = [p for n, p in model.named_parameters() if n.startswith("flat_extra_layers.")]
    assert len(extra_params) > 0
    for p in extra_params:
        assert lr_by_id[id(p)] == pytest.approx(5e-5), "flat_extra_layers must use backbone_lr!"


def test_p4_par_parallel_branches_and_deberta_v2() -> None:
    """Verify P4_PAR uses exact parallel-branch depth, backbone_lr, and runs cleanly on RoBERTa & DeBERTa-v2."""
    rob_cfg = _tiny_roberta_cfg()
    mcfg_par, _ = build_condition_config("P4_PAR", "vinai/phobert-base-v2")
    mcfg_p5, _ = build_condition_config("P5_V2", "vinai/phobert-base-v2")
    m_par = PragSplitModel(mcfg_par, backbone_config=rob_cfg)
    m_p5 = PragSplitModel(mcfg_p5, backbone_config=rob_cfg)
    assert len(m_par.backbone.encoder.layer) == len(m_p5.backbone.encoder.layer)
    assert len(m_par.lex_layers) == len(m_p5.lex_layers) == 3
    assert len(m_par.eval_layers) == len(m_p5.eval_layers) == 3

    groups = m_par.get_parameter_groups(backbone_lr=5e-5, head_lr=2.5e-4, weight_decay=0.01)
    lr_by_id = {id(p): g["lr"] for g in groups for p in g["params"]}
    for n, p in m_par.named_parameters():
        if n.startswith(("lex_layers.", "eval_layers.")):
            assert lr_by_id[id(p)] == pytest.approx(5e-5), f"{n} must use backbone_lr!"

    deb_cfg = DebertaV2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
    )
    mcfg_deb, _ = build_condition_config("P4_PAR", "microsoft/mdeberta-v3-base")
    m_deb = PragSplitModel(mcfg_deb, backbone_config=deb_cfg)
    batch = _synthetic_batch()
    out = m_deb(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    assert out["prag_logits"].shape == (4, 6)
    assert out["polarity_logits"].shape == (4, 3)
    loss = out["prag_logits"].sum() + out["polarity_logits"].sum()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_deb.lex_layers.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_deb.eval_layers.parameters())


def test_p4_adapter_shared_layers_and_deberta_v2() -> None:
    """Verify P4_ADAPTER keeps all backbone layers shared, zero-inits adapters, and runs on RoBERTa & DeBERTa-v2."""
    rob_cfg = _tiny_roberta_cfg()
    mcfg_adp, _ = build_condition_config("P4_ADAPTER", "vinai/phobert-base-v2")
    m_adp = PragSplitModel(mcfg_adp, backbone_config=rob_cfg)
    assert len(m_adp.backbone.encoder.layer) == rob_cfg.num_hidden_layers
    assert m_adp.lex_layers is None and m_adp.eval_layers is None
    assert len(m_adp.lex_adapters) == 3 and len(m_adp.eval_adapters) == 3

    # Zero-init residual check at step 0
    x = torch.randn(2, 6, rob_cfg.hidden_size)
    assert torch.allclose(m_adp.lex_adapters[0](x), torch.zeros_like(x))
    assert torch.allclose(m_adp.eval_adapters[0](x), torch.zeros_like(x))

    # Differential LR check: shared trunk uses backbone_lr, adapters use head_lr
    groups = m_adp.get_parameter_groups(backbone_lr=5e-5, head_lr=2.5e-4, weight_decay=0.01)
    lr_by_id = {id(p): g["lr"] for g in groups for p in g["params"]}
    for n, p in m_adp.named_parameters():
        if n.startswith(("lex_adapters.", "eval_adapters.")):
            assert lr_by_id[id(p)] == pytest.approx(2.5e-4), f"{n} must use head_lr!"
        elif n.startswith("backbone."):
            assert lr_by_id[id(p)] == pytest.approx(5e-5), f"{n} must use backbone_lr!"

    deb_cfg = DebertaV2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
    )
    mcfg_deb, _ = build_condition_config("P4_ADAPTER", "microsoft/mdeberta-v3-base")
    m_deb = PragSplitModel(mcfg_deb, backbone_config=deb_cfg)
    batch = _synthetic_batch()
    out = m_deb(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    assert out["prag_logits"].shape == (4, 6)
    assert out["polarity_logits"].shape == (4, 3)
    loss = out["prag_logits"].sum() + out["polarity_logits"].sum()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_deb.lex_adapters.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_deb.eval_adapters.parameters())
