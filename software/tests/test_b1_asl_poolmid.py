"""Unit tests for matched single-task lexical specialist condition B1_ASL_POOLMID."""
from __future__ import annotations

from pathlib import Path
import yaml
import pytest
import torch
from transformers import DebertaV2Config, RobertaConfig

from src.constants import PRAG_HEADS
from src.models.baselines import build_condition_config
from src.models.losses import PragSplitLoss
from src.models.pragsplit import PragSplitModel


def _tiny_roberta():
    return RobertaConfig(
        vocab_size=128, hidden_size=32, num_hidden_layers=6,
        num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
    )


def _tiny_deberta():
    return DebertaV2Config(
        vocab_size=128, hidden_size=32, num_hidden_layers=6,
        num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
        relative_attention=True, pos_att_type="p2c|c2p", position_buckets=16,
    )


def test_b1_asl_poolmid_yaml_schema():
    p = Path("configs/conditions/b1_asl_poolmid.yaml")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert set(data.keys()) <= {"condition", "description", "overrides"}
    assert data["condition"] == "B1_ASL_POOLMID"
    ov = data["overrides"]
    assert ov["use_flat_per_head_attn"] is True
    assert ov["use_flat_mid_mix"] is True
    assert ov["prag_loss_type"] == "asl"
    assert ov["use_temperature_scaling"] is True


@pytest.mark.parametrize("head", ["idiom", "code_switch"])
@pytest.mark.parametrize("bb,cfg_fn", [
    ("vinai/phobert-base-v2", _tiny_roberta),
    ("microsoft/mdeberta-v3-base", _tiny_deberta),
])
def test_b1_asl_poolmid_single_head_isolation_and_grad(head, bb, cfg_fn):
    mcfg, lcfg = build_condition_config("B1_ASL_POOLMID", bb, single_task_head=head)
    assert mcfg.use_functional_fork is False
    assert mcfg.use_flat_per_head_attn is True
    assert mcfg.use_flat_mid_mix is True
    assert mcfg.use_polarity_head is False
    assert lcfg["prag_loss_type"] == "asl"
    assert lcfg["use_temperature_scaling"] is True

    model = PragSplitModel(mcfg, backbone_config=cfg_fn())
    loss_fn = PragSplitLoss(
        prag_loss_type=lcfg["prag_loss_type"],
        asl_gamma_neg=lcfg["asl_gamma_neg"],
        asl_clip=lcfg["asl_clip"],
        lambda_pol=0.0,
        active_prag_indices=(PRAG_HEADS.index(head),),
    )

    ids = torch.randint(4, 100, (3, 12))
    mask = torch.ones_like(ids)
    y_prag = torch.zeros(3, len(PRAG_HEADS))
    y_prag[0, PRAG_HEADS.index(head)] = 1.0
    prag_mask = torch.ones_like(y_prag)

    out = model(input_ids=ids, attention_mask=mask)
    assert "polarity_logits" not in out
    total_loss, _ = loss_fn(out, {"prag_labels": y_prag, "prag_mask": prag_mask})
    total_loss.backward()

    active_idx = PRAG_HEADS.index(head)
    assert model.flat_mid_alpha.grad is not None
    assert model.flat_mid_alpha.grad[active_idx].abs().item() > 0.0
    for j in range(len(PRAG_HEADS)):
        g_norm = model.flat_head_classifiers[j].weight.grad.abs().sum().item() if model.flat_head_classifiers[j].weight.grad is not None else 0.0
        if j == active_idx:
            assert g_norm > 0.0
        else:
            assert g_norm == 0.0
