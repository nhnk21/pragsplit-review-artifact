"""Unit tests verifying separate Eval-4 vs Polarity input-gradient saliency extractors."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import DebertaV2Config, RobertaConfig

from scripts.run_causal_faithfulness import _extract_input_grad
from src.models.baselines import build_condition_config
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


def _tiny_deberta_cfg() -> DebertaV2Config:
    return DebertaV2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
    )


@pytest.mark.parametrize("bb_name,cfg_fn", [
    ("vinai/phobert-base-v2", _tiny_roberta_cfg),
    ("microsoft/mdeberta-v3-base", _tiny_deberta_cfg),
])
def test_input_grad_eval4_vs_polarity_target_isolation(bb_name: str, cfg_fn) -> None:
    """Verify target_mode='polarity' differentiates strictly w.r.t. polarity_logits and 'eval4' w.r.t. Eval-4."""
    torch.manual_seed(17)
    mcfg, _ = build_condition_config("P6_V2", bb_name)
    model = PragSplitModel(mcfg, backbone_config=cfg_fn()).eval()
    items = [
        {"input_ids": [0, 12, 34, 56, 78, 2], "attention_mask": [1, 1, 1, 1, 1, 1]},
        {"input_ids": [0, 91, 22, 43, 2], "attention_mask": [1, 1, 1, 1, 1]},
    ]
    g_eval = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="eval4")
    g_pol = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="polarity")

    assert len(g_eval) == len(g_pol) == 2
    assert g_eval[0].shape == (6,) and g_pol[0].shape == (6,)
    assert g_eval[1].shape == (5,) and g_pol[1].shape == (5,)
    assert float(g_eval[0].sum()) > 0.0
    assert float(g_pol[0].sum()) > 0.0
    assert not np.allclose(g_eval[0], g_pol[0]), "Eval-4 and Polarity input gradients must be distinct!"

    # Zeroing pol_head weights must zero out polarity input gradients while keeping Eval-4 gradients non-zero
    with torch.no_grad():
        saved_pol_w = model.pol_head.weight.clone()
        model.pol_head.weight.zero_()
    g_pol_zero = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="polarity")
    g_eval_still = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="eval4")
    assert np.allclose(g_pol_zero[0], 0.0, atol=1e-6), "pol_grad must vanish when pol_head.weight is zero!"
    assert float(g_eval_still[0].sum()) > 0.0, "eval4_grad must remain active when pol_head.weight is zero!"

    # Restore pol_head and zero eval_head -> Eval-4 input gradients must vanish while Polarity gradients remain active
    with torch.no_grad():
        model.pol_head.weight.copy_(saved_pol_w)
        model.eval_head.weight.zero_()
    g_eval_zero = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="eval4")
    g_pol_still = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="polarity")
    assert np.allclose(g_eval_zero[0], 0.0, atol=1e-6), "eval4_grad must vanish when eval_head.weight is zero!"
    assert float(g_pol_still[0].sum()) > 0.0, "pol_grad must remain active when eval_head.weight is zero!"


def test_input_grad_rejects_invalid_target_mode() -> None:
    mcfg, _ = build_condition_config("P6_V2", "vinai/phobert-base-v2")
    model = PragSplitModel(mcfg, backbone_config=_tiny_roberta_cfg()).eval()
    items = [{"input_ids": [0, 12, 34, 2], "attention_mask": [1, 1, 1, 1]}]
    with pytest.raises(ValueError, match="Unsupported target_mode"):
        _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="invalid")
