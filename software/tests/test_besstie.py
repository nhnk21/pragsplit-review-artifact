"""CPU unit tests for PragSplit-BESSTIE model, loss, zero-init coupling, and sealed_test firewall."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from transformers import DebertaV2Config

from scripts.run_besstie import _load_jsonl
from src.models.pragsplit_besstie import (
    BesstieModelConfig,
    PragSplitBesstieLoss,
    PragSplitBesstieModel,
)


def _tiny_deb() -> DebertaV2Config:
    return DebertaV2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        relative_attention=True,
        position_biased_input=False,
    )


@pytest.mark.parametrize("cond", ["B2_BESSTIE", "PRAGSPLIT_BESSTIE"])
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_besstie_forward_and_backward(cond: str, grad_ckpt: bool) -> None:
    is_ps = cond == "PRAGSPLIT_BESSTIE"
    cfg = BesstieModelConfig(
        backbone_name="tiny-deb",
        condition=cond,
        use_task_fork=is_ps,
        fork_layers=2,
        use_residual_coupling=is_ps,
        gradient_checkpointing=grad_ckpt,
    )
    model = PragSplitBesstieModel(cfg, backbone_config=_tiny_deb())
    model.train()
    ids = torch.randint(1, 200, (4, 16))
    mask = torch.ones(4, 16, dtype=torch.long)
    batch = {
        "input_ids": ids,
        "attention_mask": mask,
        "sarcasm": torch.tensor([0, 1, 1, 0], dtype=torch.float32),
        "sentiment": torch.tensor([0, 1, 0, 1], dtype=torch.long),
    }
    loss_fn = PragSplitBesstieLoss(
        sarc_loss_type="asl" if is_ps else "sqrt_bce",
        w_sarc_pos=2.0 if is_ps else 1.0,
    )
    out = model(ids, mask)
    assert out["sarcasm_logits"].shape == (4,)
    assert out["sentiment_logits"].shape == (4, 2)
    loss, stats = loss_fn(out, batch)
    assert math.isfinite(loss.item()) and stats["loss_total"] > 0.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.backbone.parameters())
    if is_ps:
        assert model.gate_sent is not None and model.gate_sent.grad is not None
        assert model.gate_sent.grad.abs().item() > 0.0


def test_besstie_step0_zero_init_identity() -> None:
    torch.manual_seed(17)
    hf = _tiny_deb()
    c_no = BesstieModelConfig(condition="PRAGSPLIT_BESSTIE", use_task_fork=True, fork_layers=2, use_residual_coupling=False)
    c_yes = BesstieModelConfig(condition="PRAGSPLIT_BESSTIE", use_task_fork=True, fork_layers=2, use_residual_coupling=True)
    m_no = PragSplitBesstieModel(c_no, backbone_config=hf)
    m_yes = PragSplitBesstieModel(c_yes, backbone_config=hf)
    missing, unexpected = m_yes.load_state_dict(m_no.state_dict(), strict=False)
    assert len(unexpected) == 0 and len(missing) > 0
    assert torch.all(m_yes.gate_sent == 0.0)
    m_no.eval()
    m_yes.eval()
    ids = torch.randint(1, 200, (3, 12))
    mask = torch.ones(3, 12, dtype=torch.long)
    with torch.no_grad():
        o_no = m_no(ids, mask)
        o_yes = m_yes(ids, mask)
    assert torch.allclose(o_yes["sarcasm_logits"], o_no["sarcasm_logits"], atol=1e-5)
    assert torch.allclose(o_yes["sentiment_logits"], o_no["sentiment_logits"], atol=1e-5)


def test_besstie_sealed_test_firewall() -> None:
    with pytest.raises(PermissionError):
        _load_jsonl(Path("data_external/besstie/sealed_test.jsonl"), allow_sealed_test=False)


def test_besstie_score_split_reports_exact_sarc_pos_counts() -> None:
    import numpy as np
    from scripts.run_besstie import _score_split

    recs = [
        {"example_id": "1", "variety": "en-AU", "source": "google", "labels": {"sarcasm": 1, "sentiment": 1}},
        {"example_id": "2", "variety": "en-AU", "source": "google", "labels": {"sarcasm": 1, "sentiment": 0}},
        {"example_id": "3", "variety": "en-UK", "source": "reddit", "labels": {"sarcasm": 0, "sentiment": 1}},
        {"example_id": "4", "variety": "en-UK", "source": "reddit", "labels": {"sarcasm": 0, "sentiment": 0}},
    ]
    z_sarc = np.array([2.0, 1.5, -2.0, -1.5])
    p_sarc = 1.0 / (1.0 + np.exp(-z_sarc))
    z_sent = np.array([[-1.0, 1.0], [2.0, -1.0], [-1.0, 2.0], [2.0, -2.0]])
    rep = _score_split(recs, z_sarc, p_sarc, z_sent, thr=0.5, sarc_probs_em=p_sarc)
    assert rep["sarc_pos_n"] == 1
    assert rep["sarc_pos_hits"] == 1
    assert rep["sarc_pos_recall"] == 1.0
    assert "sarcasm_em_brier" in rep
