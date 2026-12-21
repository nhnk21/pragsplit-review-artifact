"""Unit tests for depth-12 & symmetric-fork de-confounding controls (P4_FLAT_POOL_MID, P4_PAR_ASYM, SYM_FORK_*)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from transformers import DebertaV2Config, RobertaConfig

from src.constants import PRAG_HEADS
from src.models.baselines import build_condition_config
from src.models.losses import PragSplitLoss
from src.models.pragsplit import PragSplitModel


def _tiny_roberta_cfg() -> RobertaConfig:
    return RobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )


def _tiny_deberta_cfg() -> DebertaV2Config:
    return DebertaV2Config(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        relative_attention=True,
        pos_att_type="p2c|c2p",
    )


def _dummy_batch(bs: int = 4, seq_len: int = 16) -> dict[str, torch.Tensor]:
    torch.manual_seed(17)
    ids = torch.randint(3, 200, (bs, seq_len), dtype=torch.long)
    mask = torch.ones((bs, seq_len), dtype=torch.long)
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "prag_labels": torch.randint(0, 2, (bs, len(PRAG_HEADS))).float(),
        "prag_mask": torch.ones((bs, len(PRAG_HEADS))).float(),
        "polarity_intended": torch.randint(0, 3, (bs,), dtype=torch.long),
        "cue_token_mask": torch.zeros((bs, seq_len)),
        "cue_has_span": torch.zeros((bs,)),
        "cue_valid_token_mask": mask.float(),
    }


@pytest.mark.parametrize("bb_factory", [_tiny_roberta_cfg, _tiny_deberta_cfg])
def test_p4_flat_pool_mid_forward_backward_and_mid_layer_parity(bb_factory) -> None:
    torch.manual_seed(42)
    bb_cfg = bb_factory()
    mcfg, lcfg = build_condition_config("P4_FLAT_POOL_MID", "dummy")
    p5_cfg, _ = build_condition_config("P5_V2", "dummy")

    m_flat = PragSplitModel(mcfg, backbone_config=bb_cfg)
    m_p5 = PragSplitModel(p5_cfg, backbone_config=bb_cfg)

    assert m_flat.lex_layers is None and m_flat.eval_layers is None
    assert m_flat.mid_layer_idx == m_p5.mid_layer_idx
    assert m_flat.flat_mid_alpha is not None and m_flat.flat_mid_alpha.shape == (len(PRAG_HEADS),)

    batch = _dummy_batch()
    out = m_flat(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    assert out["prag_logits"].shape == (4, len(PRAG_HEADS))
    assert out["polarity_logits"].shape == (4, 3)

    loss_fn = PragSplitLoss(
        prag_loss_type=lcfg["prag_loss_type"],
        lex_loss_type=lcfg["lex_loss_type"],
        eval_loss_type=lcfg["eval_loss_type"],
        lambda_cue=0.0,
        lambda_pol=1.0,
        pol_eval_nonneg_weight=2.0,
    )
    loss, _ = loss_fn(out, batch, model=m_flat)
    loss.backward()

    assert m_flat.flat_mid_alpha.grad is not None
    assert float(m_flat.flat_mid_alpha.grad.abs().sum()) > 0.0
    for pool in m_flat.flat_head_attn_pools:
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in pool.parameters())


@pytest.mark.parametrize("bb_factory", [_tiny_roberta_cfg, _tiny_deberta_cfg])
def test_p4_par_asym_breaks_twin_branch_symmetry_step0(bb_factory) -> None:
    torch.manual_seed(42)
    bb_cfg = bb_factory()
    mcfg, lcfg = build_condition_config("P4_PAR_ASYM", "dummy")
    model = PragSplitModel(mcfg, backbone_config=bb_cfg)
    model.eval()  # Disable dropout so symmetry-breaking is strictly architectural, not dropout noise!

    assert model.lex_layers is not None and model.eval_layers is not None
    assert model.par_proj_a is not None and model.par_proj_b is not None and model.par_branch_gate is not None
    assert model.flat_mid_alpha is not None

    # Confirm head LR vs backbone LR grouping
    pgs = model.get_parameter_groups(backbone_lr=3e-5, head_lr=1.5e-4, weight_decay=0.01)
    lrs = sorted({round(pg["lr"], 8) for pg in pgs})
    assert len(lrs) == 2 and lrs[1] == pytest.approx(5.0 * lrs[0])

    batch = _dummy_batch()
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    assert out["prag_logits"].shape == (4, len(PRAG_HEADS))
    assert out["polarity_logits"].shape == (4, 3)

    loss_fn = PragSplitLoss(
        prag_loss_type=lcfg["prag_loss_type"],
        lex_loss_type=lcfg["lex_loss_type"],
        eval_loss_type=lcfg["eval_loss_type"],
        lambda_cue=0.0,
        lambda_pol=1.0,
        pol_eval_nonneg_weight=2.0,
    )
    loss, _ = loss_fn(out, batch, model=model)
    loss.backward()

    # Step-0 gradients to cloned branch A (lex_layers) and branch B (eval_layers) MUST differ strictly
    grad_diffs = []
    for p_a, p_b in zip(model.lex_layers.parameters(), model.eval_layers.parameters()):
        assert p_a.grad is not None and p_b.grad is not None
        grad_diffs.append(float((p_a.grad - p_b.grad).abs().max()))
    assert max(grad_diffs) > 1e-5, "P4_PAR_ASYM branches must receive strictly asymmetric step-0 gradients"
    assert model.par_branch_gate.weight.grad is not None
    assert float(model.par_branch_gate.weight.grad.abs().sum()) > 0.0
    assert model.flat_mid_alpha.grad is not None
    assert float(model.flat_mid_alpha.grad.abs().sum()) > 0.0


@pytest.mark.parametrize("bb_factory", [_tiny_roberta_cfg, _tiny_deberta_cfg])
def test_symmetric_fork_semantic_vs_rand1_strict_architectural_parity(bb_factory) -> None:
    bb_cfg = bb_factory()
    sem_cfg, sem_lcfg = build_condition_config("SYM_FORK_SEMANTIC", "dummy")
    rnd_cfg, rnd_lcfg = build_condition_config("SYM_FORK_RAND1", "dummy")

    assert sem_cfg.use_symmetric_branches is True and rnd_cfg.use_symmetric_branches is True
    assert sem_cfg.lex_shared_grad_scale == 1.0 and sem_cfg.eval_shared_grad_scale == 1.0
    assert rnd_cfg.lex_shared_grad_scale == 1.0 and rnd_cfg.eval_shared_grad_scale == 1.0
    assert sem_cfg.branch_a_indices == (3, 4) and sem_cfg.branch_b_indices == (0, 1, 2, 5)
    assert rnd_cfg.branch_a_indices == (2, 5) and rnd_cfg.branch_b_indices == (0, 1, 4, 3)
    assert sem_lcfg == rnd_lcfg

    torch.manual_seed(17)
    m_sem = PragSplitModel(sem_cfg, backbone_config=bb_cfg)
    torch.manual_seed(17)
    m_rnd = PragSplitModel(rnd_cfg, backbone_config=bb_cfg)

    # Exact parameter count and structure parity between SYM_FORK_SEMANTIC and SYM_FORK_RAND1
    n_sem = sum(p.numel() for p in m_sem.parameters())
    n_rnd = sum(p.numel() for p in m_rnd.parameters())
    assert n_sem == n_rnd
    assert m_sem.eval_mid_alpha is not None and m_sem.eval_mid_alpha.shape == (4,)
    assert m_sem.lex_mid_alpha is not None and m_sem.lex_mid_alpha.shape == (2,)
    assert not hasattr(m_sem, "eval_head")

    # Both lex_mid_alpha and eval_mid_alpha must be in zero-weight-decay head group
    pgs = m_sem.get_parameter_groups(backbone_lr=3e-5, head_lr=1.5e-4, weight_decay=0.01)
    no_decay_head_ids = {
        id(p) for pg in pgs if pg["weight_decay"] == 0.0 and pg["lr"] == pytest.approx(1.5e-4) for p in pg["params"]
    }
    assert id(m_sem.lex_mid_alpha) in no_decay_head_ids
    assert id(m_sem.eval_mid_alpha) in no_decay_head_ids

    batch = _dummy_batch()
    for m in (m_sem, m_rnd):
        out = m(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        assert out["prag_logits"].shape == (4, len(PRAG_HEADS))
        assert out["polarity_logits"].shape == (4, 3)
        loss_fn = PragSplitLoss(
            prag_loss_type=sem_lcfg["prag_loss_type"],
            lex_loss_type=sem_lcfg["lex_loss_type"],
            eval_loss_type=sem_lcfg["eval_loss_type"],
            lambda_cue=0.0,
            lambda_pol=1.0,
            pol_eval_nonneg_weight=2.0,
        )
        loss, _ = loss_fn(out, batch, model=m)
        loss.backward()
        assert m.lex_mid_alpha.grad is not None and float(m.lex_mid_alpha.grad.abs().sum()) > 0.0
        assert m.eval_mid_alpha.grad is not None and float(m.eval_mid_alpha.grad.abs().sum()) > 0.0
        for pool in list(m.lex_attn_pools) + list(m.eval_head_attn_pools):
            assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in pool.parameters())

