"""Unit tests for P4_ADAPTER_CUE (Branch-Adapter + detached human cue-span grounding)."""
from __future__ import annotations

import pytest
import torch
from transformers import DebertaV2Config, RobertaConfig

from scripts.run_causal_faithfulness import _extract_b2_cls_attn, _extract_input_grad, _extract_p6_cls_attn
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


def _synthetic_batch(bs: int = 4, seq_len: int = 10) -> dict[str, torch.Tensor]:
    input_ids = torch.randint(5, 200, (bs, seq_len))
    input_ids[:, 0] = 0
    input_ids[:, -1] = 2
    attention_mask = torch.ones((bs, seq_len), dtype=torch.long)
    cue_valid = attention_mask.clone().float()
    cue_valid[:, 0] = 0.0
    cue_valid[:, -1] = 0.0
    cue_mask = torch.zeros((bs, seq_len), dtype=torch.float32)
    cue_mask[:, 2:5] = 1.0
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "prag_labels": torch.tensor(
            [[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1], [0, 0, 0, 0, 0, 0]],
            dtype=torch.float32,
        )[:bs],
        "prag_mask": torch.ones((bs, 6), dtype=torch.float32),
        "polarity_intended": torch.tensor([0, 1, 2, 0], dtype=torch.long)[:bs],
        "cue_token_mask": cue_mask,
        "cue_valid_token_mask": cue_valid,
        "cue_has_span": torch.ones((bs,), dtype=torch.float32),
    }


@pytest.mark.parametrize(
    "bb_name,cfg_fn",
    [
        ("vinai/phobert-base-v2", _tiny_roberta_cfg),
        ("microsoft/mdeberta-v3-base", _tiny_deberta_cfg),
    ],
)
def test_p4_adapter_cue_zero_trunk_and_lexical_cue_gradient(bb_name: str, cfg_fn) -> None:
    """Verify cue supervision updates eval_adapters + cue head with EXACT 0.0 grad to backbone & lexical modules."""
    torch.manual_seed(17)
    mcfg, lcfg = build_condition_config("P4_ADAPTER_CUE", bb_name)
    mcfg.dropout = 0.0
    mcfg.cue_dropout = 0.0
    model = PragSplitModel(mcfg, backbone_config=cfg_fn()).train()
    # Non-zero adapter weights so gradients flow across all 3 eval_adapters
    with torch.no_grad():
        for adp in model.eval_adapters:
            adp.up.weight.normal_(mean=0.0, std=0.05)

    loss_fn = PragSplitLoss(
        prag_loss_type=lcfg["prag_loss_type"],
        lex_loss_type=lcfg["lex_loss_type"],
        eval_loss_type=lcfg["eval_loss_type"],
        lambda_cue=lcfg["lambda_cue"],
        lambda_pol=lcfg["lambda_pol"],
        pol_eval_nonneg_weight=float(lcfg["pol_eval_nonneg_weight"]),
    )
    batch = _synthetic_batch()
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    assert "cue_logits_aux" in out and "cue_attn" in out
    assert torch.allclose(out["cue_logits"].detach(), out["cue_logits_aux"].detach(), atol=1e-5)

    # Backpropagate ONLY cue loss from cue_logits_aux
    loss_cue = loss_fn.cue_loss_fn(
        out["cue_logits_aux"],
        batch["cue_token_mask"],
        batch["cue_has_span"],
        batch["cue_valid_token_mask"],
    )
    assert float(loss_cue.item()) > 0.0
    model.zero_grad()
    loss_cue.backward()

    # Exact 0.0 gradient to ALL shared backbone layers & ALL lexical parameters
    for name, param in model.named_parameters():
        if name.startswith(("backbone.", "lex_adapters.", "lex_attn_pools.", "lex_classifiers.", "lex_mid_alpha")):
            assert param.grad is None or param.grad.abs().max().item() == 0.0, (
                f"Cue loss leaked gradient into {name}!"
            )

    # Non-zero gradient into cue_proj, cue_scorer, and all 3 eval_adapters
    assert model.cue_proj.weight.grad is not None and model.cue_proj.weight.grad.abs().sum().item() > 0.0
    assert model.cue_scorer.weight.grad is not None and model.cue_scorer.weight.grad.abs().sum().item() > 0.0
    for idx, adp in enumerate(model.eval_adapters):
        has_g = any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in adp.parameters())
        assert has_g, f"eval_adapters[{idx}] received zero cue gradient!"


def test_p4_adapter_cue_zero_eval_leakage_and_faithfulness_extractors() -> None:
    """Verify eval mode takes only raw tokens, forbids training kwargs, and supports faithfulness extractors."""
    mcfg, _ = build_condition_config("P4_ADAPTER_CUE", "vinai/phobert-base-v2")
    model = PragSplitModel(mcfg, backbone_config=_tiny_roberta_cfg()).eval()
    batch = _synthetic_batch(bs=2, seq_len=8)

    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], literal_anchor_only=True)

    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    assert "cue_logits_aux" not in out
    assert out["prag_logits"].shape == (2, 6)
    assert out["polarity_logits"].shape == (2, 3)
    assert out["cue_attn"].shape == (2, 8)

    items = [{"input_ids": batch["input_ids"][0].tolist(), "attention_mask": batch["attention_mask"][0].tolist()}]
    cls_sc = _extract_p6_cls_attn(model, items, pad_id=1, device=torch.device("cpu"))
    ev_g = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="eval4")
    po_g = _extract_input_grad(model, items, pad_id=1, device=torch.device("cpu"), target_mode="polarity")
    assert cls_sc[0].shape == (8,) and float(cls_sc[0].sum()) == pytest.approx(1.0, abs=1e-4)
    assert float(ev_g[0].sum()) > 0.0 and float(po_g[0].sum()) > 0.0


def test_cls_attn_extractors_sdpa_and_1tuple_regression() -> None:
    """Regression test for C1: CLS attention extraction must work under SDPA / Transformers 5.x 1-tuple returns."""
    torch.manual_seed(29)
    cfg_eager = _tiny_roberta_cfg()
    cfg_eager._attn_implementation = "eager"
    mcfg, _ = build_condition_config("P4_ADAPTER_CUE", "vinai/phobert-base-v2")
    model = PragSplitModel(mcfg, backbone_config=cfg_eager).eval()
    batch = _synthetic_batch(bs=2, seq_len=8)
    items = [
        {"input_ids": batch["input_ids"][0].tolist(), "attention_mask": batch["attention_mask"][0].tolist()},
        {"input_ids": batch["input_ids"][1].tolist(), "attention_mask": [1, 1, 1, 1, 1, 1, 0, 0]},
    ]

    ref_p6 = _extract_p6_cls_attn(model, items, pad_id=1, device=torch.device("cpu"))
    ref_b2 = _extract_b2_cls_attn(model, items, pad_id=1, device=torch.device("cpu"))

    # 1) Simulate Transformers 5.x SDPA layer returning a 1-tuple (hidden_states,) even with output_attentions=True
    last_layer = model.backbone.encoder.layer[-1]
    orig_fwd = last_layer.forward

    def _sdpa_1tuple_fwd(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        return (out[0],) if isinstance(out, tuple) else (out,)

    last_layer.forward = _sdpa_1tuple_fwd  # type: ignore[method-assign]
    try:
        fb_p6 = _extract_p6_cls_attn(model, items, pad_id=1, device=torch.device("cpu"))
    finally:
        last_layer.forward = orig_fwd  # type: ignore[method-assign]

    for a, b in zip(ref_p6, fb_p6):
        assert a.shape == b.shape == (8,)
        assert float(b.sum()) == pytest.approx(1.0, abs=1e-4)
        assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-5)

    # 2) Real SDPA config instantiation on both forked P6_V2 and flat B2 models
    cfg_sdpa = _tiny_roberta_cfg()
    cfg_sdpa._attn_implementation = "sdpa"
    mcfg_p6, _ = build_condition_config("P6_V2", "vinai/phobert-base-v2")
    model_p6_sdpa = PragSplitModel(mcfg_p6, backbone_config=cfg_sdpa).eval()
    sc_p6 = _extract_p6_cls_attn(model_p6_sdpa, items, pad_id=1, device=torch.device("cpu"))
    assert sc_p6[0].shape == (8,) and float(sc_p6[0].sum()) == pytest.approx(1.0, abs=1e-4)

    cfg_sdpa_b2 = _tiny_roberta_cfg()
    cfg_sdpa_b2._attn_implementation = "sdpa"
    mcfg_b2, _ = build_condition_config("B2", "vinai/phobert-base-v2")
    model_b2_sdpa = PragSplitModel(mcfg_b2, backbone_config=cfg_sdpa_b2).eval()
    sc_b2 = _extract_b2_cls_attn(model_b2_sdpa, items, pad_id=1, device=torch.device("cpu"))
    assert sc_b2[0].shape == (8,) and float(sc_b2[0].sum()) == pytest.approx(1.0, abs=1e-4)
    assert len(ref_b2) == 2 and float(ref_b2[0].sum()) == pytest.approx(1.0, abs=1e-4)
