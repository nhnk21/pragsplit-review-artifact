"""CPU unit tests for pure-PyTorch Qwen2.5-7B LoRA multi-task OOD comparator."""
from __future__ import annotations

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2Model

from scripts.run_qwen7b_lora_ood import (
    LoRALinear,
    QwenLoRAMultiTaskModel,
    compute_aurc_eaurc,
    compute_disagreement_auroc,
    last_nonpad_pool,
)


def _tiny_qwen_model(grad_ckpt: bool = True) -> QwenLoRAMultiTaskModel:
    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    backbone = Qwen2Model(cfg)
    return QwenLoRAMultiTaskModel(
        backbone,
        hidden_size=32,
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        gradient_checkpointing=grad_ckpt,
    )


def test_lora_zero_init_identity_and_grad_isolation() -> None:
    torch.manual_seed(7)
    base = torch.nn.Linear(16, 12)
    x = torch.randn(3, 5, 16)
    with torch.no_grad():
        y_base = base(x)
    wrapped = LoRALinear(base, r=4, alpha=8.0, dropout=0.0)
    y_init = wrapped(x)
    assert torch.allclose(y_base, y_init, atol=1e-6), "Zero-init LoRA must match base linear at step 0"

    loss = y_init.pow(2).mean()
    loss.backward()
    assert wrapped.base.weight.grad is None and not wrapped.base.weight.requires_grad
    assert wrapped.lora_B.grad is not None and wrapped.lora_B.grad.abs().sum().item() > 0.0


def test_last_nonpad_pool_left_and_right_padding() -> None:
    hidden = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    # Row 0 right-padded (last non-pad = index 2), Row 1 left-padded (last non-pad = index 4)
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], dtype=torch.long)
    pooled = last_nonpad_pool(hidden, mask)
    assert torch.equal(pooled[0], hidden[0, 2])
    assert torch.equal(pooled[1], hidden[1, 4])


def test_qwen_lora_multitask_grad_ckpt_and_trainable_checkpoint() -> None:
    torch.manual_seed(17)
    model = _tiny_qwen_model(grad_ckpt=True)
    # 2 layers x 4 attention projections (q, k, v, o) = 8 LoRA adapters
    assert model.num_lora_layers == 8

    model.train()
    ids = torch.randint(1, 60, (2, 10))
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
    out = model(input_ids=ids, attention_mask=mask)
    assert out["prag_logits"].shape == (2, 6)
    assert out["polarity_logits"].shape == (2, 3)

    loss = out["prag_logits"].pow(2).mean() + out["polarity_logits"].pow(2).mean()
    loss.backward()

    lora_b_grads = [p.grad.abs().sum().item() for n, p in model.named_parameters() if "lora_B" in n]
    assert len(lora_b_grads) == 8
    assert all(g > 0.0 for g in lora_b_grads), f"Expected non-zero grads on all 8 LoRA_B layers, got {lora_b_grads}"
    frozen_with_grad = [n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
    assert not frozen_with_grad, f"Frozen base weights received gradients: {frozen_with_grad}"

    # Verify lightweight trainable-only state save/reload round-trip
    saved = model.trainable_state_dict()
    assert len(saved) == 8 * 2 + 4  # 8*(lora_A, lora_B) + prag_head(w,b) + pol_head(w,b)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.zero_()
    model.load_trainable_state_dict(saved)
    model.eval()
    out2 = model(input_ids=ids, attention_mask=mask)
    assert torch.isfinite(out2["prag_logits"]).all() and torch.isfinite(out2["polarity_logits"]).all()


def test_selective_risk_and_disagreement_helpers() -> None:
    # Perfect confidence separation: high-conf items correct, low-conf items wrong
    probs = np.array(
        [
            [0.95, 0.03, 0.02],
            [0.05, 0.90, 0.05],
            [0.45, 0.35, 0.20],
            [0.40, 0.35, 0.25],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 1, 2, 2], dtype=np.int64)
    sr = compute_aurc_eaurc(probs, y)
    assert sr["n"] == 4
    assert sr["error_rate_pp"] == 50.0
    assert sr["aurc_pp"] < 25.0 and sr["e_aurc_pp"] >= 0.0

    recs = [
        {"meta": {"human_unanimous_pol": True}},
        {"meta": {"human_unanimous_pol": True}},
        {"meta": {"human_unanimous_pol": False}},
        {"meta": {"human_unanimous_pol": False}},
    ]
    dis = compute_disagreement_auroc(recs, probs)
    assert dis["auroc_pp"] == 100.0
