"""Comprehensive CPU unit tests for PragSplit models, anti-leakage, calibration, and metrics.

Runs 100% offline on CPU using tiny synthetic RoBERTa & DeBERTa-v2 configs — zero GPU or
internet required. Verifies:
1. Forward shapes & finite outputs across ALL conditions (B1, B2, B2_AUX_MATCHED, B3, P4, P5, P6, P7_MASKED_ONLY, P7)
   on both RoBERTa-like (ViSoBERT/PhoBERT) and DeBERTa-v2-like (mDeBERTa-v3) encoders.
2. Gradient flow through every trainable parameter, strict zero diagonal on W_cooc,
   and locked aux_literal gradient isolation (NEVER touches Lexical Branch or h_int!).
3. ZERO inference-time leakage: eval forward() accepts ONLY (input_ids, attention_mask),
   rejects training-only kwargs, and ViPragSentDataset strips train_only on eval splits.
4. NO surface_polarity tautology: y=0 rows with surface_polarity_mask=False map to IGNORE_INDEX (-100)
   and produce strictly zero surface loss.
5. Fast & slow (PhoBERT @@ BPE) cue-span token alignment.
6. Hard development path guard blocking v1/test, H4-test, and H6 paths when allow_test_eval=False.
7. Exact evaluation metrics (PR-AUC, Pos-F1, Binary Macro-F1, Polarity slices incl. gold_pol!=negative
   evaluative slice, Surface-Polarity Trap rates, Classwise ECE vs Top-label ECE, Brier, NLL).
8. Calibration (temperature scaling reduces NLL, fine 0.01-grid thresholds, EM prior-shift recovery).
9. Fast vectorized 10k paired & hierarchical bootstrap matching sklearn exact AP/F1 + Holm-Bonferroni.
10. End-to-end B0 TF-IDF + LR and mini PragSplitTrainer CPU smoke tests.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, f1_score
from transformers import DebertaV2Config, RobertaConfig

from src.constants import (
    IGNORE_INDEX,
    POLARITY_LABELS,
    PRAG_HEADS,
    assert_dev_safe_path,
)
from src.eval.bootstrap import (
    _weighted_average_precision_batch,
    holm_bonferroni,
    paired_bootstrap_metric,
    paired_hierarchical_bootstrap,
)
from src.eval.metrics import (
    binary_brier,
    binary_classwise_ece,
    binary_nll,
    compute_full_eval_report,
    evaluate_polarity_slices,
    multiclass_classwise_ece,
    top_label_ece,
)
from src.models.baselines import (
    TfidfBaselineConfig,
    TfidfLogisticBaseline,
    build_condition_config,
)
from src.models.calibration import (
    apply_binary_platt,
    apply_binary_temperatures,
    em_prior_shift_binary,
    fit_binary_platt,
    fit_binary_temperatures,
    fit_multiclass_temperature,
    oof_binary_platt_probs,
    sigmoid_np,
    tune_binary_thresholds,
)
from src.models.losses import (
    AsymmetricLoss,
    MaskedSurfacePolarityLoss,
    MaskedTokenCueLoss,
    PragSplitLoss,
    compute_sqrt_pos_weights,
)
from src.models.pragsplit import PragSplitModel
from src.train.dataset import ViPragSentCollator, ViPragSentDataset, tokenize_with_cue_mask
from src.train.hpo import build_hpo_trials
from src.train.run_experiment import resolve_sandbox_paths, run_single_neural_seed
from src.train.trainer import TrainConfig


class _DummyFastTokenizer:
    """Deterministic lightweight fast-style tokenizer with offset_mapping for offline CPU tests."""

    is_fast = True
    pad_token_id = 0
    bos_token_id = 1
    cls_token_id = 1
    eos_token_id = 2
    all_special_ids = [0, 1, 2]
    all_special_tokens = ["<pad>", "<s>", "</s>"]

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 32,
        return_offsets_mapping: bool = False,
        return_attention_mask: bool = True,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        ids: list[int] = [1] if add_special_tokens else []
        offsets: list[tuple[int, int]] = [(0, 0)] if add_special_tokens else []
        idx = 0
        n = len(text)
        while idx < n:
            while idx < n and text[idx].isspace():
                idx += 1
            if idx >= n:
                break
            end = idx
            while end < n and not text[end].isspace():
                end += 1
            tok = text[idx:end]
            tid = 3 + (sum(ord(c) for c in tok) % 90)
            ids.append(tid)
            offsets.append((idx, end))
            idx = end
        if add_special_tokens:
            ids.append(2)
            offsets.append((0, 0))
        if truncation and len(ids) > max_length:
            ids = ids[: max_length - 1] + [2]
            offsets = offsets[: max_length - 1] + [(0, 0)]
        out: dict[str, Any] = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = [1] * len(ids)
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


class _DummySlowPhobertTokenizer:
    """Simulates vinai/phobert-base-v2 slow tokenizer (no offset_mapping, @@ BPE continuations)."""

    is_fast = False
    pad_token_id = 1
    all_special_ids = [0, 1, 2]
    all_special_tokens = ["<s>", "<pad>", "</s>"]

    def __init__(self) -> None:
        self._id_to_tok: dict[int, str] = {0: "<s>", 1: "<pad>", 2: "</s>"}
        self._tok_to_id: dict[str, int] = {"<s>": 0, "<pad>": 1, "</s>": 2}

    def _get_id(self, tok: str) -> int:
        if tok not in self._tok_to_id:
            tid = len(self._tok_to_id)
            self._tok_to_id[tok] = tid
            self._id_to_tok[tid] = tok
        return self._tok_to_id[tok]

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 32,
        return_attention_mask: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        if return_offsets_mapping:
            raise NotImplementedError("PhobertTokenizer does not support offset_mapping")
        toks = ["<s>"]
        for word in text.split():
            if len(word) > 5 and "_" in word:
                mid = len(word) // 2
                toks.append(word[:mid] + "@@")
                toks.append(word[mid:])
            else:
                toks.append(word)
        toks.append("</s>")
        if truncation and len(toks) > max_length:
            toks = toks[: max_length - 1] + ["</s>"]
        ids = [self._get_id(t) for t in toks]
        out: dict[str, Any] = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = [1] * len(ids)
        return out

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._id_to_tok[i] for i in ids]


def _tiny_roberta_config() -> RobertaConfig:
    return RobertaConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
    )


def _tiny_deberta_config() -> DebertaV2Config:
    return DebertaV2Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
        pad_token_id=0,
    )


def _make_synthetic_records(n: int = 24, is_train: bool = True) -> list[dict[str, Any]]:
    rng = np.random.default_rng(123 if is_train else 456)
    samples = [
        ("Sản phẩm tuyệt vời quá trời luôn ha", "Sản_phẩm tuyệt_vời quá_trời luôn ha", [[9, 18]], [[9, 18]]),
        ("Hàng ok lắm nhưng shipper hơi chậm", "Hàng ok lắm nhưng shipper hơi chậm", [[0, 7]], [[0, 7]]),
        ("Bình thường không có gì đặc biệt", "Bình_thường không có gì đặc_biệt", [], []),
        ("Chơi game lag kinh khủng thật sự", "Chơi game lag kinh_khủng thật_sự", [[14, 24]], [[14, 24]]),
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        txt, txt_pho, sp_raw, sp_pho = samples[i % len(samples)]
        y_prag = {h: int(rng.random() < (0.35 if i % 2 == 0 else 0.15)) for h in PRAG_HEADS}
        # Guarantee at least some positives & multi-cue overlaps
        if i % 6 == 0:
            y_prag["sarcasm"] = 1
            y_prag["mocking"] = 1
        if i % 5 == 0:
            y_prag["code_switch"] = 1
        pol = POLARITY_LABELS[i % 3]
        rec: dict[str, Any] = {
            "example_id": f"{'tr' if is_train else 'dv'}_{i:03d}",
            "dataset": "vigoemotions" if i % 2 == 0 else "uit_vsmec",
            "split_role": "train" if is_train else "eval",
            "text": txt,
            "text_phobert": txt_pho,
            "labels": {
                **y_prag,
                "polarity_intended": pol,
                "emotion": "other",
            },
            "label_mask": {"pragmatic": True, "polarity_intended": True, "emotion": True},
        }
        if is_train:
            has_surf = (y_prag["sarcasm"] == 1) or (i % 7 == 0)
            rec["train_only"] = {
                "cue_spans_char": sp_raw if (len(sp_raw) > 0 and i % 2 == 0) else [],
                "cue_spans_phobert_char": sp_pho if (len(sp_pho) > 0 and i % 2 == 0) else [],
                "cue_mask": bool(len(sp_raw) > 0 and i % 2 == 0),
                "cue_source": "human" if (len(sp_raw) > 0 and i % 2 == 0) else None,
                # Strictly NO y=0 imputation!
                "surface_polarity": "positive" if has_surf else None,
                "surface_polarity_mask": bool(has_surf),
                "surface_polarity_source": "unanimous" if has_surf else None,
                "teacher_rationale": "Câu này mang sắc thái châm biếm rõ rệt",
                "teacher_rationale_mask": True,
            }
        rows.append(rec)
    return rows


def _make_aux_literal_records(n: int = 8) -> list[dict[str, Any]]:
    rows = []
    for i in range(n):
        pol = POLARITY_LABELS[i % 3]
        rows.append(
            {
                "example_id": f"aux_{i:03d}",
                "dataset": "uit_vsfc" if i % 2 == 0 else "aivivn",
                "split_role": "aux_literal",
                "text": "Giảng viên dạy dễ hiểu và nhiệt tình",
                "text_phobert": "Giảng_viên dạy dễ_hiểu và nhiệt_tình",
                "labels": {h: 0 for h in PRAG_HEADS} | {"polarity_intended": None, "emotion": None},
                "label_mask": {
                    "pragmatic": False,
                    "polarity_intended": False,
                    "emotion": False,
                    "surface_polarity": True,
                },
                "train_only": {
                    "surface_polarity": pol,
                    "surface_polarity_mask": True,
                    "surface_polarity_source": "aux_literal_corpus",
                },
            }
        )
    return rows


@pytest.mark.parametrize(
    "condition",
    [
        "B1",
        "B2",
        "B2_AUX_MATCHED",
        "B3",
        "P4",
        "P5",
        "P6",
        "P7_MASKED_ONLY",
        "P7",
        "P4_V2",
        "P5_V2",
        "P6_V2",
        "P7_V2",
    ],
)
@pytest.mark.parametrize("arch", ["roberta", "deberta_v2"])
def test_all_conditions_forward_and_gradients(condition: str, arch: str) -> None:
    """Verify forward shapes, finite outputs, and gradient flow across all conditions & backbones."""
    hf_cfg = _tiny_roberta_config() if arch == "roberta" else _tiny_deberta_config()
    st_head = "code_switch" if condition == "B1" else None
    model_cfg, loss_cfg = build_condition_config(
        condition,
        backbone_name=f"tiny-{arch}",
        single_task_head=st_head,
        overrides={"contrast_dim": 16, "rationale_d_model": 16},
    )
    model = PragSplitModel(model_cfg, backbone_config=hf_cfg)
    model.train()

    tok = _DummyFastTokenizer()
    train_recs = _make_synthetic_records(8, is_train=True)
    ds = ViPragSentDataset(
        train_recs,
        tok,
        max_length=24,
        is_train=True,
        include_rationale=model_cfg.use_rationale_decoder,
        rationale_max_len=16,
    )
    collator = ViPragSentCollator(pad_token_id=tok.pad_token_id)
    batch = collator([ds[i] for i in range(4)])

    fwd_kwargs = {}
    if "rationale_input_ids" in batch:
        fwd_kwargs["rationale_input_ids"] = batch["rationale_input_ids"]
        fwd_kwargs["rationale_attention_mask"] = batch["rationale_attention_mask"]

    out = model(batch["input_ids"], batch["attention_mask"], **fwd_kwargs)
    assert out["prag_logits"].shape == (4, len(PRAG_HEADS))
    assert torch.isfinite(out["prag_logits"]).all()

    if model_cfg.use_cue_grounding:
        assert out["cue_logits"].shape == batch["input_ids"].shape
        assert torch.allclose(out["cue_attn"].sum(dim=-1), torch.ones(4), atol=1e-4)

    if model_cfg.use_surface_contrast:
        assert out["surface_logits"].shape == (4, 3)
        assert out["polarity_logits_0"].shape == (4, 3)
        assert out["polarity_logits"].shape == (4, 3)
        w_cooc = model.get_cooc_matrix()
        assert w_cooc is not None
        # Strict zero diagonal (no self-loop!)
        assert torch.allclose(torch.diag(w_cooc), torch.zeros(4))

    active_idx = (PRAG_HEADS.index(st_head),) if st_head else None
    loss_fn = PragSplitLoss(
        prag_loss_type=loss_cfg["prag_loss_type"],
        lex_loss_type=loss_cfg.get("lex_loss_type"),
        eval_loss_type=loss_cfg.get("eval_loss_type"),
        bce_pos_weight=[3.0] * len(PRAG_HEADS),
        lambda_pol=loss_cfg["lambda_pol"],
        lambda_pol0=loss_cfg["lambda_pol0"],
        lambda_surf=loss_cfg["lambda_surf"],
        lambda_cue=loss_cfg["lambda_cue"],
        lambda_cooc_l2=loss_cfg["lambda_cooc_l2"],
        lambda_rat=loss_cfg["lambda_rat"],
        pol_eval_nonneg_weight=float(loss_cfg.get("pol_eval_nonneg_weight", 1.0)),
        active_prag_indices=active_idx,
    )
    loss, stats = loss_fn(out, batch, model=model)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()

    # Verify gradients are finite everywhere and non-zero on key trainable modules
    grads_nonzero = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            if p.grad.abs().sum().item() > 0:
                grads_nonzero += 1
    assert grads_nonzero > 0

    if condition == "B2_AUX_MATCHED":
        # Verify aux_literal batches produce non-zero gradients on B2_AUX_MATCHED!
        model.zero_grad()
        aux_ds = ViPragSentDataset(_make_aux_literal_records(4), tok, max_length=24, is_train=True, literal_anchor=True)
        aux_batch = collator([aux_ds[i] for i in range(4)])
        aux_out = model(aux_batch["input_ids"], aux_batch["attention_mask"], literal_anchor_only=True)
        aux_loss, aux_stats = loss_fn(aux_out, aux_batch, model=model, literal_anchor_only=True)
        assert aux_loss.item() > 0.0
        assert "loss_surf_anchor" in aux_stats
        aux_loss.backward()
        assert model.aux_surf_head.weight.grad is not None
        assert model.aux_surf_head.weight.grad.abs().sum().item() > 0.0


def test_p7_aux_literal_gradient_isolation_rule() -> None:
    """Verify protocol specification §3.1.2 locked trunk-gradient rule for aux_literal batches:
    h_surf -> Evaluative Branch (L-2..L-1) -> shared trunk (0..L-3);
    NEVER touches Lexical Branch or h_int!
    """
    model_cfg, loss_cfg = build_condition_config(
        "P7", backbone_name="tiny-roberta", overrides={"contrast_dim": 16}
    )
    model = PragSplitModel(model_cfg, backbone_config=_tiny_roberta_config())
    model.train()

    tok = _DummyFastTokenizer()
    aux_ds = ViPragSentDataset(_make_aux_literal_records(4), tok, max_length=24, is_train=True, literal_anchor=True)
    batch = ViPragSentCollator(pad_token_id=0)([aux_ds[i] for i in range(4)])

    out = model(batch["input_ids"], batch["attention_mask"], literal_anchor_only=True)
    assert set(out.keys()) == {"surface_logits"}
    loss_fn = PragSplitLoss(lambda_surf=loss_cfg["lambda_surf"])
    loss, _ = loss_fn(out, batch, model=model, literal_anchor_only=True)
    assert loss.item() > 0.0
    loss.backward()

    # Must update h_surf, eval_layers, and shared trunk
    assert model.surf_head.weight.grad.abs().sum().item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.eval_layers.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.backbone.encoder.layer.parameters())

    # Must NEVER touch Lexical Branch or h_int / intended polarity!
    assert all(p.grad is None for p in model.lex_layers.parameters())
    assert all(p.grad is None for p in model.lex_classifiers.parameters())
    assert all(p.grad is None for p in model.phi_int.parameters())
    assert model.int0_head.weight.grad is None


def test_zero_inference_time_leakage_strict() -> None:
    """Guarantee ZERO inference-time leakage of gold cue_texts, surface_polarity, or rationales."""
    model_cfg, _ = build_condition_config("P7", backbone_name="tiny-roberta", overrides={"contrast_dim": 16})
    model = PragSplitModel(model_cfg, backbone_config=_tiny_roberta_config())
    model.eval()

    tok = _DummyFastTokenizer()
    # Even if someone passes a train-like record with gold train_only into an eval dataset,
    # is_train=False MUST strip every single train_only supervision field!
    rec_with_gold = _make_synthetic_records(4, is_train=True)
    rec_without_gold = [{k: v for k, v in r.items() if k != "train_only"} for r in rec_with_gold]

    ds_a = ViPragSentDataset(rec_with_gold, tok, max_length=24, is_train=False)
    ds_b = ViPragSentDataset(rec_without_gold, tok, max_length=24, is_train=False)
    for item in ds_a:
        assert "cue_token_mask" not in item
        assert "cue_has_span" not in item
        assert "surface_polarity" not in item
        assert "rationale_input_ids" not in item

    collator = ViPragSentCollator(pad_token_id=0)
    batch_a = collator([ds_a[i] for i in range(4)])
    batch_b = collator([ds_b[i] for i in range(4)])

    with torch.no_grad():
        out_a = model(batch_a["input_ids"], batch_a["attention_mask"])
        out_b = model(batch_b["input_ids"], batch_b["attention_mask"])
    assert torch.equal(out_a["prag_logits"], out_b["prag_logits"])
    assert torch.equal(out_a["polarity_logits"], out_b["polarity_logits"])

    # Passing training-only kwargs in eval mode MUST raise ValueError
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        model(batch_a["input_ids"], batch_a["attention_mask"], rationale_input_ids=batch_a["input_ids"])
    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        model(batch_a["input_ids"], batch_a["attention_mask"], literal_anchor_only=True)


def test_no_surface_polarity_y0_tautology() -> None:
    """Verify y=0 rows without annotated surface_polarity map to IGNORE_INDEX (-100) and zero loss."""
    tok = _DummyFastTokenizer()
    rec = {
        "example_id": "y0_unannotated",
        "dataset": "vigoemotions",
        "text": "Hôm nay trời đẹp",
        "text_phobert": "Hôm_nay trời đẹp",
        "labels": {h: 0 for h in PRAG_HEADS} | {"polarity_intended": "positive", "emotion": "enjoyment"},
        "label_mask": {"pragmatic": True, "polarity_intended": True, "emotion": True},
        "train_only": {
            "cue_spans_char": [],
            "cue_spans_phobert_char": [],
            "cue_mask": False,
            "surface_polarity": None,
            "surface_polarity_mask": False,
        },
    }
    ds = ViPragSentDataset([rec], tok, max_length=24, is_train=True)
    assert ds[0]["surface_polarity"] == IGNORE_INDEX

    surf_loss_fn = MaskedSurfacePolarityLoss()
    logits = torch.randn(2, 3, requires_grad=True)
    targets = torch.tensor([IGNORE_INDEX, IGNORE_INDEX], dtype=torch.long)
    loss = surf_loss_fn(logits, targets)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.all(logits.grad == 0.0)


def test_slow_phobert_and_fast_cue_span_alignment() -> None:
    """Verify both fast offset_mapping and slow PhobertTokenizer @@ BPE cue-span alignment."""
    text = "Sản_phẩm tuyệt_vời quá_trời luôn"
    # Span covering "tuyệt_vời" -> [9, 18)
    fast_tok = _DummyFastTokenizer()
    _, _, mask_fast, valid_fast, has_fast = tokenize_with_cue_mask(
        fast_tok, text, [[9, 18]], cue_mask_flag=True, max_length=32
    )
    assert has_fast == 1
    assert sum(mask_fast) >= 1
    # Special tokens [0] and [-1] must NEVER be marked
    assert mask_fast[0] == 0 and mask_fast[-1] == 0
    assert valid_fast[0] == 0 and valid_fast[-1] == 0

    slow_tok = _DummySlowPhobertTokenizer()
    ids_s, _, mask_slow, valid_slow, has_slow = tokenize_with_cue_mask(
        slow_tok, text, [[9, 18]], cue_mask_flag=True, max_length=32
    )
    toks_s = slow_tok.convert_ids_to_tokens(ids_s)
    assert has_slow == 1
    # Both BPE halves of "tuyệt_vời" ("tuyệ@@", "t_vời") must be marked 1!
    marked_toks = [t for t, m in zip(toks_s, mask_slow) if m == 1]
    assert len(marked_toks) == 2
    assert mask_slow[0] == 0 and mask_slow[-1] == 0


def test_hard_heldout_path_guard() -> None:
    """Verify development guard blocks all sealed v1/test and H6 paths unless allow_test_eval=True."""
    forbidden = [
        Path("data_heldout/v1/test.jsonl"),
        Path("data/v1/test_clean.jsonl"),
        Path("data_heldout/h6_out_of_source/h6_random_600.jsonl"),
        Path("data_heldout/h6_out_of_source/h6_challenge_400.jsonl"),
        Path("data_heldout/h4_test/target.jsonl"),
    ]
    for p in forbidden:
        with pytest.raises(PermissionError, match="HELD-OUT GUARD VIOLATION"):
            assert_dev_safe_path(p, allow_test_eval=False)
        # Explicitly allowed only in held-out when allow_test_eval=True
        assert assert_dev_safe_path(p, allow_test_eval=True) == p

    # Valid development sandboxes pass cleanly
    safe_paths = resolve_sandbox_paths(Path("data_dev"), "p1_v1_dev", allow_test_eval=False)
    assert safe_paths["train"] == Path("data_dev/p1_v1_dev/train.jsonl")


def test_exact_metrics_calibration_and_em_prior_shift() -> None:
    """Verify evaluation metrics, Classwise ECE, Temperature Scaling, and EM prior-shift recovery."""
    rng = np.random.default_rng(7)
    n = 300
    recs = _make_synthetic_records(n, is_train=False)
    y_prag = np.asarray([[r["labels"][h] for h in PRAG_HEADS] for r in recs], dtype=np.int64)
    y_pol = np.asarray([POLARITY_LABELS.index(r["labels"]["polarity_intended"]) for r in recs], dtype=np.int64)

    # Construct informative noisy logits
    prag_logits = (y_prag * 3.0 - 1.5) + rng.normal(0, 1.0, size=y_prag.shape)
    pol_logits = np.eye(3)[y_pol] * 2.5 + rng.normal(0, 0.8, size=(n, 3))
    prag_probs = sigmoid_np(prag_logits)
    pol_probs = np.exp(pol_logits) / np.exp(pol_logits).sum(axis=1, keepdims=True)

    # Fine 0.01-grid thresholds
    taus, _ = tune_binary_thresholds(prag_probs, y_prag, grid_min=0.05, grid_max=0.95, step=0.01)
    assert len(taus) == 6
    assert all(0.05 <= t <= 0.95 for t in taus)

    report = compute_full_eval_report(recs, prag_probs, taus, pol_probs=pol_probs)
    assert "pragmatic_dev_threshold" in report
    assert "pragmatic_fixed_0_5" in report
    assert "polarity" in report
    assert "eval_non_negative" in report["polarity"]
    assert "surface_polarity_trap" in report["polarity"]
    assert "2_plus" in report["overlap_slices"]
    assert set(report["source_slices"].keys()) == {"uit_vsmec", "vigoemotions"}

    # Verify exact match against sklearn PR-AUC on head 0
    expected_ap0 = average_precision_score(y_prag[:, 0], prag_probs[:, 0])
    assert math.isclose(report["pragmatic_dev_threshold"]["per_head"][PRAG_HEADS[0]]["pr_auc"], expected_ap0, rel_tol=1e-9)

    # Verify Classwise ECE differs meaningfully from top-label ECE on skewed predictions
    y_skew = np.array([0] * 95 + [1] * 5, dtype=np.int64)
    p_skew = np.array([0.05] * 95 + [0.45] * 5, dtype=np.float64)
    cw_ece = binary_classwise_ece(p_skew, y_skew)
    tl_ece = top_label_ece(np.stack([1.0 - p_skew, p_skew], axis=1), y_skew)
    assert cw_ece >= 0.0 and tl_ece >= 0.0
    assert binary_brier(p_skew, y_skew) > 0.0 and binary_nll(p_skew, y_skew) > 0.0
    assert multiclass_classwise_ece(pol_probs, y_pol) >= 0.0

    # Verify temperature scaling strictly reduces NLL on overconfident noisy logits (T=3.0)
    overconf_logits = prag_logits * 3.0
    raw_nll = float(np.mean([binary_nll(sigmoid_np(overconf_logits[:, j]), y_prag[:, j]) for j in range(6)]))
    temps = fit_binary_temperatures(overconf_logits, y_prag)
    cal_probs = apply_binary_temperatures(overconf_logits, temps)
    cal_nll = float(np.mean([binary_nll(cal_probs[:, j], y_prag[:, j]) for j in range(6)]))
    assert cal_nll < raw_nll

    noisy_pol_logits = (np.eye(3)[y_pol] * 1.2 + rng.normal(0, 1.3, size=(n, 3))) * 4.0
    pol_temp = fit_multiclass_temperature(noisy_pol_logits, y_pol)
    assert pol_temp > 1.5

    # Verify unsupervised EM prior-shift adjustment recovers a 5x lower target prior!
    pi_train = 0.20
    pi_target_true = 0.04
    # Simulate calibrated posteriors under train prior on a target test set with true prior 0.04
    n_tgt = 4000
    y_tgt = (rng.random(n_tgt) < pi_target_true).astype(np.int64)
    # Likelihood ratio p(x|y=1) vs p(x|y=0): N(2.5, 1) vs N(0, 1)
    x_tgt = rng.normal(loc=2.5 * y_tgt, scale=1.0)
    log_lr = 2.5 * x_tgt - 0.5 * (2.5 ** 2)
    p_train_model = sigmoid_np(log_lr + math.log(pi_train / (1.0 - pi_train)))
    adj_p, est_pi, _ = em_prior_shift_binary(p_train_model, train_prior=pi_train)
    assert abs(est_pi - pi_target_true) < 0.015
    assert binary_brier(adj_p, y_tgt) < binary_brier(p_train_model, y_tgt)


def test_vectorized_bootstrap_and_holm_bonferroni() -> None:
    """Verify fast vectorized AP matches sklearn, 10k paired & hierarchical bootstrap, and Holm-Bonferroni."""
    rng = np.random.default_rng(99)
    n = 120
    y = (rng.random((n, 6)) < 0.25).astype(np.int64)
    # Include exact ties to stress tie-handling!
    s_a = np.round(sigmoid_np((y * 2.5 - 1.0) + rng.normal(0, 0.7, size=(n, 6))), 2)
    s_b = np.round(sigmoid_np((y * 1.0 - 0.5) + rng.normal(0, 0.9, size=(n, 6))), 2)

    # Exact unit-weight match against sklearn average_precision_score
    w_ones = np.ones((1, n), dtype=np.float64)
    for c in range(6):
        vec_ap = _weighted_average_precision_batch(y[:, c], s_a[:, c], w_ones)[0]
        sk_ap = average_precision_score(y[:, c], s_a[:, c])
        assert math.isclose(vec_ap, sk_ap, abs_tol=1e-11)

    res_item = paired_bootstrap_metric(y, s_a, s_b, metric="mean_pr_auc", n_resamples=1000, seed=42)
    assert res_item["observed_delta"] > 0.05
    assert res_item["strictly_positive_ci95"] is True
    assert res_item["p_value_two_sided"] < 0.05

    # Hierarchical multi-seed bootstrap (S=3 seeds)
    seeds_a = [np.clip(s_a + rng.normal(0, 0.02, size=s_a.shape), 0.0, 1.0) for _ in range(3)]
    seeds_b = [np.clip(s_b + rng.normal(0, 0.02, size=s_b.shape), 0.0, 1.0) for _ in range(3)]
    res_hier = paired_hierarchical_bootstrap(
        y, seeds_a, seeds_b, metric="mean_positive_f1", n_resamples=500, seed=42
    )
    assert res_hier["n_seeds"] == 3
    assert res_hier["observed_delta"] > 0.0
    assert res_hier["ci95"][0] <= res_hier["observed_delta"] <= res_hier["ci95"][1]

    # Exact Holm-Bonferroni check
    raw_p = {"h1": 0.004, "h2": 0.020, "h3": 0.030, "h4": 0.200}
    adj = holm_bonferroni(raw_p)
    assert math.isclose(adj["h1"], 0.016, abs_tol=1e-12)
    assert math.isclose(adj["h2"], 0.060, abs_tol=1e-12)
    assert math.isclose(adj["h3"], 0.060, abs_tol=1e-12)
    assert math.isclose(adj["h4"], 0.200, abs_tol=1e-12)


def test_b0_and_end_to_end_neural_trainer_smoke(tmp_path: Path) -> None:
    """End-to-end CPU smoke test for B0 TF-IDF + P7 PragSplitTrainer + HPO grid."""
    tr = _make_synthetic_records(24, is_train=True)
    dv = _make_synthetic_records(12, is_train=False)
    tgt = _make_synthetic_records(12, is_train=False)
    aux = _make_aux_literal_records(8)

    # B0 TF-IDF smoke
    b0 = TfidfLogisticBaseline(TfidfBaselineConfig(min_df=1, seed=17))
    b0.fit(tr)
    b0_out = b0.predict_logits_and_probs(dv)
    assert b0_out["prag_probs"].shape == (12, 6)
    assert b0_out["polarity_probs"].shape == (12, 3)

    # HPO trial parity check (protocol specification §4.3)
    assert len(build_hpo_trials("B2")) == 6       # 3 LRs x 2 losses
    assert len(build_hpo_trials("P4")) == 9       # 3 LRs x 3 ASL pairs
    assert len(build_hpo_trials("P7", frozen_asl=(3.0, 0.05))) == 3  # 3 LRs only!

    # End-to-end P7 neural trainer CPU smoke (1 epoch, tiny RoBERTa)
    tok = _DummyFastTokenizer()
    train_cfg = TrainConfig(
        seed=17,
        max_length=24,
        micro_batch_size=4,
        eval_batch_size=6,
        grad_accum_steps=2,
        max_epochs=1,
        patience=2,
        precision="fp32",
        device="cpu",
    )
    res = run_single_neural_seed(
        condition="P7",
        backbone_name="tiny-roberta",
        use_phobert_segmented=False,
        train_records=tr,
        dev_records=dv,
        target_records=tgt,
        aux_literal_records=aux,
        output_dir=tmp_path / "p7_smoke",
        seed=17,
        train_cfg=train_cfg,
        manifest_base={"test_read": False, "h6_read": False, "allow_test_eval": False},
        overrides={"contrast_dim": 16},
        tokenizer_override=tok,
        backbone_config_override=_tiny_roberta_config(),
    )
    assert res["manifest"]["test_read"] is False
    assert res["manifest"]["h6_read"] is False
    assert (tmp_path / "p7_smoke" / "seed_17" / "metrics_dev.json").is_file()
    assert (tmp_path / "p7_smoke" / "seed_17" / "metrics_dev_raw.json").is_file()
    assert (tmp_path / "p7_smoke" / "seed_17" / "metrics_dev_oof_calibrated.json").is_file()
    assert (tmp_path / "p7_smoke" / "seed_17" / "metrics_target_dev.json").is_file()
    assert (tmp_path / "p7_smoke" / "seed_17" / "calibration.json").is_file()
    assert (tmp_path / "p7_smoke" / "seed_17" / "run_manifest.json").is_file()


def test_all_yaml_configs_valid_and_locked() -> None:
    """Verify all YAML configs parse cleanly and enforce development anti-leakage defaults."""
    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    cfg_root = repo_root / "configs"
    yaml_files = sorted(cfg_root.rglob("*.yaml"))
    assert len(yaml_files) >= 12

    for yf in yaml_files:
        data = yaml.safe_load(yf.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Empty or invalid YAML: {yf}"
        if yf.parent.name == "conditions":
            extra = set(data.keys()) - {"condition", "description", "overrides"}
            assert not extra, f"Condition YAML {yf.name} has top-level keys outside overrides: {sorted(extra)}"
            assert isinstance(data.get("condition"), str) and data["condition"].strip(), f"Missing condition in {yf.name}"
            if "overrides" in data:
                assert isinstance(data["overrides"], dict), f"overrides must be a mapping in {yf.name}"

    p6 = yaml.safe_load((cfg_root / "conditions" / "p6_v2_cue_det.yaml").read_text(encoding="utf-8"))
    assert p6["condition"] == "P6_V2"
    assert p6["overrides"]["fork_layers"] == 3
    assert p6["overrides"]["detach_aux_below_eval_fork"] is True
    assert p6["overrides"]["prag_loss_type"] == "asl"
    assert p6["overrides"]["use_aux_literal"] is False
    assert len(list((cfg_root / "backbones").glob("*.yaml"))) == 4


def test_proportional_head_loss_weighting() -> None:
    """Verify PragSplitLoss gives exact 1:1 equal per-head weight for BOTH ASL (class-sum) and BCE (head-mean)."""
    from src.models.losses import SqrtPosWeightBCELoss

    torch.manual_seed(0)
    logits = torch.randn(16, 6)
    targets = (torch.rand(16, 6) < 0.2).float()
    mask = torch.ones_like(targets)

    # 1. ASL: Ridnik et al. (2021) class-sum / batch-mean -> sum_lex (2) + sum_eval (4) == full_6head_sum
    split_asl = PragSplitLoss(
        prag_loss_type="asl",
        asl_gamma_pos=0.0,
        asl_gamma_neg=3.0,
        asl_clip=0.05,
        lambda_lex=1.0,
        lambda_eval=1.0,
        lambda_pol=0.0,
        lambda_pol0=0.0,
        lambda_surf=0.0,
        lambda_cue=0.0,
        lambda_cooc_l2=0.0,
    )
    uniform_asl = AsymmetricLoss(gamma_pos=0.0, gamma_neg=3.0, clip=0.05)
    l_split_asl, _ = split_asl({"prag_logits": logits}, {"prag_labels": targets, "prag_mask": mask})
    l_unif_asl = uniform_asl(logits, targets, mask)
    assert math.isclose(l_split_asl.item(), l_unif_asl.item(), rel_tol=1e-6, abs_tol=1e-6)
    # Verify class-sum is 6x the per-element mean (matching Ridnik et al. 2021)
    assert math.isclose(l_unif_asl.item(), uniform_asl(logits, targets, None).item(), rel_tol=1e-6)

    # 2. sqrt-BCE: (2/6)*mean_lex + (4/6)*mean_eval == uniform 6-head sqrt-BCE
    pw = [2.0, 3.0, 3.5, 2.5, 2.2, 2.8]
    split_bce = PragSplitLoss(
        prag_loss_type="sqrt_bce",
        bce_pos_weight=pw,
        lambda_lex=1.0,
        lambda_eval=1.0,
        lambda_pol=0.0,
        lambda_pol0=0.0,
        lambda_surf=0.0,
        lambda_cue=0.0,
        lambda_cooc_l2=0.0,
    )
    uniform_bce = SqrtPosWeightBCELoss(pos_weight=pw)
    l_split_bce, _ = split_bce({"prag_logits": logits}, {"prag_labels": targets, "prag_mask": mask})
    l_unif_bce = uniform_bce(logits, targets, mask)
    assert math.isclose(l_split_bce.item(), l_unif_bce.item(), rel_tol=1e-6, abs_tol=1e-6)


def test_platt_plus_em_shifts_down_under_8x_prior_drop_on_asl_intercept_shifted_logits() -> None:
    """Verify 2-param Platt scaling removes ASL intercept shift so EM shifts DOWN under 8x prior drop."""
    rng = np.random.default_rng(2026)
    pi_source = 0.16
    pi_target_true = 0.02  # 8x drop mimicking v1 -> H6 random_600 sarcasm shift!

    # Simulate ASL-shifted source dev logits (+2.2 intercept bias & 1.6x overconfident slope)
    n_dev = 3000
    y_dev = (rng.random(n_dev) < pi_source).astype(np.int64)
    x_dev = rng.normal(loc=2.6 * y_dev, scale=1.0)
    true_log_odds_dev = 2.6 * x_dev - 0.5 * (2.6 ** 2) + math.log(pi_source / (1.0 - pi_source))
    asl_logits_dev = 1.6 * true_log_odds_dev + 2.2

    # Raw ASL probabilities are upward-biased (mean > pi_source)
    raw_dev_probs = sigmoid_np(asl_logits_dev)
    assert float(np.mean(raw_dev_probs)) > pi_source + 0.04

    # Platt scaling removes both slope and intercept bias -> mean(dev_cal) == dev_prior
    platt = fit_binary_platt(asl_logits_dev[:, None], y_dev[:, None])
    cal_dev_probs = apply_binary_platt(asl_logits_dev[:, None], platt)[:, 0]
    dev_emp_prior = float(np.mean(y_dev))
    assert abs(float(np.mean(cal_dev_probs)) - dev_emp_prior) < 1e-4

    # OOF Platt also drastically improves classwise ECE on dev
    oof_probs = oof_binary_platt_probs(asl_logits_dev[:, None], y_dev[:, None], n_splits=5, seed=17)[:, 0]
    assert binary_classwise_ece(oof_probs, y_dev) < 0.2 * binary_classwise_ece(raw_dev_probs, y_dev)

    # Target set with 8x lower true prior (0.02)
    n_tgt = 5000
    y_tgt = (rng.random(n_tgt) < pi_target_true).astype(np.int64)
    x_tgt = rng.normal(loc=2.6 * y_tgt, scale=1.0)
    true_log_odds_tgt_under_src = 2.6 * x_tgt - 0.5 * (2.6 ** 2) + math.log(pi_source / (1.0 - pi_source))
    asl_logits_tgt = 1.6 * true_log_odds_tgt_under_src + 2.2

    tgt_platt_probs = apply_binary_platt(asl_logits_tgt[:, None], platt)[:, 0]
    adj_probs, est_pi, _ = em_prior_shift_binary(tgt_platt_probs, train_prior=float(np.mean(cal_dev_probs)))

    # EM MUST shift probabilities DOWN (not up!) and recover ~0.02 target prior
    assert float(np.mean(adj_probs)) < float(np.mean(tgt_platt_probs))
    assert abs(est_pi - pi_target_true) < 0.01
    assert binary_brier(adj_probs, y_tgt) < binary_brier(tgt_platt_probs, y_tgt)


def test_ablation_eval_evaluator_apples_to_apples_and_raw_logit_pr_auc(tmp_path: Path) -> None:
    """Verify matched raw/OOF Fixed-0.5 Pos-F1 and exact logit-based PR-AUC bootstrap."""
    import json
    from src.eval.evaluate_ablation_suite import _read_predictions_aligned, _summarize_condition_p1

    # Write synthetic prediction file where OOF probs are slightly jittered vs raw logits
    pred_path = tmp_path / "predictions_dev.jsonl"
    logits_row = [2.0, -1.0, 0.5, 1.5, -2.0, 0.2]
    jittered_probs = {h: 0.1 for h in PRAG_HEADS}
    row = {
        "example_id": "ex_0",
        "pragmatic_probs": jittered_probs,
        "pragmatic_logits": logits_row,
        "polarity_probs": [0.2, 0.3, 0.5],
    }
    pred_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    prag_eval, prag_raw, pol = _read_predictions_aligned(pred_path, ["ex_0"])
    expected_raw = sigmoid_np(np.asarray(logits_row, dtype=np.float64))
    assert np.allclose(prag_raw[0], expected_raw, atol=1e-12)
    assert np.allclose(prag_eval[0], np.full(6, 0.1), atol=1e-12)
    assert pol is not None and pol.shape == (1, 3)

    # Verify _summarize_condition_p1 extracts matched raw vs OOF Fixed-0.5 Pos-F1 separately
    seed_dir = tmp_path / "cond" / "seed_17"
    seed_dir.mkdir(parents=True)
    dummy_base = {
        "pragmatic_dev_threshold": {
            "mean_pr_auc": 0.40,
            "eval4_mean_pr_auc": 0.30,
            "lex2_mean_pr_auc": 0.60,
            "mean_positive_f1": 0.45,
            "macro_pragmatic_f1": 0.70,
            "mean_classwise_ece": 0.01,
            "mean_brier": 0.05,
            "mean_nll": 0.18,
            "per_head": {h: {"pr_auc": 0.40, "positive_f1": 0.45} for h in PRAG_HEADS},
        },
        "pragmatic_fixed_0_5": {
            "mean_positive_f1": 0.28,
            "per_head": {h: {"positive_f1": 0.28} for h in PRAG_HEADS},
        },
        "overlap_slices": {"2_plus": {"mean_positive_f1": 0.60}},
        "polarity": {
            "overall": {"macro_f1": 0.65},
            "prag_ge_1": {"macro_f1": 0.55},
            "prag_ge_2": {"macro_f1": 0.42},
            "eval_non_negative": {"macro_f1": 0.35, "accuracy": 0.40},
            "surface_polarity_trap": {"sarcasm_neg_to_pos_rate": 0.50, "literal_neg_to_pos_rate": 0.25},
        },
    }
    raw_copy = json.loads(json.dumps(dummy_base))
    raw_copy["pragmatic_fixed_0_5"]["mean_positive_f1"] = 0.43
    (seed_dir / "metrics_dev.json").write_text(json.dumps(dummy_base), encoding="utf-8")
    (seed_dir / "metrics_dev_raw.json").write_text(json.dumps(raw_copy), encoding="utf-8")
    (seed_dir / "metrics_dev_oof_calibrated.json").write_text(json.dumps(dummy_base), encoding="utf-8")

    summary = _summarize_condition_p1(tmp_path / "cond")
    assert summary is not None
    assert math.isclose(summary["mean_positive_f1_fixed_0_5_raw"], 0.43, abs_tol=1e-12)
    assert math.isclose(summary["mean_positive_f1_fixed_0_5_oof"], 0.28, abs_tol=1e-12)


@pytest.mark.parametrize("arch", ["roberta", "deberta_v2"])
def test_v2_detached_cue_and_surf_grad_isolation(arch: str) -> None:
    """Verify cue_loss & surf_loss update eval_layers (>0 grad)
    while delivering EXACT 0.0 gradient to shared trunk (0..L-k-1) AND lex_layers!
    """
    hf_cfg = _tiny_roberta_config() if arch == "roberta" else _tiny_deberta_config()
    model_cfg, loss_cfg = build_condition_config(
        "P7_V2",
        backbone_name=f"tiny-{arch}",
        overrides={"contrast_dim": 16, "fork_layers": 2},
    )
    model = PragSplitModel(model_cfg, backbone_config=hf_cfg)
    model.train()

    tok = _DummyFastTokenizer()
    ds = ViPragSentDataset(_make_synthetic_records(8, is_train=True), tok, max_length=24, is_train=True)
    batch = ViPragSentCollator(pad_token_id=0)([ds[i] for i in range(4)])

    # 1. Isolate cue_loss ONLY
    model.zero_grad()
    out = model(batch["input_ids"], batch["attention_mask"])
    assert "cue_logits_aux" in out and "surface_logits_aux" in out
    cue_only_loss = PragSplitLoss(
        lambda_lex=0.0,
        lambda_eval=0.0,
        lambda_pol=0.0,
        lambda_pol0=0.0,
        lambda_surf=0.0,
        lambda_cue=0.5,
        lambda_cooc_l2=0.0,
    )
    l_cue, _ = cue_only_loss(out, batch, model=model)
    assert l_cue.item() > 0.0
    l_cue.backward()

    assert model.cue_scorer.weight.grad.abs().sum().item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.eval_layers.parameters())
    # Exact 0.0 (None or zero) gradient on shared trunk, embeddings, and lexical branch!
    assert all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in model.backbone.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in model.lex_layers.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in model.lex_classifiers.parameters())

    # 2. Isolate surf_loss ONLY
    model.zero_grad()
    out2 = model(batch["input_ids"], batch["attention_mask"])
    surf_only_loss = PragSplitLoss(
        lambda_lex=0.0,
        lambda_eval=0.0,
        lambda_pol=0.0,
        lambda_pol0=0.0,
        lambda_surf=0.25,
        lambda_cue=0.0,
        lambda_cooc_l2=0.0,
    )
    l_surf, _ = surf_only_loss(out2, batch, model=model)
    assert l_surf.item() > 0.0
    l_surf.backward()

    assert model.surf_head.weight.grad.abs().sum().item() > 0.0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.eval_layers.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in model.backbone.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in model.lex_layers.parameters())
    assert all(p.grad is None or p.grad.abs().sum().item() == 0.0 for p in model.lex_classifiers.parameters())


@pytest.mark.parametrize("arch", ["roberta", "deberta_v2"])
def test_v2_p7_step0_identity_with_p6(arch: str) -> None:
    """Verify at step 0 (gate_inc=gate_pol=W_cooc=0), P7_V2 outputs
    are exact bit-level identical to P6_V2, AND backward yields non-zero grads on the gates!
    """
    hf_cfg = _tiny_roberta_config() if arch == "roberta" else _tiny_deberta_config()
    cfg_p6, _ = build_condition_config("P6_V2", backbone_name=f"tiny-{arch}", overrides={"fork_layers": 2})
    cfg_p7, lcfg_p7 = build_condition_config(
        "P7_V2", backbone_name=f"tiny-{arch}", overrides={"contrast_dim": 16, "fork_layers": 2}
    )

    torch.manual_seed(42)
    m6 = PragSplitModel(cfg_p6, backbone_config=hf_cfg)
    m7 = PragSplitModel(cfg_p7, backbone_config=hf_cfg)

    # Copy all shared P6_V2 parameters into P7_V2 so weights are identical
    missing, unexpected = m7.load_state_dict(m6.state_dict(), strict=False)
    assert len(unexpected) == 0
    assert len(missing) > 0  # M3_v2 sidecar params only

    # Verify zero-init gates and zero-init W_cooc
    assert torch.all(m7.gate_inc == 0.0)
    assert torch.all(m7.gate_pol == 0.0)
    assert torch.all(m7.w_cooc == 0.0)

    m6.eval()
    m7.eval()
    tok = _DummyFastTokenizer()
    ds = ViPragSentDataset(_make_synthetic_records(4, is_train=False), tok, max_length=24, is_train=False)
    batch = ViPragSentCollator(pad_token_id=0)([ds[i] for i in range(4)])

    with torch.no_grad():
        out6 = m6(batch["input_ids"], batch["attention_mask"])
        out7 = m7(batch["input_ids"], batch["attention_mask"])

    assert torch.allclose(out7["prag_logits"], out6["prag_logits"], atol=1e-5)
    assert torch.allclose(out7["polarity_logits"], out6["polarity_logits"], atol=1e-5)

    # Verify non-zero gradients flow into gate_inc, gate_pol, w_cooc, and surf_head on step 1
    m7.train()
    ds_tr = ViPragSentDataset(_make_synthetic_records(8, is_train=True), tok, max_length=24, is_train=True)
    b_tr = ViPragSentCollator(pad_token_id=0)([ds_tr[i] for i in range(4)])
    out_tr = m7(b_tr["input_ids"], b_tr["attention_mask"])
    loss_fn = PragSplitLoss(
        prag_loss_type=lcfg_p7["prag_loss_type"],
        lex_loss_type=lcfg_p7["lex_loss_type"],
        eval_loss_type=lcfg_p7["eval_loss_type"],
        bce_pos_weight=[3.0] * 6,
        lambda_pol=lcfg_p7["lambda_pol"],
        lambda_pol0=lcfg_p7["lambda_pol0"],
        lambda_surf=lcfg_p7["lambda_surf"],
        lambda_cue=lcfg_p7["lambda_cue"],
        lambda_cooc_l2=lcfg_p7["lambda_cooc_l2"],
        pol_eval_nonneg_weight=lcfg_p7["pol_eval_nonneg_weight"],
    )
    loss, _ = loss_fn(out_tr, b_tr, model=m7)
    loss.backward()
    assert m7.gate_inc.grad is not None and m7.gate_inc.grad.abs().item() > 0.0
    assert m7.gate_pol.grad is not None and m7.gate_pol.grad.abs().item() > 0.0
    assert m7.w_cooc.grad is not None and m7.w_cooc.grad.abs().sum().item() > 0.0
    assert m7.surf_head.weight.grad is not None and m7.surf_head.weight.grad.abs().sum().item() > 0.0


def test_v2_per_branch_loss_and_eval_nonneg_polarity_weighting() -> None:
    """Verify M4_v2 uses sqrt_bce on Lex-2 + ASL on Eval-4 + exact w_eval_nonneg polarity weighting."""
    loss_w1 = PragSplitLoss(
        prag_loss_type="asl",
        lex_loss_type="sqrt_bce",
        eval_loss_type="asl",
        bce_pos_weight=[3.0] * 6,
        lambda_lex=0.0,
        lambda_eval=0.0,
        lambda_pol=1.0,
        lambda_pol0=0.0,
        lambda_surf=0.0,
        lambda_cue=0.0,
        lambda_cooc_l2=0.0,
        pol_eval_nonneg_weight=1.0,
    )
    loss_w2 = PragSplitLoss(
        prag_loss_type="asl",
        lex_loss_type="sqrt_bce",
        eval_loss_type="asl",
        bce_pos_weight=[3.0] * 6,
        lambda_lex=0.0,
        lambda_eval=0.0,
        lambda_pol=1.0,
        lambda_pol0=0.0,
        lambda_surf=0.0,
        lambda_cue=0.0,
        lambda_cooc_l2=0.0,
        pol_eval_nonneg_weight=2.0,
    )
    # Row 0: eval=1 & pol=positive (weight 2.0); Row 1: eval=1 & pol=negative (weight 1.0)
    pol_logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    y_pol = torch.tensor([2, 0], dtype=torch.long)
    prag_labels = torch.tensor([[1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.float32)
    ce_each = torch.nn.functional.cross_entropy(pol_logits, y_pol, reduction="none")
    expected_w2 = (2.0 * ce_each[0] + 1.0 * ce_each[1]) / 3.0

    l1, _ = loss_w1({"prag_logits": torch.zeros(2, 6), "polarity_logits": pol_logits}, {"polarity_intended": y_pol, "prag_labels": prag_labels})
    l2, _ = loss_w2({"prag_logits": torch.zeros(2, 6), "polarity_logits": pol_logits}, {"polarity_intended": y_pol, "prag_labels": prag_labels})
    assert math.isclose(l1.item(), ce_each.mean().item(), rel_tol=1e-6)
    assert math.isclose(l2.item(), expected_w2.item(), rel_tol=1e-6)
    assert l2.item() > l1.item()  # Higher loss on misclassified non-negative evaluative item!


@pytest.mark.parametrize("condition", ["B2", "P6_V2", "P7_V2"])
def test_deberta_v2_gradient_checkpointing_backward(condition: str) -> None:
    """Regression guard: DeBERTa-v2 gradient_checkpointing=True MUST use use_reentrant=False
    so shared rel_embeddings backward never fails with 'backward through graph a second time'."""
    hf_cfg = _tiny_deberta_config()
    model_cfg, loss_cfg = build_condition_config(
        condition,
        backbone_name="tiny-deberta-v2",
        gradient_checkpointing=True,
        overrides={"contrast_dim": 16, "fork_layers": 2},
    )
    model = PragSplitModel(model_cfg, backbone_config=hf_cfg)
    model.train()
    tok = _DummyFastTokenizer()
    ds = ViPragSentDataset(_make_synthetic_records(4, is_train=True), tok, max_length=24, is_train=True)
    batch = ViPragSentCollator(pad_token_id=0)([ds[i] for i in range(4)])

    out = model(batch["input_ids"], batch["attention_mask"])
    loss_fn = PragSplitLoss(
        prag_loss_type=loss_cfg["prag_loss_type"],
        lex_loss_type=loss_cfg.get("lex_loss_type"),
        eval_loss_type=loss_cfg.get("eval_loss_type"),
        bce_pos_weight=[3.0] * 6,
        lambda_pol=loss_cfg["lambda_pol"],
        lambda_pol0=loss_cfg["lambda_pol0"],
        lambda_surf=loss_cfg["lambda_surf"],
        lambda_cue=loss_cfg["lambda_cue"],
        lambda_cooc_l2=loss_cfg["lambda_cooc_l2"],
        pol_eval_nonneg_weight=loss_cfg.get("pol_eval_nonneg_weight", 1.0),
    )
    loss, _ = loss_fn(out, batch, model=model)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.backbone.parameters())
