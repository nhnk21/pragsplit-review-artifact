"""Unit tests for held-out multi-tier evaluator (100% synthetic/in-memory, zero sealed file reads)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.constants import PRAG_HEADS
from src.eval.heldout_evaluator import (
    assert_heldout_unlocked,
    evaluate_3way_polarity_retention,
    evaluate_h6_dual_slice,
    evaluate_v1_test_frozen,
    evaluate_viisa_3to2,
)


def test_heldout_guard_blocks_all_sealed_paths() -> None:
    for p in (
        "data_heldout/v1_test_full.jsonl",
        "data_external/viisa/sealed_eval.jsonl",
        "data_external/besstie/sealed_test.jsonl",
        "h6_out_of_source/h6.jsonl",
        "v1/test.jsonl",
    ):
        with pytest.raises(PermissionError):
            assert_heldout_unlocked(p, confirm_heldout_eval=False)
        assert assert_heldout_unlocked(p, confirm_heldout_eval=True).as_posix().endswith(".jsonl")


def test_viisa_locked_3to2_rule_exact() -> None:
    # Row 0: l_pos > l_neg even though neutral is highest -> MUST predict positive (1)!
    # Row 1: l_neg > l_pos -> MUST predict negative (0)
    # Row 2: l_pos > l_neg -> positive (1)
    # Row 3: l_neg > l_pos -> negative (0)
    logits = np.array(
        [
            [0.0, 5.0, 1.0],
            [2.0, 0.0, -1.0],
            [-1.0, 0.0, 2.0],
            [1.0, 4.0, 0.0],
        ],
        dtype=np.float64,
    )
    y = np.array([1, 0, 1, 0], dtype=np.int64)
    rep = evaluate_viisa_3to2(logits, y, pol_temperature=1.0)
    assert rep["binary_macro_f1"] == 1.0
    assert rep["positive_implicit_hits"] == 2 and rep["n_pos"] == 2
    assert rep["positive_implicit_recall"] == 1.0
    assert rep["roc_auc"] == 1.0
    assert math.isclose(rep["argmax_neutral_abstention_rate"], 0.5, rel_tol=1e-6)
    assert rep["raw_p_neutral_mean"] > 0.4


def test_3way_polarity_retention_exact() -> None:
    logits = np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]], dtype=np.float64)
    y = np.array([0, 1, 2], dtype=np.int64)
    rep = evaluate_3way_polarity_retention(logits, y)
    assert rep["macro_f1"] == 1.0
    assert rep["accuracy"] == 1.0


def test_h6_dual_slice_and_v1_test_frozen() -> None:
    rng = np.random.default_rng(17)
    recs = []
    for i in range(20):
        subset = "random_600" if i < 10 else "challenge_400"
        stratum = "short_le15" if i % 2 == 0 else "long_gt30"
        lbls = {h: int((i + j) % 5 == 0) for j, h in enumerate(PRAG_HEADS)}
        lbls["polarity_intended"] = ["negative", "neutral", "positive"][i % 3]
        lbls["surface_polarity"] = "positive" if i % 4 == 0 else None
        # Test nested meta.length_stratum matching split preparation schema
        recs.append({"example_id": f"e{i}", "subset": subset, "meta": {"length_stratum": stratum}, "labels": lbls})

    z_prag = rng.normal(0.0, 1.0, size=(20, 6))
    # Make random_600 strongly negative and challenge_400 positive-shifted to verify independent per-stream EM!
    z_prag[:10, :] -= 2.5
    z_prag[10:, :] += 1.0
    z_pol = rng.normal(0.0, 1.0, size=(20, 3))
    thrs = {h: 0.5 for h in PRAG_HEADS}
    priors = {h: 0.15 for h in PRAG_HEADS}

    h6 = evaluate_h6_dual_slice(recs, z_prag, z_pol, platt_params=None, dev_thresholds=thrs, source_priors=priors)
    assert h6["random_600"]["n"] == 10 and h6["challenge_400"]["n"] == 10
    assert h6["random_600"]["is_natural_rate"] is True
    assert h6["random_600"]["per_head"]["sarcasm"]["low_support_warning"] is True
    assert set(h6["length_strata"].keys()) == {"short_le15", "long_gt30"}
    # Independent per-stream EM must estimate much lower target prior on random_600 than challenge_400!
    assert h6["em_estimated_target_priors"]["random_600"]["sarcasm"] < h6["em_estimated_target_priors"]["challenge_400"]["sarcasm"]

    v1 = evaluate_v1_test_frozen(recs, z_prag, z_pol, platt_params=None, dev_thresholds=thrs)
    assert v1["n"] == 20 and "polarity" in v1


def test_tier1_h4_sandbox_firewall_and_resolution(tmp_path) -> None:
    from src.train.run_experiment import resolve_sandbox_paths

    with pytest.raises(PermissionError):
        resolve_sandbox_paths(tmp_path, "tier1_h4_vigo_to_vsmec", allow_test_eval=False)
    with pytest.raises(PermissionError):
        resolve_sandbox_paths(tmp_path, "tier1_h4_vsmec_to_vigo", allow_test_eval=False)

    paths = resolve_sandbox_paths(tmp_path, "tier1_h4_vigo_to_vsmec", allow_test_eval=True)
    assert paths["train"] == tmp_path / "tier1_h4_test" / "vigo_to_vsmec" / "train.jsonl"
    assert paths["dev"] == tmp_path / "tier1_h4_test" / "vigo_to_vsmec" / "val.jsonl"
    assert paths["target_dev"] == tmp_path / "tier1_h4_test" / "vigo_to_vsmec" / "test.jsonl"


def test_eval_heldout_checkpoint_firewall_and_e2e_synthetic(tmp_path) -> None:
    import json
    import torch
    from transformers import XLMRobertaConfig
    from scripts.eval_heldout_checkpoint import evaluate_checkpoint_heldout
    from src.models.baselines import build_condition_config
    from src.models.pragsplit import PragSplitModel

    # 1. Firewall check before any file read
    with pytest.raises(PermissionError):
        evaluate_checkpoint_heldout(
            run_dir=tmp_path / "missing",
            data_heldout_dir=tmp_path / "data_heldout",
            data_external_dir=tmp_path / "data_external",
            output_dir=tmp_path / "out",
            confirm_heldout_eval=False,
        )

    # 2. Synthetic end-to-end checkpoint reload + Tier 2/3B/3C/4 eval (tiny XLM-R 4-layer config)
    bb_cfg = XLMRobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    model_cfg, _ = build_condition_config("P7_V2", "FacebookAI/xlm-roberta-large", overrides={"fork_layers": 2})
    model = PragSplitModel(model_cfg, backbone_config=bb_cfg)

    run_dir = tmp_path / "run_seed17"
    run_dir.mkdir()
    torch.save(model.state_dict(), run_dir / "best_model.pt")
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "condition": "P7_V2",
                "backbone_name": "FacebookAI/xlm-roberta-large",
                "seed": 17,
                "use_phobert_segmented": False,
                "model_config": model_cfg.to_dict(),
                "train_config": {"max_length": 24, "precision": "fp32"},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "calibration.json").write_text(
        json.dumps(
            {
                "use_platt_calibration": True,
                "prag_platt_params": [{"a": 1.0, "b": 0.0} for _ in PRAG_HEADS],
                "polarity_temperature": 1.0,
                "dev_thresholds_fine_0_01": {h: 0.5 for h in PRAG_HEADS},
                "source_cal_priors": [0.15 for _ in PRAG_HEADS],
            }
        ),
        encoding="utf-8",
    )

    class _DummyTok:
        is_fast = True
        pad_token_id = 1
        cls_token_id = 0
        sep_token_id = 2
        all_special_ids = [0, 1, 2]

        def __call__(self, text: str, truncation: bool = True, max_length: int = 24, return_offsets_mapping: bool = False, **kwargs):
            words = text.split()[: max_length - 2]
            ids = [0] + [(abs(hash(w)) % 200) + 10 for w in words] + [2]
            out = {"input_ids": ids, "attention_mask": [1] * len(ids)}
            if return_offsets_mapping:
                out["offset_mapping"] = [(0, 0)] + [(1, 2)] * len(words) + [(0, 0)]
            return out

    def _dump(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    p3 = tmp_path / "data_heldout"
    ext = tmp_path / "data_external"
    prag_rows = [
        {
            "example_id": f"ex_{i}",
            "text": f"cau noi thu {i} rat hay qua troi",
            "meta": {"length_stratum": "short_le15"},
            "labels": {
                **{h: int((i + j) % 3 == 0) for j, h in enumerate(PRAG_HEADS)},
                "polarity_intended": ["negative", "neutral", "positive"][i % 3],
                "surface_polarity": None,
            },
        }
        for i in range(6)
    ]
    _dump(p3 / "tier2_h6" / "h6_random_600.jsonl", prag_rows[:3])
    _dump(p3 / "tier2_h6" / "h6_challenge_400.jsonl", prag_rows[3:])
    _dump(p3 / "tier4_v1_test" / "v1_test_full.jsonl", prag_rows)
    _dump(p3 / "tier4_v1_test" / "v1_test_clean.jsonl", prag_rows[:4])
    _dump(
        ext / "viisa" / "sealed_eval.jsonl",
        [
            {"example_id": f"v_{i}", "text": f"san pham {i} dep lam", "labels": {"polarity_binary": "positive" if i % 2 else "negative"}}
            for i in range(4)
        ],
    )
    _dump(
        ext / "uit_vsfc" / "sealed_test_clean_vs_v1.jsonl",
        [
            {"example_id": f"u_{i}", "text": f"thay giang {i} de hieu", "labels": {"polarity_intended": ["negative", "neutral", "positive"][i % 3]}}
            for i in range(6)
        ],
    )

    out_dir = tmp_path / "eval_out"
    res = evaluate_checkpoint_heldout(
        run_dir=run_dir,
        data_heldout_dir=p3,
        data_external_dir=ext,
        output_dir=out_dir,
        confirm_heldout_eval=True,
        batch_size=4,
        tokenizer_override=_DummyTok(),
        backbone_config_override=bb_cfg,
        device_override=torch.device("cpu"),
    )
    assert set(res["summary"].keys()) == {
        "tier2_h6",
        "tier3b_viisa",
        "tier3c_uit_vsfc_clean",
        "tier4_v1_test",
        "tier4_v1_test_clean",
    }
    pred_v1 = [json.loads(l) for l in (out_dir / "predictions_v1_test.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(pred_v1) == 6 and "cue_attn" in pred_v1[0] and len(pred_v1[0]["cue_attn"]) > 0

