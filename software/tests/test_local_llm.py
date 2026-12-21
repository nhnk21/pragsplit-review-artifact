"""CPU unit tests for zero-API local open-weight LLM runner (src/eval/run_local_llm.py)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.run_local_llm import (
    assert_llm_safe_input_path,
    build_chat_messages,
    hydrate_exemplar_texts,
    parse_llm_json_output,
    score_predictions,
    select_stratified_subset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dev_guard_blocks_heldout_paths():
    for bad in [
        "data_dev/v1/test.jsonl",
        "data_dev/h6/h6_random_600_gold.jsonl",
        "data_external/besstie/sealed_test.jsonl",
        "data_external/viisa/sealed_eval.jsonl",
    ]:
        with pytest.raises(PermissionError):
            assert_llm_safe_input_path(bad, allow_test_eval=False)

    # Allowed dev path passes
    ok = assert_llm_safe_input_path("data_dev/p1_v1_dev/dev.jsonl", allow_test_eval=False)
    assert ok.name == "dev.jsonl"


def test_build_chat_messages_all_modes(tmp_path):
    vi_cfg = json.loads((REPO_ROOT / "configs/llm_prompts/vi_pragmatic_prompts_v2.json").read_text(encoding="utf-8"))
    en_cfg = json.loads((REPO_ROOT / "configs/llm_prompts/en_besstie_prompts_v2.json").read_text(encoding="utf-8"))

    # License compliance: prompt JSON stores IDs + labels only, never inline corpus text
    for ex in vi_cfg["eight_shot"]["exemplars"]:
        assert "text" not in ex and "example_id" in ex and "output" in ex

    with pytest.raises(ValueError, match="exemplar-source-jsonl"):
        build_chat_messages(vi_cfg, "eight_shot", "Synthetic test comment.")

    mock_src = tmp_path / "train.jsonl"
    mock_rows = [
        {"example_id": ex["example_id"], "text": f"Synthetic exemplar text {idx}"}
        for idx, ex in enumerate(vi_cfg["eight_shot"]["exemplars"])
    ]
    mock_src.write_text("\n".join(json.dumps(r) for r in mock_rows) + "\n", encoding="utf-8")
    ex_texts = hydrate_exemplar_texts(vi_cfg, mock_src)

    m_zero = build_chat_messages(vi_cfg, "zero_shot", "Synthetic test comment.")
    assert len(m_zero) == 2 and m_zero[0]["role"] == "system" and "Synthetic test comment." in m_zero[1]["content"]

    m_eight = build_chat_messages(vi_cfg, "eight_shot", "Synthetic test comment.", exemplar_texts=ex_texts)
    # 1 system + 8*(user+assistant) + 1 final user = 18 messages
    assert len(m_eight) == 18
    assert m_eight[1]["role"] == "user" and m_eight[2]["role"] == "assistant"
    assert "Synthetic exemplar text 0" in m_eight[1]["content"]
    assert json.loads(m_eight[2]["content"])["sarcasm"] == 1

    m_pmp = build_chat_messages(vi_cfg, "pmp", "Synthetic test comment.")
    assert len(m_pmp) == 2 and "surface_polarity" in m_pmp[1]["content"]

    m_bes = build_chat_messages(en_cfg, "pmp", "Yeah right, brilliant service mate.")
    assert len(m_bes) == 2 and "sarcasm" in m_bes[1]["content"]


def test_benchmark_efficiency_exemplar_hydration(tmp_path):
    import importlib.util
    vi_cfg = json.loads((REPO_ROOT / "configs/llm_prompts/vi_pragmatic_prompts_v2.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("bench_eff", REPO_ROOT / "scripts/benchmark_efficiency.py")
    assert spec is not None and spec.loader is not None
    # Verify CLI & helper exist and hydrate ID-only eight-shot exemplars cleanly
    src = (REPO_ROOT / "scripts/benchmark_efficiency.py").read_text(encoding="utf-8")
    assert "--exemplar-source-jsonl" in src and "_resolve_exemplar_texts" in src
    mock_src = tmp_path / "train.jsonl"
    mock_rows = [
        {"example_id": ex["example_id"], "text": f"Synthetic benchmark exemplar {idx}"}
        for idx, ex in enumerate(vi_cfg["eight_shot"]["exemplars"])
    ]
    mock_src.write_text("\n".join(json.dumps(r) for r in mock_rows) + "\n", encoding="utf-8")
    ex_texts = hydrate_exemplar_texts(vi_cfg, mock_src)
    msgs = build_chat_messages(vi_cfg, "eight_shot", "Synthetic test comment.", exemplar_texts=ex_texts)
    assert len(msgs) == 18 and "Synthetic benchmark exemplar 0" in msgs[1]["content"]


def test_parse_llm_json_output_tiers():
    # Tier 1: strict_json
    raw1 = '{"implicit": 1, "sarcasm": 1, "irony": 0, "idiom": 0, "code_switch": 0, "mocking": 1, "polarity_intended": "negative"}'
    po, tier = parse_llm_json_output(raw1, task="vi_pragmatic")
    assert tier == "strict_json" and po is not None and po["sarcasm"] == 1 and po["polarity_intended"] == "negative"

    # Tier 2: markdown-fenced + preamble PMP JSON
    raw2 = (
        'Kết quả phân tích:\n```json\n'
        '{"surface_polarity": "positive", "cue_evidence": "quá xuất sắc", "incongruity_check": "khen để chê", '
        '"implicit": 1, "sarcasm": 1, "irony": 1, "idiom": 0, "code_switch": 0, "mocking": 0, "polarity_intended": "negative"}\n```'
    )
    po2, tier2 = parse_llm_json_output(raw2, task="vi_pragmatic")
    assert tier2 == "extracted_json" and po2 is not None and po2["irony"] == 1

    # Tier 3: regex fallback on truncated closing brace
    raw3 = '{"implicit": 0, "sarcasm": 0, "irony": 0, "idiom": 1, "code_switch": 0, "mocking": 0, "polarity_intended": "positive"'
    po3, tier3 = parse_llm_json_output(raw3, task="vi_pragmatic")
    assert tier3 == "regex_fallback" and po3 is not None and po3["idiom"] == 1 and po3["polarity_intended"] == "positive"

    # BESSTIE & ViISA parsing
    pb, tb = parse_llm_json_output('{"sentiment": "positive", "sarcasm": 0}', task="besstie")
    assert tb == "strict_json" and pb == {"sentiment": "positive", "sarcasm": 0}
    pv, tv = parse_llm_json_output('{"polarity": "negative"}', task="viisa")
    assert tv == "strict_json" and pv == {"polarity": "negative"}

    # Failed parse
    pf, tf = parse_llm_json_output("Xin lỗi tôi không chắc chắn.", task="vi_pragmatic")
    assert tf == "failed" and pf is None


def test_stratified_subset_and_scoring():
    records = []
    for i in range(40):
        is_sarc = 1 if i < 6 else 0
        is_eval_pos = 1 if (6 <= i < 12) else 0
        records.append(
            {
                "example_id": f"ex_{i}",
                "text": f"text {i}",
                "dataset": "vigo",
                "labels": {
                    "implicit": 1 if i < 6 else 0,
                    "sarcasm": 1 if i < 6 else 0,
                    "irony": 1 if (2 <= i < 8) else 0,
                    "idiom": 1 if (12 <= i < 16) else 0,
                    "code_switch": 1 if (16 <= i < 20) else 0,
                    "mocking": is_eval_pos,
                    "polarity_intended": "positive" if is_eval_pos else ("negative" if is_sarc else "neutral"),
                },
            }
        )
    sub = select_stratified_subset(records, max_samples=20, task="vi_pragmatic", seed=17)
    assert len(sub) == 20
    assert sum(r["labels"]["sarcasm"] for r in sub) >= 1
    assert sum(r["labels"]["mocking"] for r in sub) >= 1

    preds = [{**r["labels"]} for r in sub]
    tiers = ["strict_json"] * len(sub)
    scored = score_predictions(sub, preds, tiers, task="vi_pragmatic")
    assert scored["parse_stats"]["strict_json_rate"] == 1.0
    assert scored["eval_report"]["pragmatic_fixed_0_5"]["mean_positive_f1"] > 0.99


def test_nested_besstie_and_viisa_scoring():
    bes_rows = [
        {"example_id": "b1", "variety": "en-AU", "source": "google", "labels": {"sarcasm": 1, "sentiment": 0, "polarity_intended": "negative"}},
        {"example_id": "b2", "variety": "en-UK", "source": "reddit", "labels": {"sarcasm": 0, "sentiment": 1, "polarity_intended": "positive"}},
    ]
    bes_preds = [{"sentiment": "negative", "sarcasm": 1}, {"sentiment": "positive", "sarcasm": 0}]
    res_b = score_predictions(bes_rows, bes_preds, ["strict_json", "strict_json"], task="besstie")
    assert res_b["eval_report"]["sentiment_macro_f1"] == 1.0
    assert res_b["eval_report"]["sarcasm_positive_f1"] == 1.0

    viisa_rows = [
        {"example_id": "v1", "labels": {"polarity_binary": "negative"}},
        {"example_id": "v2", "labels": {"polarity_binary": "positive"}},
    ]
    viisa_preds = [{"polarity": "negative"}, {"polarity": "positive"}]
    res_v = score_predictions(viisa_rows, viisa_preds, ["strict_json", "strict_json"], task="viisa")
    assert res_v["eval_report"]["macro_f1"] == 1.0
