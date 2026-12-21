"""Verify SHA-256 checksums, split counts, non-empty summaries, and zero-raw-text compliance."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

VI_DIACRITIC_RE = re.compile(r"[\u00C0-\u024F\u1E00-\u1EFF]")

FORBIDDEN_TEXT_KEYS = {
    "text",
    "text_phobert",
    "text_phobert_segmented",
    "train_text",
    "eval_text",
    "rationale",
    "teacher_rationale",
    "top_10_faithful_examples",
    "bottom_5_examples",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_no_text_keys(obj: Any, where: str) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_TEXT_KEYS:
                raise AssertionError(f"Forbidden raw-text key {k!r} found in {where}")
            check_no_text_keys(v, where)
    elif isinstance(obj, list):
        for item in obj:
            check_no_text_keys(item, where)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    checksums_path = root / "CHECKSUMS.sha256"
    assert checksums_path.is_file(), f"Missing {checksums_path}"
    assert (root / "LICENSE").is_file(), "Missing LICENSE"
    assert (root / "ANNOTATION_RUBRIC.md").is_file(), "Missing ANNOTATION_RUBRIC.md"
    for md_p in sorted(root.glob("*.md")):
        m_vi_md = VI_DIACRITIC_RE.search(md_p.read_text(encoding="utf-8"))
        assert m_vi_md is None, f"Vietnamese diacritic {m_vi_md.group(0)!r} found in {md_p.name}"

    # 1. Verify every SHA-256 checksum
    n_checked = 0
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        target = root / rel.strip()
        assert target.is_file(), f"Missing file listed in CHECKSUMS.sha256: {rel}"
        actual = sha256_file(target)
        assert actual == expected, f"Checksum mismatch on {rel}: expected {expected}, got {actual}"
        n_checked += 1

    # 2. Verify zero forbidden raw-text keys AND zero Vietnamese diacritics across manifests, results_summary, & predictions_replay
    for folder in ("manifests", "results_summary", "predictions_replay"):
        fdir = root / folder
        if not fdir.is_dir():
            continue
        for p in sorted(fdir.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix == ".npz":
                continue
            raw_text = p.read_text(encoding="utf-8")
            m_vi = VI_DIACRITIC_RE.search(raw_text)
            assert m_vi is None, f"Vietnamese diacritic {m_vi.group(0)!r} found in {p.relative_to(root)}"
            if p.suffix == ".json":
                check_no_text_keys(json.loads(raw_text), str(p.relative_to(root)))
            elif p.suffix == ".jsonl":
                for i, line in enumerate(raw_text.splitlines(), 1):
                    if line.strip():
                        check_no_text_keys(json.loads(line), f"{p.relative_to(root)}:{i}")

    # 2b. Verify predictions_replay/ manifest SHA-256s and zero diacritics in any .npz string array
    pr_man_p = root / "predictions_replay/manifest.json"
    if pr_man_p.is_file():
        pr_man = json.loads(pr_man_p.read_text(encoding="utf-8"))
        for _, fmeta in (pr_man.get("files") or {}).items():
            fp = root / "predictions_replay" / fmeta["file"]
            assert fp.is_file(), f"Missing predictions_replay archive: {fmeta['file']}"
            assert sha256_file(fp) == fmeta["sha256"], f"SHA-256 mismatch on predictions_replay/{fmeta['file']}"
            try:
                import numpy as _np
                with _np.load(fp, allow_pickle=False) as z:
                    for k in z.files:
                        assert VI_DIACRITIC_RE.search(k) is None, f"Diacritic in npz key {k!r}"
                        arr = z[k]
                        if arr.dtype.kind in ("U", "S"):
                            txt = " ".join(str(x) for x in arr.tolist())
                            assert VI_DIACRITIC_RE.search(txt) is None, f"Diacritic in npz string array {fmeta['file']}:{k}"
            except ImportError:
                pass

    # 3. Verify exact canonical split & dedup counts
    v1_rows = [json.loads(l) for l in (root / "manifests/v1_splits.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(v1_rows) == 12622, f"Expected 12622 v1 rows, got {len(v1_rows)}"
    assert sum(1 for r in v1_rows if r["split"] == "train") == 8412
    assert sum(1 for r in v1_rows if r["split"] == "train" and r.get("in_dev_deduped_train")) == 8352
    assert sum(1 for r in v1_rows if r["split"] == "dev") == 2104
    assert sum(1 for r in v1_rows if r["split"] == "test") == 2106
    assert sum(1 for r in v1_rows if r["split"] == "test" and r.get("in_v1_test_clean")) == 2047

    v1_ded = json.loads((root / "manifests/v1_dedup_exclusions.json").read_text(encoding="utf-8"))
    assert v1_ded["v1_train_vs_dev"]["removed_count"] == 60
    assert v1_ded["v1_test_clean_exclusions"]["n_removed"] == 59

    h6_rows = [json.loads(l) for l in (root / "manifests/h6_splits.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(h6_rows) == 1000, f"Expected 1000 H6 rows, got {len(h6_rows)}"
    assert sum(1 for r in h6_rows if r["subset"] == "h6_random_600") == 600
    assert sum(1 for r in h6_rows if r["subset"] == "h6_challenge_400") == 400

    h4 = json.loads((root / "manifests/h4_bidirectional_splits.json").read_text(encoding="utf-8"))
    assert len(h4["vigo_to_vsmec"]["train_ids"]) == 6207
    assert len(h4["vigo_to_vsmec"]["val_ids"]) == 1104
    assert len(h4["vigo_to_vsmec"]["test_ids"]) == 629
    assert len(h4["vsmec_to_vigo"]["train_ids"]) == 2665
    assert len(h4["vsmec_to_vigo"]["val_ids"]) == 471
    assert len(h4["vsmec_to_vigo"]["test_ids"]) == 1477

    ext = json.loads((root / "manifests/external_splits.json").read_text(encoding="utf-8"))
    assert ext["besstie"]["n_train"] == 7515
    assert ext["besstie"]["n_dev"] == 1330
    assert ext["besstie"]["n_test"] == 1211
    assert ext["viisa"]["n_eval"] == 302
    assert ext["uit_vsfc"]["n_clean_test"] == 3164
    assert ext["uit_vsmec"]["n_clean_test"] == 690
    # Verify every external record carries non-empty canonical labels and text_sha256
    for sec, rec_key in (
        ("besstie", "test_records"),
        ("viisa", "eval_records"),
        ("uit_vsfc", "clean_test_records"),
        ("uit_vsmec", "clean_test_records"),
    ):
        recs = ext[sec][rec_key]
        assert len(recs) > 0 and isinstance(recs[0].get("labels"), dict) and len(recs[0]["labels"]) > 0
        assert isinstance(recs[0].get("text_sha256"), str) and len(recs[0]["text_sha256"]) == 64

    cue_off = json.loads((root / "manifests/v1_test_eval_cue_offsets.json").read_text(encoding="utf-8"))
    assert cue_off.get("evaluation_only") is True and cue_off.get("n_cued") == 552 and len(cue_off["items"]) == 552

    prov = json.loads((root / "manifests/protocol_freeze_provenance.json").read_text(encoding="utf-8"))
    for rel_mf, exp_sha in prov["split_manifest_sha256"].items():
        assert sha256_file(root / rel_mf) == exp_sha, f"Provenance SHA mismatch for {rel_mf}"

    # 3b. End-to-end synthetic-upstream reconstruction smoke test (verifies schema-valid labels & cue output!)
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        syn_up = td_p / "upstream"
        syn_out = td_p / "out"
        syn_up.mkdir()
        first_cued_id = next(iter(cue_off["items"]))
        syn_rows = [
            {"example_id": v1_rows[0]["example_id"], "text": "synthetic train text"},
            {"example_id": first_cued_id, "text": "synthetic cued test text for offset alignment check"},
            {"example_id": h6_rows[0]["example_id"], "text": "synthetic cross-platform text"},
            {"example_id": ext["besstie"]["test_records"][0]["example_id"], "text": "synthetic besstie text"},
            {"example_id": ext["viisa"]["eval_records"][0]["example_id"], "text": "synthetic viisa text"},
            {"example_id": ext["uit_vsfc"]["clean_test_records"][0]["example_id"], "text": "synthetic vsfc text"},
            {"example_id": ext["uit_vsmec"]["clean_test_records"][0]["example_id"], "text": "synthetic vsmec text"},
        ]
        (syn_up / "synthetic.jsonl").write_text(
            "\n".join(json.dumps(r) for r in syn_rows) + "\n", encoding="utf-8"
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(root / "scripts/reconstruct_splits.py"),
                "--upstream-dir",
                str(syn_up),
                "--manifests-dir",
                str(root / "manifests"),
                "--out-dir",
                str(syn_out),
                "--include-external",
                "--no-strict-hash",
                "--allow-partial",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Synthetic reconstruction failed: {proc.stderr}"
        # Also verify fail-fast non-zero exit when --allow-partial is omitted on empty/partial upstream!
        empty_up = td_p / "empty_up"
        empty_up.mkdir()
        proc_fail = subprocess.run(
            [
                sys.executable,
                str(root / "scripts/reconstruct_splits.py"),
                "--upstream-dir",
                str(empty_up),
                "--manifests-dir",
                str(root / "manifests"),
                "--out-dir",
                str(td_p / "empty_out"),
            ],
            capture_output=True,
            text=True,
        )
        assert proc_fail.returncode != 0, "Expected non-zero exit on empty upstream dir without --allow-partial"
        for rel_out in (
            "data_dev/p1_v1_dev/v1_train_full.jsonl",
            "data_heldout/tier4_v1_test/v1_test_full.jsonl",
            "data_heldout/tier2_h6/h6_random_600.jsonl",
            "data_external/besstie/sealed_test.jsonl",
            "data_external/viisa/sealed_eval.jsonl",
            "data_external/uit_vsfc/sealed_test_clean_vs_v1.jsonl",
            "data_external/uit_vsmec/sealed_test_clean_vs_v1.jsonl",
        ):
            fp = syn_out / rel_out
            assert fp.is_file(), f"Missing reconstructed output: {rel_out}"
            rec0 = json.loads(fp.read_text(encoding="utf-8").splitlines()[0])
            assert rec0.get("text") and isinstance(rec0.get("labels"), dict) and len(rec0["labels"]) > 0
        cues_out_p = syn_out / "data_heldout/tier4_v1_test/v1_test_human_cues.json"
        assert cues_out_p.is_file(), "Missing reconstructed v1_test_human_cues.json"
        cues_out_d = json.loads(cues_out_p.read_text(encoding="utf-8"))
        assert first_cued_id in cues_out_d and "cue_spans_char" in cues_out_d[first_cued_id]

    # 4. Verify all results_summary files & top-level bootstrap sections are non-empty
    boot = json.loads((root / "results_summary/test_bootstrap_summary.json").read_text(encoding="utf-8"))
    assert boot.get("model_a") == "pragsplit_p6_v2" and boot.get("model_b") == "flat_mtl_b2"
    assert isinstance(boot.get("point_estimate_vs_bootstrap_mean_note"), str) and len(boot["point_estimate_vs_bootstrap_mean_note"]) > 20
    for k in (
        "h4_bidirectional_test",
        "h6_cross_platform",
        "besstie_english",
        "open_vietnamese_zero_shot",
        "v1_in_domain_test",
        "matched_b2_platt_pos_f1_bootstraps",
        "matched_platt_brier_bootstraps_14_ood_plus_4_v1test",
    ):
        assert isinstance(boot.get(k), dict) and len(boot[k]) > 0, f"Empty bootstrap section: {k}"

    cal = json.loads((root / "results_summary/calibration_parity_and_em.json").read_text(encoding="utf-8"))
    for k in (
        "h4_calibration_parity_and_eval_lex",
        "h4_cross_source_raw_platt_em_6_rows",
        "h6_calibration_parity_em_and_eval_lex",
        "cp_near_duplicate_sensitivity_599_and_399",
        "v1_test_polarity_aurc_parity",
        "v1_test_eval4_vs_lex2",
        "besstie_s5_summary_with_full_sds",
        "besstie_table14_s5_raw_platt_em",
        "besstie_raw_platt_em_and_tax",
        "llm_viisa_exact_pos_recall",
        "cue_span_composition_breakdown",
    ):
        assert isinstance(cal.get(k), dict) and len(cal[k]) > 0, f"Empty calibration parity section: {k}"

    mc = json.loads((root / "results_summary/mechanistic_controls_and_efficiency.json").read_text(encoding="utf-8"))
    for k in (
        "m1_and_pcgrad_dev_controls_phobert_s3",
        "m1_and_pcgrad_heldout_controls_phobert_s3",
        "second_backbone_controls_mdeberta_v3_heldout_s3",
        "table14_control_paired_bootstraps_10k_s3",
        "post_freeze_s3_fdr_metadata",
        "calibration_matrix_4x3_phobert_s3",
        "heldout_m2_vs_m1_paired_bootstrap_phobert_s3",
        "causal_faithfulness_and_erasure",
        "besstie_google_to_reddit_component_ablation_s3",
        "heldout_b1_lexical_specialists_s3",
        "exploratory_2x2_factorial_interaction_did_phobert_s3",
        "postfork_efficiency_all_4_backbones_and_llms_batch1",
    ):
        assert isinstance(mc.get(k), dict) and len(mc[k]) > 0, f"Empty mechanistic controls section: {k}"

    exp588 = json.loads((root / "results_summary/post_freeze_exploratory_contrasts_147x4.json").read_text(encoding="utf-8"))
    assert exp588.get("n_rows_total") == 588 and len(exp588.get("rows", [])) == 588, "Expected 588 exploratory contrast rows"

    # 4b. Recursive zero-empty-dict check across all JSON files in results_summary/
    def _assert_no_empty_dicts(obj: Any, where: str) -> None:
        if isinstance(obj, dict):
            assert len(obj) > 0, f"Empty JSON dict found at {where}"
            for kk, vv in obj.items():
                _assert_no_empty_dicts(vv, f"{where}.{kk}")
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _assert_no_empty_dicts(item, f"{where}[{idx}]")

    for p in sorted((root / "results_summary").glob("*.json")):
        _assert_no_empty_dicts(json.loads(p.read_text(encoding="utf-8")), p.name)

    print(
        f"PASS: {n_checked} SHA-256 checksums verified, zero raw-text keys found, "
        "zero empty dicts in results_summary, all split/dedup/summary/reconstruction checks verified."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
