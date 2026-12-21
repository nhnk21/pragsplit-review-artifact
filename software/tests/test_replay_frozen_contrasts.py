"""Fast synthetic-NPZ CPU unit tests for scripts/replay_frozen_contrasts.py."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.replay_frozen_contrasts import replay_all

BB4 = ["phobert_base_v2", "mdeberta_v3_base", "visobert", "xlm_roberta_large"]
BB3 = ["phobert_base_v2", "mdeberta_v3_base", "visobert"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _make_binary_labels(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    y = (rng.random((n, k)) < 0.35).astype(np.int8)
    for j in range(k):
        y[0, j] = 1
        y[1, j] = 0
    return y


def _make_pol_labels(rng: np.random.Generator, n: int) -> np.ndarray:
    y = rng.integers(0, 3, size=n, dtype=np.int8)
    y[:3] = np.array([0, 1, 2], dtype=np.int8)
    return y


def _make_pol_probs(rng: np.random.Generator, y_pol: np.ndarray, n_seeds: int, signal: float) -> np.ndarray:
    n = len(y_pol)
    logits = rng.normal(0.0, 0.8, size=(n_seeds, n, 3))
    for s in range(n_seeds):
        logits[s, np.arange(n), y_pol] += signal
    return _softmax(logits).astype(np.float32)


def _make_prag_logits(rng: np.random.Generator, y: np.ndarray, n_seeds: int, signal: float) -> np.ndarray:
    n, k = y.shape
    logits = rng.normal(0.0, 0.7, size=(n_seeds, n, k))
    logits += signal * (2.0 * y[None, :, :] - 1.0)
    return logits.astype(np.float32)


def _build_synthetic_replay_dir(tmp_path: Path, include_dev_pol: bool = True) -> tuple[Path, Path]:
    """Create a complete, manifest-verified synthetic predictions_replay/ fixture + full summary_dir."""
    rng = np.random.default_rng(2026)
    rdir = tmp_path / "predictions_replay"
    rdir.mkdir(parents=True, exist_ok=True)

    n_v1, n_cp, n_cs, n_bes = 40, 36, 36, 36
    s5, s3 = 5, 3

    # 1. frozen_v1_test_s5.npz
    y_v1_prag = _make_binary_labels(rng, n_v1, 6)
    y_v1_pol = _make_pol_labels(rng, n_v1)
    is_dis = (rng.random(n_v1) < 0.3).astype(np.int8)
    is_dis[0], is_dis[1] = 1, 0
    v1_arrays: dict[str, np.ndarray] = {
        "y_prag": y_v1_prag,
        "y_pol": y_v1_pol,
        "is_dis_pol": is_dis,
    }
    for bb in BB4:
        v1_arrays[f"{bb}__p6_v2__prag_logits"] = _make_prag_logits(rng, y_v1_prag, s5, 1.5)
        v1_arrays[f"{bb}__b2__prag_logits"] = _make_prag_logits(rng, y_v1_prag, s5, 0.7)
        v1_arrays[f"{bb}__p6_v2__pol_probs_temp"] = _make_pol_probs(rng, y_v1_pol, s5, 1.6)
        v1_arrays[f"{bb}__b2__pol_probs_temp"] = _make_pol_probs(rng, y_v1_pol, s5, 0.8)
    np.savez_compressed(rdir / "frozen_v1_test_s5.npz", **v1_arrays)

    # 2. frozen_cp_h6_s5.npz
    cp_arrays: dict[str, np.ndarray] = {}
    cp_y_prag: dict[str, np.ndarray] = {}
    for skey in ("cp_random", "cp_challenge"):
        yc_prag = _make_binary_labels(rng, n_cp, 6)
        cp_y_prag[skey] = yc_prag
        yc_pol = _make_pol_labels(rng, n_cp)
        cp_arrays[f"{skey}__y_prag"] = yc_prag
        cp_arrays[f"{skey}__y_pol"] = yc_pol
        for bb in BB4:
            la = _make_prag_logits(rng, yc_prag, s5, 1.4)
            lb = _make_prag_logits(rng, yc_prag, s5, 0.6)
            cp_arrays[f"{skey}__{bb}__p6_v2__prag_logits"] = la
            cp_arrays[f"{skey}__{bb}__b2__prag_logits"] = lb
            cp_arrays[f"{skey}__{bb}__p6_v2__prag_probs_platt"] = _sigmoid(la).astype(np.float32)
            cp_arrays[f"{skey}__{bb}__b2__prag_probs_platt"] = _sigmoid(lb).astype(np.float32)
            cp_arrays[f"{skey}__{bb}__p6_v2__pol_probs_temp"] = _make_pol_probs(rng, yc_pol, s5, 1.5)
            cp_arrays[f"{skey}__{bb}__b2__pol_probs_temp"] = _make_pol_probs(rng, yc_pol, s5, 0.7)
    np.savez_compressed(rdir / "frozen_cp_h6_s5.npz", **cp_arrays)

    # 3. frozen_cs_h4_s5.npz
    cs_arrays: dict[str, np.ndarray] = {}
    for dkey in ("vigo_to_vsmec", "vsmec_to_vigo"):
        ys_prag = _make_binary_labels(rng, n_cs, 6)
        cs_arrays[f"{dkey}__y_prag"] = ys_prag
        for bb in BB3:
            cs_arrays[f"{dkey}__{bb}__p6_v2__prag_logits"] = _make_prag_logits(rng, ys_prag, s5, 1.4)
            cs_arrays[f"{dkey}__{bb}__b2__prag_logits"] = _make_prag_logits(rng, ys_prag, s5, 0.6)
    np.savez_compressed(rdir / "frozen_cs_h4_s5.npz", **cs_arrays)

    # 4. frozen_besstie_s5.npz
    bes_arrays: dict[str, np.ndarray] = {}
    for mode in ("in_mixture", "google_to_reddit", "reddit_to_google"):
        yb = _make_binary_labels(rng, n_bes, 1)[:, 0]
        la = _make_prag_logits(rng, yb[:, None], s5, 1.3)[:, :, 0]
        lb = _make_prag_logits(rng, yb[:, None], s5, 0.6)[:, :, 0]
        bes_arrays[f"{mode}__y_sarc"] = yb
        bes_arrays[f"{mode}__pragsplit_besstie__sarc_logits"] = la
        bes_arrays[f"{mode}__b2_besstie__sarc_logits"] = lb
        bes_arrays[f"{mode}__pragsplit_besstie__sarc_probs_platt"] = _sigmoid(la).astype(np.float32)
        bes_arrays[f"{mode}__b2_besstie__sarc_probs_platt"] = _sigmoid(lb).astype(np.float32)
        bes_arrays[f"{mode}__pragsplit_besstie__sarc_thrs"] = np.full(s5, 0.5, dtype=np.float32)
        bes_arrays[f"{mode}__b2_besstie__sarc_thrs"] = np.full(s5, 0.5, dtype=np.float32)
    np.savez_compressed(rdir / "frozen_besstie_s5.npz", **bes_arrays)

    # 5. controls_b1_and_mdeberta.npz (complete set of matched controls)
    ctrl_arrays: dict[str, np.ndarray] = {}
    for skey, y_p in (("v1_test", y_v1_prag), ("cp_random", cp_y_prag["cp_random"]), ("cp_challenge", cp_y_prag["cp_challenge"])):
        ctrl_arrays[f"{skey}__phobert_b1_asl_poolmid_s3__lex2_logits"] = _make_prag_logits(rng, y_p[:, [4, 5]], s3, 0.9)
        ctrl_arrays[f"{skey}__mdeberta_b1_asl_poolmid_s3__lex2_logits"] = _make_prag_logits(rng, y_p[:, [4, 5]], s3, 0.9)
        ctrl_arrays[f"{skey}__mdeberta_p4_flat_pool_mid_s5__prag_logits"] = _make_prag_logits(rng, y_p, s5, 0.9)
        ctrl_arrays[f"{skey}__mdeberta_p4_adapter_cue_s5__prag_logits"] = _make_prag_logits(rng, y_p, s5, 1.0)
        ctrl_arrays[f"{skey}__mdeberta_p5_no_gscale_s3__prag_logits"] = _make_prag_logits(rng, y_p, s3, 1.0)
    ctrl_arrays["v1_test__mdeberta_p4_flat_pool_mid_s5__pol_probs_temp"] = _make_pol_probs(rng, y_v1_pol, s5, 0.9)
    np.savez_compressed(rdir / "controls_b1_and_mdeberta.npz", **ctrl_arrays)

    npz_list = [
        "frozen_v1_test_s5.npz",
        "frozen_cp_h6_s5.npz",
        "frozen_cs_h4_s5.npz",
        "frozen_besstie_s5.npz",
        "controls_b1_and_mdeberta.npz",
    ]

    # 6. Optional frozen_v1_dev_pol_s5.npz
    if include_dev_pol:
        y_dev_pol = _make_pol_labels(rng, 32)
        dev_arrays: dict[str, np.ndarray] = {"y_pol": y_dev_pol}
        for bb in BB4:
            dev_arrays[f"{bb}__p6_v2__pol_probs_temp"] = _make_pol_probs(rng, y_dev_pol, s5, 1.5)
            dev_arrays[f"{bb}__b2__pol_probs_temp"] = _make_pol_probs(rng, y_dev_pol, s5, 0.8)
        np.savez_compressed(rdir / "frozen_v1_dev_pol_s5.npz", **dev_arrays)
        npz_list.append("frozen_v1_dev_pol_s5.npz")

    files_meta = {fname: {"filename": fname, "sha256": _sha256(rdir / fname)} for fname in npz_list}
    manifest = {
        "schema_version": "synthetic-test-1.0",
        "eval4_indices": [0, 1, 2, 3],
        "lex2_indices": [4, 5],
        "backbones_4": BB4,
        "backbones_3_cross_source": BB3,
        "files": files_meta,
    }
    (rdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build matching summary_dir from an initial replay pass (74 exact comparisons)
    base = replay_all(rdir, summary_dir=None, n_resamples=50, seed=123)
    sdir = tmp_path / "results_summary"
    sdir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "eval4_vs_lex2_separate_holm": {
            "v1_test_4way_holm": {
                bb: {
                    "lex2_pr_auc": {"delta_pp": base["lex2_18cell"][f"v1_test::{bb}"]["delta_pp"]},
                    "eval4_pr_auc": {"delta_pp": base["eval4_18cell"][f"v1_test::{bb}"]["delta_pp"]},
                }
                for bb in BB4
            },
            "h6_random_4way_holm": {
                bb: {
                    "lex2_pr_auc": {"delta_pp": base["lex2_18cell"][f"cp_random::{bb}"]["delta_pp"]},
                    "eval4_pr_auc": {"delta_pp": base["eval4_18cell"][f"cp_random::{bb}"]["delta_pp"]},
                }
                for bb in BB4
            },
            "h6_challenge_4way_holm": {
                bb: {
                    "lex2_pr_auc": {"delta_pp": base["lex2_18cell"][f"cp_challenge::{bb}"]["delta_pp"]},
                    "eval4_pr_auc": {"delta_pp": base["eval4_18cell"][f"cp_challenge::{bb}"]["delta_pp"]},
                }
                for bb in BB4
            },
            "h4_6way_holm": {
                f"{bb}::tier1_h4_{dkey}": {
                    "lex2_pr_auc": {"delta_pp": base["lex2_18cell"][f"cs_{dkey}::{bb}"]["delta_pp"]},
                    "eval4_pr_auc": {"delta_pp": base["eval4_18cell"][f"cs_{dkey}::{bb}"]["delta_pp"]},
                }
                for bb in BB3
                for dkey in ("vigo_to_vsmec", "vsmec_to_vigo")
            },
        },
        "matched_platt_brier_bootstraps_14_ood_plus_4_v1test": {
            "cp_random_4way_holm": {
                bb: {"delta_brier": base["cp_brier_8cell"][f"cp_random::{bb}"]["delta"]}
                for bb in BB4
            },
            "cp_challenge_4way_holm": {
                bb: {"delta_brier": base["cp_brier_8cell"][f"cp_challenge::{bb}"]["delta"]}
                for bb in BB4
            },
        },
        "selective_polarity_aurc_eaurc_4way_holm": {
            tb_sp: {
                "backbones": {
                    bb: {"aurc_pp": {"delta": base["selective_polarity_aurc_eaurc"][sp]["aurc"][bb]["delta_pp"]}}
                    for bb in BB4
                }
            }
            for sp, tb_sp in (("v1_test", "v1_test"), ("cp_random", "cp_random_600"), ("cp_challenge", "cp_challenge_400"))
        },
        "besstie_english": {
            mode: {"sarcasm_pr_auc_pp": {"delta": base["besstie_s5"]["sarcasm_pr_auc_pp"][mode]["delta_pp"]}}
            for mode in ("in_mixture", "google_to_reddit", "reddit_to_google")
        },
    }
    (sdir / "test_bootstrap_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Also build mechanistic_controls_and_efficiency.json (15 control comparisons + m=24 BH-FDR)
    mc_payload = {
        "matched_b1_asl_poolmid_and_mdeberta_s5_controls": {
            "b1_asl_poolmid_s3": {
                bb: {
                    skey: {
                        "p6_v2_vs_b1_asl_poolmid": {
                            "lex2_pr_auc_pp": {
                                "delta": base["controls_replay"][cname][f"{skey}__ps_minus_ctrl_lex2"]["delta_pp"],
                                "p_two_sided": base["controls_replay"][cname][f"{skey}__ps_minus_ctrl_lex2"]["p_two_sided"],
                            }
                        },
                        "p5_v2_vs_b1_asl_poolmid": {"lex2_pr_auc_pp": {"p_two_sided": 0.25}},
                        "p4_adapter_cue_vs_b1_asl_poolmid": {"lex2_pr_auc_pp": {"p_two_sided": 0.40}},
                        "p4_flat_pool_mid_vs_b1_asl_poolmid": {"lex2_pr_auc_pp": {"p_two_sided": 0.60}},
                    }
                    for skey in ("v1_test", "cp_random", "cp_challenge")
                }
                for cname, bb in (("phobert_b1_asl_poolmid_s3", "phobert_base_v2"), ("mdeberta_b1_asl_poolmid_s3", "mdeberta_v3_base"))
            },
            "mdeberta_s5_controls": {
                "p6_v2_vs_p4_flat_pool_mid_s5": {
                    skey: {"mean_pr_auc_pp": {"delta": base["controls_replay"]["mdeberta_p4_flat_pool_mid_s5"][f"{skey}__ps_minus_ctrl_mean_pr"]["delta_pp"]}}
                    for skey in ("v1_test", "cp_random", "cp_challenge")
                },
                "p6_v2_vs_p4_adapter_cue_s5": {
                    skey: {"mean_pr_auc_pp": {"delta": base["controls_replay"]["mdeberta_p4_adapter_cue_s5"][f"{skey}__ps_minus_ctrl_mean_pr"]["delta_pp"]}}
                    for skey in ("v1_test", "cp_random", "cp_challenge")
                },
            },
            "mdeberta_p5_no_gscale_s3": {
                "p6_v2_vs_p5_no_gscale": {
                    skey: {"mean_pr_auc_pp": {"delta": base["controls_replay"]["mdeberta_p5_no_gscale_s3"][f"{skey}__ps_minus_ctrl_mean_pr"]["delta_pp"]}}
                    for skey in ("v1_test", "cp_random", "cp_challenge")
                }
            },
        }
    }
    (sdir / "mechanistic_controls_and_efficiency.json").write_text(json.dumps(mc_payload, indent=2), encoding="utf-8")
    return rdir, sdir


def test_replay_all_synthetic_74way_cross_check_bhdfr_and_dev_transport(tmp_path: Path) -> None:
    rdir, sdir = _build_synthetic_replay_dir(tmp_path, include_dev_pol=True)
    out = replay_all(rdir, summary_dir=sdir, n_resamples=60, seed=123)

    assert out["resolution_warning"] is not None and "n_resamples=60" in out["resolution_warning"]
    assert "recomputed" in out and "matched_to_published_values" in out

    cc = out["matched_to_published_values"]["summary_cross_check"]
    assert cc["checked"] is True
    assert cc["n_comparisons"] == 74
    assert cc["pass"] is True
    assert cc["max_abs_diff_pp"] <= 0.01
    assert cc["by_family_counts"] == {
        "lex2_18cell": 18,
        "eval4_18cell": 18,
        "cp_brier_8cell": 8,
        "aurc_12cell": 12,
        "besstie_3cell": 3,
        "controls_b1_asl": 6,
        "controls_mdeberta": 9,
    }

    # BH-FDR m=6 (replayed) & m=24 (4-model family)
    fdr = out["recomputed"]["b1_asl_poolmid_bh_fdr"]
    assert fdr["m6_replayed_p6_vs_b1_asl"]["m"] == 6
    assert fdr["m24_four_model_family"]["m"] == 24
    assert len(fdr["m24_four_model_family"]["p6_vs_b1_asl_cells"]) == 6

    # Dev-frozen confidence threshold transport replayed cleanly
    dt = out["recomputed"]["dev_threshold_transport"]
    assert set(dt["backbones"].keys()) == set(BB4)
    assert "cov_80" in dt["backbones"]["phobert_base_v2"]
    assert "cp_random" in dt["backbones"]["phobert_base_v2"]["cov_80"]


def test_replay_forbids_zero_comparisons_from_passing(tmp_path: Path) -> None:
    """B-C1 regression: empty or mismatched summary schema (n_comparisons == 0) MUST fail."""
    rdir, sdir = _build_synthetic_replay_dir(tmp_path, include_dev_pol=False)
    (sdir / "test_bootstrap_summary.json").write_text("{}", encoding="utf-8")
    (sdir / "mechanistic_controls_and_efficiency.json").unlink()

    out = replay_all(rdir, summary_dir=sdir, n_resamples=40, seed=123)
    cc = out["summary_cross_check"]
    assert cc["checked"] is True
    assert cc["n_comparisons"] == 0
    assert cc["pass"] is False


def test_replay_cli_fails_fast_on_cross_check_mismatch(tmp_path: Path) -> None:
    rdir, sdir = _build_synthetic_replay_dir(tmp_path, include_dev_pol=False)
    tb_path = sdir / "test_bootstrap_summary.json"
    tb = json.loads(tb_path.read_text(encoding="utf-8"))
    tb["selective_polarity_aurc_eaurc_4way_holm"]["v1_test"]["backbones"]["phobert_base_v2"]["aurc_pp"]["delta"] += 5.0
    tb_path.write_text(json.dumps(tb, indent=2), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "replay_frozen_contrasts.py"),
            "--replay-dir",
            str(rdir),
            "--summary-dir",
            str(sdir),
            "--n-resamples",
            "40",
            "--seed",
            "123",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stdout)
    assert payload["summary_cross_check"]["n_comparisons"] == 74
    assert payload["summary_cross_check"]["pass"] is False
    assert payload["summary_cross_check"]["max_abs_diff_pp"] >= 4.9


def test_verify_manifest_rejects_sha256_tamper(tmp_path: Path) -> None:
    rdir, _ = _build_synthetic_replay_dir(tmp_path, include_dev_pol=False)
    man_path = rdir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["files"]["frozen_v1_test_s5.npz"]["sha256"] = "0" * 64
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay_all(rdir, summary_dir=None, n_resamples=20, seed=123)


def test_replay_s10_gscale_and_qwen7b_extension(tmp_path: Path) -> None:
    """Verify optional controls_s10_and_qwen7b.npz replay (P6_V2_NO_GSCALE, S=10 SD ratio + BF/FK, Qwen7B LoRA)."""
    rdir, sdir = _build_synthetic_replay_dir(tmp_path, include_dev_pol=True)
    rng = np.random.default_rng(777)
    v1 = np.load(rdir / "frozen_v1_test_s5.npz", allow_pickle=False)
    cp = np.load(rdir / "frozen_cp_h6_s5.npz", allow_pickle=False)

    ext_arrays: dict[str, np.ndarray] = {}
    for skey, y_p, y_pol in [
        ("v1_test", v1["y_prag"], v1["y_pol"]),
        ("cp_random", cp["cp_random__y_prag"], cp["cp_random__y_pol"]),
        ("cp_challenge", cp["cp_challenge__y_prag"], cp["cp_challenge__y_pol"]),
    ]:
        ext_arrays[f"{skey}__mdeberta_p6_v2_no_gscale_s3__prag_logits"] = _make_prag_logits(rng, y_p, 3, 1.1)
        ext_arrays[f"{skey}__mdeberta_p6_v2_no_gscale_s3__pol_probs_temp"] = _make_pol_probs(rng, y_pol, 3, 1.2)
        ext_arrays[f"{skey}__mdeberta_p6_v2_s10__prag_logits"] = _make_prag_logits(rng, y_p, 10, 1.4)
        ext_arrays[f"{skey}__mdeberta_p6_v2_s10__pol_probs_temp"] = _make_pol_probs(rng, y_pol, 10, 1.5)
        ext_arrays[f"{skey}__mdeberta_p4_adapter_cue_s10__prag_logits"] = _make_prag_logits(rng, y_p, 10, 1.3)
        ext_arrays[f"{skey}__mdeberta_p4_adapter_cue_s10__pol_probs_temp"] = _make_pol_probs(rng, y_pol, 10, 1.2)
        ext_arrays[f"{skey}__qwen25_7b_lora_ood_s1__prag_logits"] = _make_prag_logits(rng, y_p, 1, 1.0)
        ext_arrays[f"{skey}__qwen25_7b_lora_ood_s1__pol_probs_temp"] = _make_pol_probs(rng, y_pol, 1, 1.7)
    ext_path = rdir / "controls_s10_and_qwen7b.npz"
    np.savez_compressed(ext_path, **ext_arrays)

    man_path = rdir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    man["files"]["controls_s10_and_qwen7b.npz"] = {"filename": "controls_s10_and_qwen7b.npz", "sha256": _sha256(ext_path)}
    man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")

    out = replay_all(rdir, summary_dir=sdir, n_resamples=60, seed=123)
    ext = out["recomputed"]["s10_gscale_and_qwen7b_replay"]
    assert "mdeberta_p6_v2_vs_p6_v2_no_gscale_s3" in ext
    stab = ext["mdeberta_s10_stability"]["v1_test_aurc_stability"]
    assert stab["n_seeds"] == 10
    assert stab["sd_ratio_b_over_a"] > 0.0
    assert 0.0 <= stab["brown_forsythe_p"] <= 1.0
    assert 0.0 <= stab["fligner_killeen_p"] <= 1.0
    qw = ext["qwen25_7b_lora_s1_vs_pragsplit_s5"]
    assert set(qw.keys()) == set(BB4)
    assert all("lex2_delta_pp" in qw[bb]["cp_random"] for bb in BB4)
