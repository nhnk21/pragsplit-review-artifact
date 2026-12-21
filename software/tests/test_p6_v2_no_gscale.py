"""Unit tests for P6_V2_NO_GSCALE (exact 1-factor eta=1.0 ablation of P6_V2)."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import yaml

from src.models.baselines import build_condition_config


def test_p6_v2_no_gscale_yaml_schema():
    p = Path("configs/conditions/p6_v2_no_gscale.yaml")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert set(data.keys()) <= {"condition", "description", "overrides"}
    assert data["condition"] == "P6_V2_NO_GSCALE"
    assert data["overrides"]["eval_shared_grad_scale"] == 1.0
    assert data["overrides"]["use_cue_grounding"] is True
    assert data["overrides"]["lambda_cue"] == 0.5


def test_p6_v2_no_gscale_exact_one_factor_diff():
    bb = "microsoft/mdeberta-v3-base"
    m_base, l_base = build_condition_config("P6_V2", bb)
    m_ng, l_ng = build_condition_config("P6_V2_NO_GSCALE", bb)
    assert l_base == l_ng
    d_base, d_ng = asdict(m_base), asdict(m_ng)
    diffs = {k: (d_base[k], d_ng[k]) for k in d_base if d_base[k] != d_ng[k]}
    assert diffs == {
        "condition": ("P6_V2", "P6_V2_NO_GSCALE"),
        "eval_shared_grad_scale": (0.5, 1.0),
    }
