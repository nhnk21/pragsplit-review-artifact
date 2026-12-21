"""Training-only supervision extractors (cue_texts char spans, masked surface_polarity, teacher rationales).

STRICT ANTI-LEAKAGE & ANTI-TAUTOLOGY GUARANTEES:
1. All functions here operate strictly on training records and raw annotator CSVs.
2. `surface_polarity` is NEVER imputed from `polarity_intended` on `y=0` rows.
   It is emitted strictly when explicitly annotated by human annotators (unanimous or
   non-conflicting single annotator), with explicit `surface_polarity_source` tagging.
3. `cue_texts` spans are aligned to exact `[start, end)` character offsets on BOTH raw
   `text` and cleaned `text_phobert` (handling VnCoreNLP `_` compound joiners).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from src.data.schema import POLARITY_LABELS, PRAG_LABELS

_VALID_POLS = set(POLARITY_LABELS)


def load_annotator_returns(folder: Path) -> dict[str, dict[str, str]]:
    """Load all batch CSVs from an annotator folder keyed by example_id."""
    out: dict[str, dict[str, str]] = {}
    for csv_path in sorted(folder.glob("*.csv")):
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                eid = (row.get("example_id") or "").strip()
                if eid:
                    out[eid] = row
    return out


def load_teacher_rationales(path: Path) -> dict[str, dict[str, Any]]:
    """Load audited GPT-4o-mini teacher rationales keyed by example_id (train-only)."""
    out: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["example_id"]] = {
                "rationale": (row.get("rationale") or "").strip(),
                "rationale_mask": bool(int(row.get("rationale_mask", 0)) == 1 and (row.get("rationale") or "").strip()),
            }
    return out


def _split_cue_field(raw_cues: str) -> list[str]:
    if not raw_cues:
        return []
    parts = [p.strip() for p in re.split(r"[;|]", raw_cues) if p.strip()]
    return parts


def _merge_spans(spans: list[tuple[int, int]]) -> list[list[int]]:
    if not spans:
        return []
    ordered = sorted(set(spans))
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _find_span_in_raw(text: str, cue: str) -> list[tuple[int, int]]:
    """Find exact (or case-insensitive) character offsets of `cue` in `text`."""
    if not cue or not text:
        return []
    idx = text.find(cue)
    if idx != -1:
        return [(idx, idx + len(cue))]
    idx_ci = text.lower().find(cue.lower())
    if idx_ci != -1:
        return [(idx_ci, idx_ci + len(cue))]
    # Fallback: flexible whitespace regex match
    tokens = cue.split()
    if tokens:
        pat = re.compile(r"\s+".join(re.escape(t) for t in tokens), flags=re.IGNORECASE)
        m = pat.search(text)
        if m:
            return [(m.start(), m.end())]
    return []


def _find_span_in_phobert(text_phobert: str, cue: str) -> list[tuple[int, int]]:
    """Find character offsets of `cue` in CoNLL-cleaned `text_phobert`.

    Because VnCoreNLP joins multi-syllable words with `_` and may separate
    punctuation with spaces, build a flexible regex allowing spaces or underscores
    between cue tokens and optional spaces around punctuation.
    """
    if not cue or not text_phobert:
        return []
    # 1. Exact or case-insensitive direct match
    idx = text_phobert.lower().find(cue.lower())
    if idx != -1:
        return [(idx, idx + len(cue))]

    # 2. Split cue into word/punctuation atoms and allow [\s_]* between them
    atoms = re.findall(r"\w+|[^\w\s]", cue, flags=re.UNICODE)
    if not atoms:
        return []
    pat = re.compile(r"[\s_]*".join(re.escape(a) for a in atoms), flags=re.IGNORECASE | re.UNICODE)
    m = pat.search(text_phobert)
    if m:
        return [(m.start(), m.end())]
    return []


def extract_cue_spans(
    raw_text: str,
    text_phobert: str,
    row_a: dict[str, str] | None,
    row_b: dict[str, str] | None,
) -> dict[str, Any]:
    """Extract union human cue spans with exact character offsets on raw & PhoBERT texts."""
    cues_a = _split_cue_field((row_a or {}).get("cue_texts", ""))
    cues_b = _split_cue_field((row_b or {}).get("cue_texts", ""))

    if cues_a and cues_b:
        cue_source = "union_AB"
    elif cues_a:
        cue_source = "annotator_A"
    elif cues_b:
        cue_source = "annotator_B"
    else:
        cue_source = None

    all_cues = list(dict.fromkeys(cues_a + cues_b))
    raw_spans: list[tuple[int, int]] = []
    pho_spans: list[tuple[int, int]] = []
    n_cues_total = len(all_cues)
    n_cues_raw_matched = 0
    n_cues_pho_matched = 0

    for c in all_cues:
        rs = _find_span_in_raw(raw_text, c)
        if rs:
            raw_spans.extend(rs)
            n_cues_raw_matched += 1
        ps = _find_span_in_phobert(text_phobert, c)
        if ps:
            pho_spans.extend(ps)
            n_cues_pho_matched += 1

    merged_raw = _merge_spans(raw_spans)
    merged_pho = _merge_spans(pho_spans)

    return {
        "cue_spans_char": merged_raw,
        "cue_spans_phobert_char": merged_pho,
        "cue_mask": bool(len(merged_raw) > 0),
        "cue_source": cue_source if merged_raw else None,
        "_stats": {
            "n_cues_total": n_cues_total,
            "n_cues_raw_matched": n_cues_raw_matched,
            "n_cues_pho_matched": n_cues_pho_matched,
        },
    }


def extract_masked_surface_polarity(
    row_a: dict[str, str] | None,
    row_b: dict[str, str] | None,
) -> dict[str, Any]:
    """Extract masked-only human-annotated surface_polarity.

    NEVER imputes surface_polarity from polarity_intended on y=0 rows.
    Returns:
      - unanimous: A == B and valid polarity
      - single_annotator: exactly one of A, B annotated a valid polarity
      - null (masked): both blank OR conflicting annotations
    """
    sa = ((row_a or {}).get("surface_polarity") or "").strip().lower()
    sb = ((row_b or {}).get("surface_polarity") or "").strip().lower()
    sa = sa if sa in _VALID_POLS else ""
    sb = sb if sb in _VALID_POLS else ""

    if sa and sb:
        if sa == sb:
            return {
                "surface_polarity": sa,
                "surface_polarity_mask": True,
                "surface_polarity_source": "unanimous",
            }
        # Conflicting annotations: mask out cleanly
        return {
            "surface_polarity": None,
            "surface_polarity_mask": False,
            "surface_polarity_source": None,
        }
    if sa:
        return {
            "surface_polarity": sa,
            "surface_polarity_mask": True,
            "surface_polarity_source": "single_annotator",
        }
    if sb:
        return {
            "surface_polarity": sb,
            "surface_polarity_mask": True,
            "surface_polarity_source": "single_annotator",
        }
    return {
        "surface_polarity": None,
        "surface_polarity_mask": False,
        "surface_polarity_source": None,
    }


def extract_eval_slice_meta(
    gold_record: dict[str, Any],
    row_a: dict[str, str] | None,
    row_b: dict[str, str] | None,
) -> dict[str, Any]:
    """Compute evaluation-only slice grouping metadata (NEVER model input)."""
    labels = gold_record["labels"]
    prag_card = sum(int(labels[h]) for h in PRAG_LABELS)
    is_eval_prag = any(int(labels[h]) == 1 for h in ("implicit", "sarcasm", "irony", "mocking"))
    is_lex_only = (
        any(int(labels[h]) == 1 for h in ("idiom", "code_switch")) and not is_eval_prag
    )

    unanimous_prag = None
    unanimous_pol = None
    if row_a is not None and row_b is not None:
        unanimous_prag = all(
            str(row_a.get(h, "")).strip() == str(row_b.get(h, "")).strip()
            for h in PRAG_LABELS
        )
        unanimous_pol = (
            str(row_a.get("polarity_intended", "")).strip()
            == str(row_b.get("polarity_intended", "")).strip()
        )

    return {
        "role": gold_record.get("role", "unknown"),
        "prag_cardinality": prag_card,
        "is_eval_prag": is_eval_prag,
        "is_lex_only": is_lex_only,
        "human_unanimous_prag": unanimous_prag,
        "human_unanimous_pol": unanimous_pol,
    }
