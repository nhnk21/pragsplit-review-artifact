"""Reusable JSONL loaders and char-to-token span alignment utilities for PragSplit training/eval."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from src.data.schema import assert_not_protected_test_path


def load_split_jsonl(path: str | Path, allow_test_eval: bool = False) -> list[dict[str, Any]]:
    """Load a prepared JSONL file with hard development forbidden-path protection."""
    p = Path(path)
    if not allow_test_eval:
        assert_not_protected_test_path(p)
    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def align_char_spans_to_offsets(
    offset_mapping: Sequence[tuple[int, int]],
    char_spans: Sequence[Sequence[int]],
) -> list[int]:
    """Convert `[start, end)` character spans into a binary token-level mask using fast-tokenizer offsets.

    Special tokens with `(0, 0)` offsets always receive `0`.
    Any token whose `[tok_start, tok_end)` strictly overlaps at least one `[s, e)` receives `1`.
    """
    mask = [0] * len(offset_mapping)
    if not char_spans:
        return mask
    for idx, (ts, te) in enumerate(offset_mapping):
        if ts == 0 and te == 0:
            continue
        if te <= ts:
            continue
        for s, e in char_spans:
            if ts < e and te > s:
                mask[idx] = 1
                break
    return mask


def align_char_spans_to_tokens_fallback(
    text: str,
    tokens: Sequence[str],
    char_spans: Sequence[Sequence[int]],
    special_tokens: set[str] | None = None,
) -> list[int]:
    """Fallback char-span to token-mask aligner for slow tokenizers lacking `offset_mapping`
    (e.g., `vinai/phobert-base-v2`'s Python BPE tokenizer using `@@` continuations).

    Walks `text` left-to-right matching each subword token's surface text to compute
    approximate `[tok_start, tok_end)` offsets, then intersects with `char_spans`.
    """
    if special_tokens is None:
        special_tokens = {"<s>", "</s>", "<pad>", "<unk>", "[CLS]", "[SEP]", "[PAD]", "[UNK]"}
    mask = [0] * len(tokens)
    if not char_spans or not text:
        return mask

    text_lower = text.lower()
    cursor = 0
    n_text = len(text_lower)
    offsets: list[tuple[int, int]] = []

    for tok in tokens:
        if tok in special_tokens:
            offsets.append((0, 0))
            continue
        # Strip PhoBERT '@@' suffix or SentencePiece '▁' / BPE 'Ġ' prefix
        clean_tok = tok
        if clean_tok.endswith("@@"):
            clean_tok = clean_tok[:-2]
        if clean_tok.startswith("▁") or clean_tok.startswith("Ġ"):
            clean_tok = clean_tok[1:]
        clean_tok_l = clean_tok.lower()
        if not clean_tok_l:
            offsets.append((0, 0))
            continue

        # Skip whitespace from cursor
        while cursor < n_text and text_lower[cursor].isspace():
            cursor += 1
        pos = text_lower.find(clean_tok_l, cursor)
        if pos != -1 and pos - cursor <= 20:
            offsets.append((pos, pos + len(clean_tok_l)))
            cursor = pos + len(clean_tok_l)
        else:
            # Handle rare <unk> or unicode normalization mismatch gracefully
            offsets.append((0, 0))

    return align_char_spans_to_offsets(offsets, char_spans)


def select_input_text_and_spans(
    record: dict[str, Any],
    use_phobert_segmented: bool = False,
    is_train: bool = False,
) -> tuple[str, list[list[int]], bool]:
    """Return `(input_text, cue_spans_char, cue_mask)`.

    CRITICAL SAFETY: When `is_train=False`, ALWAYS returns `([], False)` regardless of
    record contents, guaranteeing zero inference-time leakage of gold `cue_texts`.
    """
    text = record["text_phobert"] if use_phobert_segmented else record["text"]
    if not is_train:
        return text, [], False
    to = record.get("train_only") or {}
    spans = to.get("cue_spans_phobert_char" if use_phobert_segmented else "cue_spans_char") or []
    cue_mask = bool(to.get("cue_mask", False) and len(spans) > 0)
    return text, spans, cue_mask
