"""Clean VnCoreNLP CoNLL-U flattened text_phobert_segmented parser and text normalizers."""
from __future__ import annotations

import re
import unicodedata

# Matches each flattened VnCoreNLP CoNLL-U record: "<token_id> <word> _ _ _ _"
_CONLL_RECORD_RE = re.compile(r"(?:^|\s)(\d+)\s+(\S+)\s+_\s+_\s+_\s+_(?=\s|$)")

# Punctuation/whitespace stripping for near-duplicate & exact-match checks
_PUNCT_SPACE_RE = re.compile(r"[^\w]+", flags=re.UNICODE)


def strip_conll_phobert(segmented_text: str) -> str:
    """Extract clean word-segmented tokens from flattened VnCoreNLP CoNLL-U text.

    Raises ValueError if the input is not empty and fails full-coverage parsing
    (so no silent partial truncation or residual `_ _ _ _` can leak into PhoBERT).
    """
    if segmented_text is None:
        return ""
    s = segmented_text.strip()
    if not s:
        return ""

    # If already clean (does not start with CoNLL-U pattern and has no `_ _ _ _`), return normalized
    if " _ _ _ _" not in s and not re.match(r"^1\s+\S+\s+_\s+_\s+_\s+_", s):
        return re.sub(r"\s+", " ", s).strip()

    tokens: list[str] = []
    pos = 0
    for m in _CONLL_RECORD_RE.finditer(s):
        if m.start() != pos:
            raise ValueError(
                f"Unexpected gap in CoNLL-U parse at char {pos}: {s[pos:pos+60]!r}"
            )
        tokens.append(m.group(2))
        pos = m.end()

    if pos != len(s):
        raise ValueError(
            f"Trailing unparsed CoNLL-U content at char {pos}: {s[pos:pos+60]!r}"
        )

    cleaned = " ".join(tokens)
    if " _ _ _ _" in cleaned:
        raise ValueError(f"Residual CoNLL-U markers found after cleaning: {cleaned[:100]!r}")
    return cleaned


def validate_phobert_fidelity(raw_text: str, clean_phobert: str) -> tuple[bool, float]:
    """Check character-level fidelity between raw text and cleaned PhoBERT text.

    Removes whitespace and underscores (VnCoreNLP word-joiner) before comparing
    NFKC-normalized lowercase alphanumeric characters.
    Returns (is_valid, char_overlap_ratio).
    """
    norm_raw = unicodedata.normalize("NFKC", raw_text).lower()
    norm_pho = unicodedata.normalize("NFKC", clean_phobert).lower()
    alnum_raw = re.sub(r"[\s_]+", "", norm_raw)
    alnum_pho = re.sub(r"[\s_]+", "", norm_pho)
    if not alnum_raw and not alnum_pho:
        return True, 1.0
    if not alnum_raw or not alnum_pho:
        return False, 0.0
    # Fast character multiset / exact equality check
    if alnum_raw == alnum_pho:
        return True, 1.0
    # Compute LCS-free Dice/Jaccard on char bigrams or length-normalized match for minor VnCoreNLP quote/punct rewrites
    # (e.g., VnCoreNLP occasionally normalizes quotes or splits/drops control chars)
    from difflib import SequenceMatcher
    ratio = SequenceMatcher(None, alnum_raw, alnum_pho).ratio()
    return ratio >= 0.85, ratio


def normalize_for_dedup(text: str) -> str:
    """Lowercase NFKC text with punctuation and whitespace collapsed (for stripped-punct exact match)."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = _PUNCT_SPACE_RE.sub("", t)
    return t


def normalize_soft(text: str) -> str:
    """Lowercase NFKC whitespace-normalized text (for >=0.85 char similarity comparison)."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"\s+", " ", t).strip()
