"""Clean, zero-leakage development data pipeline for ViPragSent PragSplit."""
from src.data.schema import (
    EMOTION_LABELS,
    EMOTION_TO_ID,
    EVALUATIVE_INDICES,
    EVALUATIVE_LABELS,
    LEXICAL_INDICES,
    LEXICAL_LABELS,
    POLARITY_LABELS,
    POLARITY_TO_ID,
    PRAG_LABELS,
    assert_not_protected_test_path,
)
from src.data.text_clean import (
    normalize_for_dedup,
    normalize_soft,
    strip_conll_phobert,
    validate_phobert_fidelity,
)

__all__ = [
    "PRAG_LABELS",
    "LEXICAL_LABELS",
    "EVALUATIVE_LABELS",
    "LEXICAL_INDICES",
    "EVALUATIVE_INDICES",
    "POLARITY_LABELS",
    "POLARITY_TO_ID",
    "EMOTION_LABELS",
    "EMOTION_TO_ID",
    "assert_not_protected_test_path",
    "strip_conll_phobert",
    "validate_phobert_fidelity",
    "normalize_for_dedup",
    "normalize_soft",
]
