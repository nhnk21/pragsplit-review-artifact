"""Canonical constants, label spaces, and development anti-leakage path guards."""
from __future__ import annotations

from pathlib import Path

PRAG_HEADS: tuple[str, ...] = (
    "implicit",
    "sarcasm",
    "irony",
    "idiom",
    "code_switch",
    "mocking",
)

LEXICAL_HEADS: tuple[str, ...] = ("idiom", "code_switch")
EVAL_HEADS: tuple[str, ...] = ("implicit", "sarcasm", "irony", "mocking")

PRAG_HEAD_TO_IDX: dict[str, int] = {h: i for i, h in enumerate(PRAG_HEADS)}
LEXICAL_INDICES: tuple[int, ...] = tuple(PRAG_HEAD_TO_IDX[h] for h in LEXICAL_HEADS)  # (3, 4)
EVAL_INDICES: tuple[int, ...] = tuple(PRAG_HEAD_TO_IDX[h] for h in EVAL_HEADS)        # (0, 1, 2, 5)

POLARITY_LABELS: tuple[str, ...] = ("negative", "neutral", "positive")
POLARITY_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(POLARITY_LABELS)}

# Canonical alphabetical-with-other order matching evaluate_benchmark.py
EMOTION_LABELS: tuple[str, ...] = (
    "anger",
    "disgust",
    "enjoyment",
    "fear",
    "sadness",
    "surprise",
    "other",
)
EMOTION_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(EMOTION_LABELS)}

IGNORE_INDEX: int = -100

DEFAULT_PILOT_SEEDS: tuple[int, ...] = (17, 29, 43, 59, 71)

_FORBIDDEN_FILENAMES: tuple[str, ...] = (
    "test.jsonl",
    "test_clean.jsonl",
    "v1_test.jsonl",
    "v1_test_clean.jsonl",
    "h6_random_600_gold.jsonl",
    "h6_challenge_400_gold.jsonl",
)

_FORBIDDEN_FILENAME_PREFIXES: tuple[str, ...] = (
    "h6_",
    "v1_test",
    "test_clean",
)

_FORBIDDEN_FILENAME_SUFFIXES: tuple[str, ...] = (
    "_test.jsonl",
    "_test_clean.jsonl",
)

_FORBIDDEN_PATH_SEGMENTS: tuple[str, ...] = (
    "h6_out_of_source",
    "frozen_gold",
    "h6",
    "h4_test",
    "v1_test",
)


def is_protected_test_path(path: str | Path) -> bool:
    """Return True if path refers to sealed v1/test, H4-test, or H6 files."""
    p = Path(path)
    norm_parts = [part.lower() for part in p.parts]
    fname = p.name.lower()

    if fname in _FORBIDDEN_FILENAMES:
        return True
    if any(fname.startswith(pref) for pref in _FORBIDDEN_FILENAME_PREFIXES):
        return True
    if any(fname.endswith(suf) for suf in _FORBIDDEN_FILENAME_SUFFIXES):
        return True
    if any(seg in _FORBIDDEN_PATH_SEGMENTS for seg in norm_parts):
        return True

    # Block explicit v1/test patterns anywhere in normalized path
    norm_str = p.as_posix().lower()
    if "/v1/test" in norm_str or norm_str.endswith("v1/test"):
        return True
    return False


def assert_dev_safe_path(path: str | Path, allow_test_eval: bool = False) -> Path:
    """Enforce development hard guard against reading v1/test or H6 files.

    Raises PermissionError if a forbidden path is accessed while allow_test_eval=False.
    """
    p = Path(path)
    if not allow_test_eval and is_protected_test_path(p):
        raise PermissionError(
            f"HELD-OUT GUARD VIOLATION: Refusing to access sealed confirmatory path '{p}' "
            f"while allow_test_eval=False. development must strictly use dev/H4-dev sandboxes."
        )
    return p
