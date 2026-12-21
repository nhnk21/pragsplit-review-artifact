"""Canonical schema constants and development anti-leakage guardrails for ViPragSent PragSplit."""
from __future__ import annotations

from pathlib import Path

PRAG_LABELS: tuple[str, ...] = (
    "implicit",
    "sarcasm",
    "irony",
    "idiom",
    "code_switch",
    "mocking",
)

LEXICAL_LABELS: tuple[str, ...] = ("idiom", "code_switch")
EVALUATIVE_LABELS: tuple[str, ...] = ("implicit", "sarcasm", "irony", "mocking")

LEXICAL_INDICES: tuple[int, ...] = (3, 4)
EVALUATIVE_INDICES: tuple[int, ...] = (0, 1, 2, 5)

POLARITY_LABELS: tuple[str, ...] = ("negative", "neutral", "positive")
POLARITY_TO_ID: dict[str, int] = {k: i for i, k in enumerate(POLARITY_LABELS)}

EMOTION_LABELS: tuple[str, ...] = (
    "anger",
    "disgust",
    "enjoyment",
    "fear",
    "sadness",
    "surprise",
    "other",
)
EMOTION_TO_ID: dict[str, int] = {k: i for i, k in enumerate(EMOTION_LABELS)}

# Hard development forbidden path substrings (never read v1/test or H6 during development)
PROTECTED_TEST_PATTERNS: tuple[str, ...] = (
    "test.jsonl",
    "h6_out_of_source",
    "h6_random",
    "h6_challenge",
    "paired_test_predictions",
)


def assert_not_protected_test_path(path: str | Path) -> None:
    """Raise RuntimeError if a development data pipeline attempts to read a locked test/H6 file."""
    norm = str(path).replace("\\", "/").lower()
    for pat in PROTECTED_TEST_PATTERNS:
        if pat in norm:
            raise RuntimeError(
                f"HELD-OUT GUARD VIOLATION: Attempted to access locked evaluation path: {path}"
            )
