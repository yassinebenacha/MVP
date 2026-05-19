"""Reconstruct clean text from classified segments."""
from __future__ import annotations

from noise_cleaner.classification import CONTENT
from noise_cleaner.types import ClassifiedSegment


def reconstruct_clean_text(
    segments: list[ClassifiedSegment], mode: str = "lines"
) -> str:
    """Rebuild text using only content segments, preserving original order.

    Args:
        segments: Classified segments from the pipeline.
        mode: "lines" joins with single newlines; "blocks" joins with blank lines.

    Returns:
        Reconstructed clean text as a single string.
    """
    if mode not in {"lines", "blocks"}:
        raise ValueError(f"Unsupported reconstruction mode: {mode!r}")

    content_segments = [s for s in segments if s.final_label == CONTENT]
    content_segments.sort(key=lambda s: s.segment.original_index)

    separator = "\n" if mode == "lines" else "\n\n"
    return separator.join(s.segment.text for s in content_segments)
