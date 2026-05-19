"""Line and block segmentation of input text."""
from __future__ import annotations

import re

from noise_cleaner.types import Segment

_BLOCK_SPLIT = re.compile(r"\n\s*\n")


def segment_lines(text: str, ignore_empty: bool = True) -> list[Segment]:
    """Split text into line-level segments.

    Args:
        text: Raw input text.
        ignore_empty: If True, segments containing only whitespace are skipped.

    Returns:
        A list of Segment objects in original order, with character offsets
        relative to the original input text.
    """
    segments: list[Segment] = []
    cursor = 0
    seg_id = 0
    for original_index, line in enumerate(text.splitlines(keepends=False)):
        start = cursor
        end = start + len(line)
        cursor = end + 1  # account for the newline removed by splitlines
        if ignore_empty and not line.strip():
            continue
        segments.append(
            Segment(
                segment_id=seg_id,
                text=line,
                original_index=original_index,
                start_char=start,
                end_char=end,
            )
        )
        seg_id += 1
    return segments


def segment_blocks(text: str, ignore_empty: bool = True) -> list[Segment]:
    """Split text into block-level segments separated by blank lines.

    Args:
        text: Raw input text.
        ignore_empty: If True, blocks containing only whitespace are skipped.

    Returns:
        A list of Segment objects preserving original order and character offsets.
    """
    segments: list[Segment] = []
    seg_id = 0
    original_index = 0
    cursor = 0
    for match in _iter_blocks(text):
        block_text, start, end = match
        if ignore_empty and not block_text.strip():
            original_index += 1
            cursor = end
            continue
        segments.append(
            Segment(
                segment_id=seg_id,
                text=block_text,
                original_index=original_index,
                start_char=start,
                end_char=end,
            )
        )
        seg_id += 1
        original_index += 1
        cursor = end
    _ = cursor  # tracked for clarity but not currently used downstream
    return segments


def _iter_blocks(text: str) -> list[tuple[str, int, int]]:
    """Yield (block_text, start_char, end_char) for each blank-line-separated block."""
    if not text:
        return []
    parts: list[tuple[str, int, int]] = []
    pos = 0
    for m in _BLOCK_SPLIT.finditer(text):
        end = m.start()
        parts.append((text[pos:end], pos, end))
        pos = m.end()
    parts.append((text[pos:], pos, len(text)))
    return parts
