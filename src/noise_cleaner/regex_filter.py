"""Conservative regex-based noise filtering (Phase 1)."""
from __future__ import annotations

import re

from noise_cleaner.config import RegexConfig
from noise_cleaner.types import FilterResult, RemovedSegment, Segment

# Compiled patterns
_URL_ONLY = re.compile(r"^\s*(https?://|www\.)\S+\s*$", re.IGNORECASE)
_EMAIL_ONLY = re.compile(r"^\s*[\w.+-]+@[\w-]+\.[\w.-]+\s*$")
_SEPARATOR = re.compile(r"^\s*[-_=*~]{3,}\s*$")
_MD_FENCE = re.compile(r"^\s*```.*$")
_STANDALONE_SYMBOL = re.compile(r"^\s*[^\w\s]{1,3}\s*$", re.UNICODE)
_REPEATED_PUNCT = re.compile(r"^\s*([!?.,#@$%^&*]){4,}\s*$")
# Nouvelle Regex pour détecter une ligne contenant uniquement une image Markdown
_MD_IMAGE = re.compile(r"^\s*!\[.*?\]\(\s*\S+\s*\)\s*$")


def apply_regex_phase1(segments: list[Segment], config: RegexConfig) -> FilterResult:
    """Apply Phase 1 regex filtering to segments.

    This stage removes only obvious, high-confidence noise so that valid
    natural-language text in any language survives unchanged.

    Args:
        segments: Segments to be filtered.
        config: Toggles controlling which rules are applied.

    Returns:
        A FilterResult with kept segments and removed segments annotated by reason.
    """
    kept: list[Segment] = []
    removed: list[RemovedSegment] = []

    for seg in segments:
        reason = _match_noise_rule(seg.text, config)
        if reason is None:
            kept.append(seg)
        else:
            removed.append(RemovedSegment(segment=seg, reason=reason))

    return FilterResult(kept_segments=kept, removed_segments=removed)


def _match_noise_rule(text: str, config: RegexConfig) -> str | None:
    """Return a removal reason string if text matches a noise rule, else None."""
    if config.remove_urls and _URL_ONLY.match(text):
        return "url_only_line"
    if config.remove_emails and _EMAIL_ONLY.match(text):
        return "email_only_line"
    if config.remove_separators and _SEPARATOR.match(text):
        return "separator_line"
    if config.remove_markdown_fences and _MD_FENCE.match(text):
        return "markdown_fence"
    if config.remove_markdown_images and _MD_IMAGE.match(text):
        return "markdown_image"
    if config.remove_repeated_punctuation and _REPEATED_PUNCT.match(text):
        return "repeated_punctuation_banner"
    if config.remove_standalone_symbols and _STANDALONE_SYMBOL.match(text):
        return "standalone_symbol"
    return None