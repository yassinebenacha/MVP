"""Classification of clustered segments into content vs. noise."""
from __future__ import annotations

from noise_cleaner.config import ClassificationConfig
from noise_cleaner.types import (
    ClassificationResult,
    ClassifiedSegment,
    ClusterResult,
)
from noise_cleaner.utils import get_logger

logger = get_logger(__name__)

CONTENT = "content"
NOISE = "noise"


def classify_segments(
    cluster_result: ClusterResult, config: ClassificationConfig
) -> ClassificationResult:
    """Label each clustered segment as content or noise.

    Rules:
        - HDBSCAN noise points (label == -1) -> noise
        - The largest non-noise cluster      -> content
        - Clusters smaller than `small_cluster_threshold` -> noise
        - Other clusters                     -> noise (conservative)

    Edge cases handled:
        - empty input
        - only noise points
        - a single valid cluster

    Args:
        cluster_result: Output of the clustering stage.
        config: Classification configuration.

    Returns:
        A ClassificationResult with per-segment final labels.
    """
    clustered = cluster_result.clustered_segments
    if not clustered:
        return ClassificationResult(
            classified_segments=[], dominant_cluster=None, content_count=0, noise_count=0
        )

    sizes = {label: size for label, size in cluster_result.cluster_sizes.items() if label != -1}

    dominant: int | None = None
    if sizes:
        dominant = max(sizes, key=lambda k: sizes[k])

    # Fallback: if HDBSCAN found no valid cluster at all (everything is -1),
    # the document is too small or too topically diverse for clustering to be
    # informative. In that case we trust regex Phase 1 and keep all segments
    # as content rather than returning an empty result.
    fallback_keep_all = dominant is None
    if fallback_keep_all:
        logger.info(
            "No valid clusters found; falling back to keep-all (regex-trusted) mode."
        )

    classified: list[ClassifiedSegment] = []
    content_count = 0
    noise_count = 0

    for cs in clustered:
        label = cs.cluster_label
        if fallback_keep_all:
            final = CONTENT
            reason = "no_clusters_fallback"
        elif label == -1:
            final = NOISE
            reason = "hdbscan_noise"
        elif label == dominant:
            final = CONTENT
            reason = "dominant_cluster"
        elif cs.cluster_size < config.small_cluster_threshold:
            final = NOISE
            reason = "small_cluster"
        else:
            final = NOISE
            reason = "non_dominant_cluster"

        if final == CONTENT:
            content_count += 1
        else:
            noise_count += 1

        classified.append(
            ClassifiedSegment(
                segment=cs.segment,
                cluster_label=label,
                final_label=final,
                reason=reason,
            )
        )

    return ClassificationResult(
        classified_segments=classified,
        dominant_cluster=dominant,
        content_count=content_count,
        noise_count=noise_count,
    )
