"""Typed data structures used across the noise cleaning pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Segment:
    """A unit of text produced by segmentation."""

    segment_id: int
    text: str
    original_index: int
    start_char: int
    end_char: int


@dataclass
class RemovedSegment:
    """A segment removed by the regex filter, with a reason."""

    segment: Segment
    reason: str


@dataclass
class FilterResult:
    """Result of the regex filtering phase."""

    kept_segments: list[Segment]
    removed_segments: list[RemovedSegment]

    @property
    def removed_count(self) -> int:
        """Number of removed segments."""
        return len(self.removed_segments)


@dataclass
class EmbeddingResult:
    """Result of the embedding stage."""

    segments: list[Segment]
    embeddings: np.ndarray  # shape (n_segments, embedding_dim)
    model_name: str

    @property
    def dim(self) -> int:
        """Dimensionality of embeddings."""
        return int(self.embeddings.shape[1]) if self.embeddings.size else 0


@dataclass
class ClusteredSegment:
    """A segment annotated with cluster info."""

    segment: Segment
    cluster_label: int
    is_noise: bool
    cluster_size: int


@dataclass
class ClusterResult:
    """Result of the clustering stage."""

    clustered_segments: list[ClusteredSegment]
    cluster_sizes: dict[int, int]
    n_clusters: int
    n_noise: int


@dataclass
class ClassifiedSegment:
    """A segment with a final classification label."""

    segment: Segment
    cluster_label: int
    final_label: str  # "content" or "noise"
    reason: str


@dataclass
class ClassificationResult:
    """Result of the classification stage."""

    classified_segments: list[ClassifiedSegment]
    dominant_cluster: int | None
    content_count: int
    noise_count: int


@dataclass
class PipelineResult:
    """Top-level result of the full pipeline run."""

    original_text: str
    segmented_count: int
    regex_removed_count: int
    embedded_count: int
    reduced_shape: tuple[int, int]
    cluster_summary: dict[str, Any]
    classified_segments: list[ClassifiedSegment]
    clean_text: str
    removed_by_regex: list[RemovedSegment] = field(default_factory=list)
