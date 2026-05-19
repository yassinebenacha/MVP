"""HDBSCAN clustering of reduced embedding vectors."""
from __future__ import annotations

from collections import Counter

import numpy as np

from noise_cleaner.config import HdbscanConfig
from noise_cleaner.types import ClusteredSegment, ClusterResult, Segment
from noise_cleaner.utils import get_logger

logger = get_logger(__name__)


class HdbscanClusterer:
    """Wrapper around hdbscan.HDBSCAN with convenience output."""

    def __init__(self, config: HdbscanConfig) -> None:
        """Initialize the clusterer.

        Args:
            config: HDBSCAN configuration.
        """
        self.config = config
        self._model = None

    def fit_predict(
        self, vectors: np.ndarray, segments: list[Segment]
    ) -> ClusterResult:
        """Run HDBSCAN and return per-segment cluster annotations.

        Args:
            vectors: Reduced 2D array (n_samples, n_components).
            segments: Segments aligned 1:1 with vectors.

        Returns:
            A ClusterResult containing clustered segments and a size summary.
        """
        if vectors.shape[0] != len(segments):
            raise ValueError(
                f"Vector/segment length mismatch: {vectors.shape[0]} vs {len(segments)}"
            )

        if len(segments) == 0:
            return ClusterResult(
                clustered_segments=[], cluster_sizes={}, n_clusters=0, n_noise=0
            )

        import hdbscan

        min_cluster_size = max(2, min(self.config.min_cluster_size, len(segments)))
        logger.info(
            "Running HDBSCAN: n_samples=%d, min_cluster_size=%d",
            len(segments),
            min_cluster_size,
        )
        self._model = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=self.config.min_samples,
            metric=self.config.metric,
        )
        labels = self._model.fit_predict(vectors)

        sizes = dict(Counter(int(label) for label in labels))
        clustered: list[ClusteredSegment] = []
        for seg, label in zip(segments, labels, strict=True):
            label_int = int(label)
            clustered.append(
                ClusteredSegment(
                    segment=seg,
                    cluster_label=label_int,
                    is_noise=label_int == -1,
                    cluster_size=sizes.get(label_int, 0),
                )
            )

        n_clusters = sum(1 for k in sizes if k != -1)
        n_noise = sizes.get(-1, 0)
        return ClusterResult(
            clustered_segments=clustered,
            cluster_sizes=sizes,
            n_clusters=n_clusters,
            n_noise=n_noise,
        )
