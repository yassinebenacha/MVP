"""UMAP dimensionality reduction."""
from __future__ import annotations

import numpy as np

from noise_cleaner.config import UmapConfig
from noise_cleaner.utils import get_logger

logger = get_logger(__name__)


class UmapReducer:
    """Wrapper around umap-learn for reducing high-dimensional embeddings."""

    def __init__(self, config: UmapConfig) -> None:
        """Initialize the reducer.

        Args:
            config: UMAP configuration parameters.
        """
        self.config = config
        self._reducer = None

    def fit_transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Fit UMAP on the embeddings and return reduced vectors.

        Args:
            embeddings: 2D array of shape (n_samples, n_features).

        Returns:
            2D array of shape (n_samples, n_components).
        """
        self._validate_input(embeddings)
        n_samples = embeddings.shape[0]
        # UMAP requires n_neighbors < n_samples; clamp for tiny inputs.
        n_neighbors = max(2, min(self.config.n_neighbors, n_samples - 1))
        # Spectral init internally requests k = n_components + 1 eigenvectors and
        # needs k < n_samples. Leave a safety margin of 2 to stay strictly below N.
        n_components = max(1, min(self.config.n_components, n_samples - 2))
        # Spectral init needs n_samples > n_components + 1. Prefer "random" otherwise.
        init = "spectral" if n_samples > n_components + 2 else "random"

        reduced = self._run_umap(embeddings, n_components, n_neighbors, init)
        return np.asarray(reduced, dtype=np.float32)

    def _run_umap(
        self,
        embeddings: np.ndarray,
        n_components: int,
        n_neighbors: int,
        init: str,
    ) -> np.ndarray:
        """Run UMAP with a defensive fallback from spectral to random init."""
        import umap

        logger.info(
            "Running UMAP: n_samples=%d, n_components=%d, n_neighbors=%d, init=%s",
            embeddings.shape[0],
            n_components,
            n_neighbors,
            init,
        )
        try:
            self._reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=self.config.min_dist,
                metric=self.config.metric,
                random_state=self.config.random_state,
                init=init,
            )
            return self._reducer.fit_transform(embeddings)
        except (TypeError, ValueError) as exc:
            if init == "random":
                raise
            logger.warning("UMAP spectral init failed (%s); retrying with random init.", exc)
            self._reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=self.config.min_dist,
                metric=self.config.metric,
                random_state=self.config.random_state,
                init="random",
            )
            return self._reducer.fit_transform(embeddings)

    @staticmethod
    def _validate_input(embeddings: np.ndarray) -> None:
        """Validate the embeddings shape before running UMAP."""
        if not isinstance(embeddings, np.ndarray):
            raise TypeError(f"Embeddings must be np.ndarray, got {type(embeddings).__name__}")
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2D, got shape {embeddings.shape}")
        if embeddings.shape[0] < 2:
            raise ValueError(
                f"UMAP requires at least 2 samples, got {embeddings.shape[0]}"
            )
