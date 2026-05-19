"""Sentence embedding service using sentence-transformers."""
from __future__ import annotations

import numpy as np

from noise_cleaner.types import EmbeddingResult, Segment
from noise_cleaner.utils import get_logger

logger = get_logger(__name__)

_EXPECTED_DIM = 384  # paraphrase-multilingual-MiniLM-L12-v2


class EmbeddingService:
    """Wrapper around a SentenceTransformer model for batch encoding segments."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        """Initialize the embedding service.

        Args:
            model_name: HuggingFace model identifier.
            device: "cpu" or "cuda".
            batch_size: Batch size used for encoding.
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def load_model(self) -> None:
        """Lazily load the underlying SentenceTransformer model."""
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s (device=%s)", self.model_name, self.device)
        self._model = SentenceTransformer(self.model_name, device=self.device)

    def encode_segments(self, segments: list[Segment]) -> EmbeddingResult:
        """Encode a list of segments into dense embeddings.

        Args:
            segments: Input segments aligned with desired output order.

        Returns:
            An EmbeddingResult whose `embeddings` row order matches `segments`.
        """
        if not segments:
            return EmbeddingResult(
                segments=[],
                embeddings=np.zeros((0, _EXPECTED_DIM), dtype=np.float32),
                model_name=self.model_name,
            )

        self.load_model()
        texts = [s.text for s in segments]
        embeddings = self._model.encode(  # type: ignore[union-attr]
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        self._validate_dim(embeddings)
        return EmbeddingResult(
            segments=segments, embeddings=embeddings, model_name=self.model_name
        )

    @staticmethod
    def _validate_dim(embeddings: np.ndarray) -> None:
        """Validate the embedding dimensionality."""
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2D, got shape {embeddings.shape}")
        if embeddings.shape[1] != _EXPECTED_DIM:
            logger.warning(
                "Embedding dim is %d, expected %d. Proceeding anyway.",
                embeddings.shape[1],
                _EXPECTED_DIM,
            )
