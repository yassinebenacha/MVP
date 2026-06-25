"""End-to-end orchestration of the noise cleaning pipeline."""
from __future__ import annotations

from typing import Any

from noise_cleaner.classification import classify_segments
from noise_cleaner.clustering import HdbscanClusterer
from noise_cleaner.config import PipelineConfig
from noise_cleaner.embedding import EmbeddingService
from noise_cleaner.reconstruction import reconstruct_clean_text
from noise_cleaner.reduction import UmapReducer
from noise_cleaner.regex_filter import apply_regex_phase1
from noise_cleaner.segmentation import segment_blocks, segment_lines
from noise_cleaner.types import ClassifiedSegment, PipelineResult
from noise_cleaner.utils import get_logger, set_global_seed

logger = get_logger(__name__)


class NoiseCleaningPipeline:
    """Hybrid embedding + clustering pipeline for multilingual noise removal."""

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize the pipeline and its sub-components.

        Args:
            config: Validated pipeline configuration.
        """
        self.config = config
        set_global_seed(config.random_seed)

        self.embedder = EmbeddingService(
            model_name=config.model_name,
            device=config.device,
            batch_size=config.batch_size,
        )
        self.reducer = UmapReducer(config.umap)
        self.clusterer = HdbscanClusterer(config.hdbscan)

    def run(self, text: str, segmentation_mode: str | None = None) -> PipelineResult:
        """Run the full 7-stage pipeline on the input text.

        Args:
            text: Raw input text in any supported language.
            segmentation_mode: "line" or "block". Defaults to the configured mode.

        Returns:
            A PipelineResult bundling intermediate metrics and final clean text.
        """
        mode = segmentation_mode or self.config.segmentation_mode
        ignore_empty = self.config.ignore_empty_segments

        # Stage 1: Segmentation
        if mode == "line":
            segments = segment_lines(text, ignore_empty=ignore_empty)
            recon_mode = "lines"
        elif mode == "block":
            segments = segment_blocks(text, ignore_empty=ignore_empty)
            recon_mode = "blocks"
        else:
            raise ValueError(f"Unknown segmentation_mode: {mode!r}")
        logger.info("Stage 1 (segmentation): %d segments", len(segments))

        # Stage 2: Regex Phase 1
        filter_result = apply_regex_phase1(segments, self.config.regex_filter)
        kept = filter_result.kept_segments
        logger.info(
            "Stage 2 (regex): kept=%d, removed=%d",
            len(kept),
            filter_result.removed_count,
        )

        # Early-out for trivially small inputs.
        if len(kept) < 2:
            classified = [
                ClassifiedSegment(
                    segment=s,
                    cluster_label=-1,
                    final_label="content",
                    reason="too_few_segments_for_clustering",
                )
                for s in kept
            ]
            clean = reconstruct_clean_text(classified, mode=recon_mode)
            return PipelineResult(
                original_text=text,
                segmented_count=len(segments),
                regex_removed_count=filter_result.removed_count,
                embedded_count=len(kept),
                reduced_shape=(len(kept), 0),
                cluster_summary={"n_clusters": 0, "n_noise": 0, "cluster_sizes": {}},
                classified_segments=classified,
                clean_text=clean,
                removed_by_regex=filter_result.removed_segments,
            )

        # Stage 3: Embedding
        emb_result = self.embedder.encode_segments(kept)
        logger.info(
            "Stage 3 (embedding): shape=%s", emb_result.embeddings.shape
        )

        # Stage 4: Optional UMAP
        if self.config.umap.enabled:
            reduced = self.reducer.fit_transform(emb_result.embeddings)
            reduction_method = "umap"
            logger.info("Stage 4 (UMAP): shape=%s", reduced.shape)
        else:
            reduced = emb_result.embeddings
            reduction_method = "none"
            logger.info("Stage 4 (UMAP skipped): shape=%s", reduced.shape)

        # Stage 5: HDBSCAN
        cluster_result = self.clusterer.fit_predict(reduced, kept)
        logger.info(
            "Stage 5 (HDBSCAN): n_clusters=%d, n_noise=%d",
            cluster_result.n_clusters,
            cluster_result.n_noise,
        )

        # Stage 6: Classification
        classification = classify_segments(cluster_result, self.config.classification)
        logger.info(
            "Stage 6 (classify): content=%d, noise=%d, dominant=%s",
            classification.content_count,
            classification.noise_count,
            classification.dominant_cluster,
        )

        # Stage 7: Reconstruction
        clean = reconstruct_clean_text(classification.classified_segments, mode=recon_mode)
        logger.info("Stage 7 (reconstruct): %d chars", len(clean))

        cluster_summary: dict[str, Any] = {
            "n_clusters": cluster_result.n_clusters,
            "n_noise": cluster_result.n_noise,
            "cluster_sizes": cluster_result.cluster_sizes,
            "dominant_cluster": classification.dominant_cluster,
            "reduction_method": reduction_method,
        }

        return PipelineResult(
            original_text=text,
            segmented_count=len(segments),
            regex_removed_count=filter_result.removed_count,
            embedded_count=len(kept),
            reduced_shape=(int(reduced.shape[0]), int(reduced.shape[1])),
            cluster_summary=cluster_summary,
            classified_segments=classification.classified_segments,
            clean_text=clean,
            removed_by_regex=filter_result.removed_segments,
        )
