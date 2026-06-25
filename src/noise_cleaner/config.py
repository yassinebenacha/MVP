"""Typed configuration objects for the noise cleaning pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class RegexConfig(BaseModel):
    """Toggles for individual regex filter rules."""

    remove_urls: bool = True
    remove_emails: bool = True
    remove_separators: bool = True
    remove_markdown_images: bool = True
    remove_markdown_fences: bool = True
    remove_standalone_symbols: bool = True
    remove_repeated_punctuation: bool = True


class UmapConfig(BaseModel):
    """UMAP dimensionality reduction parameters."""

    enabled: bool = True
    n_components: int = 15
    n_neighbors: int = 15
    min_dist: float = 0.1
    metric: str = "cosine"
    random_state: int = 42


class HdbscanConfig(BaseModel):
    """HDBSCAN clustering parameters."""

    min_cluster_size: int = 3
    min_samples: int | None = None
    metric: str = "euclidean"


class ClassificationConfig(BaseModel):
    """Classification stage parameters."""

    small_cluster_threshold: int = 3


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration."""

    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: Literal["cpu", "cuda"] = "cpu"
    batch_size: int = 32

    segmentation_mode: Literal["line", "block"] = "line"
    ignore_empty_segments: bool = True

    regex_filter: RegexConfig = Field(default_factory=RegexConfig)
    umap: UmapConfig = Field(default_factory=UmapConfig)
    hdbscan: HdbscanConfig = Field(default_factory=HdbscanConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)

    random_seed: int = 42


def load_config(path: str | Path) -> PipelineConfig:
    """Load a PipelineConfig from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        A validated PipelineConfig instance.
    """
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return PipelineConfig(**raw)


def default_config() -> PipelineConfig:
    """Return a default PipelineConfig with built-in defaults."""
    return PipelineConfig()
