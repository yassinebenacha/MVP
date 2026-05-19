"""Smoke test for the end-to-end noise cleaning pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make src/ importable without installation.
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from noise_cleaner.config import default_config  # noqa: E402
from noise_cleaner.pipeline import NoiseCleaningPipeline  # noqa: E402
from noise_cleaner.types import PipelineResult  # noqa: E402


SAMPLE_TEXT = """\
================================
https://example.com/page
The quick brown fox jumps over the lazy dog. This is a normal English sentence.
Machine learning models can process multilingual data effectively.
Natural language processing is a fascinating field of study.
Le renard brun rapide saute par-dessus le chien paresseux dans la forêt.
Les modèles de langage multilingues sont très utiles pour le traitement de texte.
L'apprentissage automatique transforme la manière dont nous analysons les données.
الذكاء الاصطناعي يغير العالم بسرعة كبيرة جدا في كل المجالات.
معالجة اللغة الطبيعية مجال مثير للاهتمام والبحث العلمي المتقدم.
النماذج متعددة اللغات قادرة على فهم النصوص بلغات مختلفة بكفاءة عالية.
--------------------------------
contact@example.com
```
###
!!!!!!!!
"""


@pytest.fixture(scope="module")
def pipeline_result() -> PipelineResult:
    """Run the pipeline once for the entire module."""
    config = default_config()
    pipeline = NoiseCleaningPipeline(config)
    return pipeline.run(text=SAMPLE_TEXT, segmentation_mode="line")


def test_pipeline_returns_string(pipeline_result: PipelineResult) -> None:
    """The pipeline must return a non-None string as clean_text."""
    assert isinstance(pipeline_result.clean_text, str)


def test_result_object_is_populated(pipeline_result: PipelineResult) -> None:
    """Core fields of the PipelineResult must be populated."""
    assert pipeline_result.segmented_count > 0
    assert pipeline_result.regex_removed_count >= 1  # at least one obvious noise line
    assert pipeline_result.embedded_count >= 0
    assert isinstance(pipeline_result.reduced_shape, tuple)
    assert len(pipeline_result.reduced_shape) == 2
    assert isinstance(pipeline_result.cluster_summary, dict)
    assert len(pipeline_result.classified_segments) > 0


def test_segment_order_preserved(pipeline_result: PipelineResult) -> None:
    """Reconstructed clean text must preserve original input ordering."""
    content_segments = [
        s for s in pipeline_result.classified_segments if s.final_label == "content"
    ]
    indices = [s.segment.original_index for s in content_segments]
    assert indices == sorted(indices), "Original order must be preserved"

    # And the clean_text should contain content lines in the same order.
    if content_segments:
        ordered_lines = [
            s.segment.text
            for s in sorted(content_segments, key=lambda s: s.segment.original_index)
        ]
        clean_lines = pipeline_result.clean_text.split("\n")
        assert clean_lines == ordered_lines


def test_regex_removed_obvious_noise(pipeline_result: PipelineResult) -> None:
    """The regex stage must remove at least the URL/separator/fence lines."""
    reasons = {r.reason for r in pipeline_result.removed_by_regex}
    # We don't assert every reason fires, but at least one obvious rule must.
    assert reasons, "Expected at least one regex-removed segment"
