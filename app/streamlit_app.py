"""Minimal Streamlit demo for the noise cleaning pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

# Make `src/` importable when running `streamlit run app/streamlit_app.py`.
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

from noise_cleaner.config import default_config, load_config  # noqa: E402
from noise_cleaner.pipeline import NoiseCleaningPipeline  # noqa: E402


def _source_version() -> tuple[tuple[str, float], ...]:
    """Return a lightweight version key for Streamlit's pipeline cache."""
    source_dir = SRC / "noise_cleaner"
    return tuple(
        sorted((path.name, path.stat().st_mtime) for path in source_dir.glob("*.py"))
    )


@st.cache_resource(show_spinner=False)
def _get_pipeline(
    config_path: str | None,
    source_version: tuple[tuple[str, float], ...],
) -> NoiseCleaningPipeline:
    """Build and cache a pipeline instance keyed by config path."""
    _ = source_version
    config = load_config(config_path) if config_path else default_config()
    return NoiseCleaningPipeline(config)


def main() -> None:
    """Render the Streamlit UI."""
    st.set_page_config(page_title="Multilingual Noise Cleaner", layout="wide")
    st.title("Multilingual Noise Cleaner")
    st.caption(
        "Hybrid pipeline: regex + multilingual embeddings + UMAP + HDBSCAN. "
        "Supports English, French, Arabic."
    )

    default_cfg_path = ROOT / "configs" / "base.yaml"
    cfg_path_str = str(default_cfg_path) if default_cfg_path.exists() else None

    with st.sidebar:
        st.header("Settings")
        mode = st.selectbox("Segmentation mode", options=["line", "block"], index=0)
        use_default_cfg = st.checkbox("Use configs/base.yaml", value=cfg_path_str is not None)
        if st.button("Reset pipeline cache"):
            _get_pipeline.clear()
            st.rerun()

    text = st.text_area(
        "Input text",
        height=300,
        placeholder="Paste noisy multilingual text here...",
    )

    run_clicked = st.button("Run pipeline", type="primary")

    if run_clicked:
        if not text.strip():
            st.warning("Please provide some input text.")
            return

        with st.spinner("Running pipeline..."):
            pipeline = _get_pipeline(
                cfg_path_str if use_default_cfg else None,
                _source_version(),
            )
            result = pipeline.run(text=text, segmentation_mode=mode)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total segments", result.segmented_count)
        col2.metric("Removed by regex", result.regex_removed_count)
        col3.metric(
            "Content kept",
            sum(1 for s in result.classified_segments if s.final_label == "content"),
        )

        st.subheader("Cleaned text")
        st.text_area("Output", value=result.clean_text, height=300)

        with st.expander("Cluster summary"):
            st.json(result.cluster_summary)


if __name__ == "__main__":
    main()
