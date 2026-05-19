# Multilingual Noise Filtering and Text Cleaning

**Master/PFE Research Project**

This repository implements an end-to-end hybrid pipeline for multilingual noise detection and text cleaning using embedding-based clustering.

## Pipeline Architecture

The pipeline consists of 7 stages:

1. **Line/Block Segmentation** - Split input text into processable segments
2. **Regex Filter Phase 1** - Remove obvious noise (URLs, separators, etc.)
3. **Embedding** - Encode segments using `paraphrase-multilingual-MiniLM-L12-v2`
4. **UMAP Reduction** - Reduce embeddings from 384 to 15 dimensions
5. **HDBSCAN Clustering** - Cluster segments with `min_cluster_size=3`
6. **Classification** - Dominant cluster = content, outliers/small clusters = noise
7. **Reconstruction** - Rebuild clean text preserving original order

## Supported Languages

- English
- French
- Arabic

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### CLI

```bash
python -m noise_cleaner.cli --input path/to/noisy.txt --mode line
```

Output will be saved to `output_cleaned.txt`.

### Streamlit Demo

```bash
streamlit run app/streamlit_app.py
```

### Python API

```python
from noise_cleaner.pipeline import NoiseCleaningPipeline
from noise_cleaner.config import load_config

config = load_config("configs/base.yaml")
pipeline = NoiseCleaningPipeline(config)

result = pipeline.run(text="Your noisy text here", segmentation_mode="line")
print(result.clean_text)
```

## Configuration

Edit `configs/base.yaml` to customize:
- Model selection
- UMAP parameters (n_components, n_neighbors, min_dist)
- HDBSCAN parameters (min_cluster_size)
- Segmentation mode
- Random seed for reproducibility

## Testing

```bash
pytest tests/
```

## Project Status

This is an MVP implementation for thesis/PFE research. The architecture is designed to be minimal, readable, and extensible.

## License

MIT
