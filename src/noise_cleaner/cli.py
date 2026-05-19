"""Command-line interface for the noise cleaning pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from noise_cleaner.config import default_config, load_config
from noise_cleaner.pipeline import NoiseCleaningPipeline


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="noise_cleaner",
        description="Multilingual noise filtering and text cleaning pipeline.",
    )
    parser.add_argument(
        "--input", "-i", required=True, type=Path, help="Path to the input text file."
    )
    parser.add_argument(
        "--mode",
        "-m",
        choices=["line", "block"],
        default="line",
        help="Segmentation mode (default: line).",
    )
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=None,
        help="Optional path to a YAML config file.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("output_cleaned.txt"),
        help="Path to write cleaned text (default: output_cleaned.txt).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entry point.

    Args:
        argv: Optional argument list (defaults to sys.argv[1:]).

    Returns:
        Exit code.
    """
    args = build_parser().parse_args(argv)

    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        return 1

    config = load_config(args.config) if args.config else default_config()

    text = args.input.read_text(encoding="utf-8")
    pipeline = NoiseCleaningPipeline(config)
    result = pipeline.run(text=text, segmentation_mode=args.mode)

    args.output.write_text(result.clean_text, encoding="utf-8")

    print("=== Noise Cleaner Summary ===")
    print(f"Input file       : {args.input}")
    print(f"Segmentation mode: {args.mode}")
    print(f"Total segments   : {result.segmented_count}")
    print(f"Removed by regex : {result.regex_removed_count}")
    print(f"Embedded         : {result.embedded_count}")
    print(f"Reduced shape    : {result.reduced_shape}")
    print(f"Clusters         : {result.cluster_summary.get('n_clusters')}")
    print(f"HDBSCAN noise    : {result.cluster_summary.get('n_noise')}")
    print(f"Content kept     : {sum(1 for s in result.classified_segments if s.final_label == 'content')}")
    print(f"Output           : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
