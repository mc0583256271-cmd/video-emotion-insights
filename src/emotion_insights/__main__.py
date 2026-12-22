"""Command-line entry point: ``python -m emotion_insights FILE [--fps 2] [--output-dir DIR]``.

Analyzes an image or video with the real model and prints the JSON summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from emotion_insights.analyzer import AnalysisConfig, EmotionAnalyzer
from emotion_insights.emotion_classifier import DEFAULT_MODEL_ID, HFEmotionClassifier
from emotion_insights.face_detector import MediaPipeFaceDetector
from emotion_insights.insights import build_summary, detections_csv, summary_json
from emotion_insights.video_io import MediaError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(prog="emotion_insights", description=__doc__)
    parser.add_argument("file", type=Path, help="image (.jpg/.png) or video (.mp4/.mov)")
    parser.add_argument("--fps", type=float, default=2.0, help="frames analyzed per second")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model id")
    parser.add_argument(
        "--revision", help="model commit hash (required for models other than the default)"
    )
    parser.add_argument("--output-dir", type=Path, help="write annotated video and CSV here")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs the real model
    """Run the analysis and print the summary; returns a process exit code."""
    args = parse_args(argv)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    classifier = HFEmotionClassifier.from_pretrained(args.model, revision=args.revision)
    try:
        with MediaPipeFaceDetector() as detector:
            analyzer = EmotionAnalyzer(detector, classifier, AnalysisConfig(sample_fps=args.fps))
            result = analyzer.analyze_file(args.file, args.output_dir)
    except (MediaError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.output_dir:
        (args.output_dir / "detections.csv").write_bytes(detections_csv(result.detections))
    print(summary_json(build_summary(result, model_id=args.model, sample_fps=args.fps)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
