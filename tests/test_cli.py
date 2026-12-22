"""Tests for the command-line argument parsing."""

from __future__ import annotations

from pathlib import Path

from emotion_insights.__main__ import parse_args
from emotion_insights.emotion_classifier import DEFAULT_MODEL_ID


def test_parse_args_defaults() -> None:
    args = parse_args(["clip.mp4"])
    assert args.file == Path("clip.mp4")
    assert args.fps == 2.0
    assert args.model == DEFAULT_MODEL_ID
    assert args.output_dir is None
    assert args.revision is None


def test_parse_args_options() -> None:
    args = parse_args(
        ["a.jpg", "--fps", "4", "--output-dir", "out", "--model", "x/y", "--revision", "abc123"]
    )
    assert (args.fps, args.output_dir, args.model, args.revision) == (
        4.0,
        Path("out"),
        "x/y",
        "abc123",
    )
