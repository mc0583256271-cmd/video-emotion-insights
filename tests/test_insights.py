"""Tests for insights on synthetic detection data."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from emotion_insights.analyzer import AnalysisResult
from emotion_insights.emotion_classifier import EMOTIONS
from emotion_insights.insights import (
    build_summary,
    detect_change_points,
    detections_csv,
    dominant_emotions,
    overall_distribution,
    overall_dominant,
    summary_json,
    summary_stats,
)
from tests.fakes import one_hot


def make_df(sequences: dict[int, list[str]], step: float = 0.5) -> pd.DataFrame:
    """Build a detections DataFrame from per-face emotion sequences."""
    rows = []
    for face_id, labels in sequences.items():
        for i, label in enumerate(labels):
            pred = one_hot(label)
            rows.append({
                "frame_index": i * 5, "timestamp": i * step, "face_id": face_id,
                "x": 0, "y": 0, "w": 50, "h": 50, "detection_score": 0.9,
                "emotion": label, "confidence": pred.confidence,
                **{f"prob_{e}": p for e, p in pred.probabilities.items()},
            })  # fmt: skip
    columns = ["frame_index", "timestamp", "face_id", "x", "y", "w", "h", "detection_score",
               "emotion", "confidence", *[f"prob_{e}" for e in EMOTIONS]]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def make_result(df: pd.DataFrame) -> AnalysisResult:
    return AnalysisResult(
        media_type="video", detections=df, labels=EMOTIONS, analyzed_frames=4, total_frames=40,
        duration=2.0, processing_seconds=1.234, warnings=["note"],
    )  # fmt: skip


def test_overall_distribution_and_dominant() -> None:
    df = make_df({1: ["happy", "happy", "neutral", "happy"]})
    dist = overall_distribution(df)
    assert dist.to_dict() == {"happy": 75.0, "neutral": 25.0}
    assert overall_dominant(df) == ("happy", 75.0)


def test_empty_inputs() -> None:
    empty = make_df({})
    assert overall_distribution(empty).empty
    assert overall_dominant(empty) is None
    assert detect_change_points(empty) == []


def test_dominant_emotion_per_face() -> None:
    df = make_df({1: ["sad", "sad", "happy"], 2: ["surprise", "neutral", "neutral", "neutral"]})
    table = dominant_emotions(df).set_index("face_id")
    assert table.loc[1, "dominant_emotion"] == "sad"
    assert table.loc[1, "share"] == pytest.approx(66.7)
    assert table.loc[2, "dominant_emotion"] == "neutral"
    assert table.loc[2, "detections"] == 4
    assert table.loc[2, "last_seen"] == pytest.approx(1.5)


def test_dominant_tie_broken_by_mean_probability() -> None:
    df = make_df({1: ["happy", "sad"]})
    df.loc[1, "prob_sad"] = 0.99  # sad is more confident
    assert dominant_emotions(df).loc[0, "dominant_emotion"] == "sad"


def test_change_point_detected_at_switch() -> None:
    df = make_df({1: ["neutral", "neutral", "happy", "happy"]})
    moments = detect_change_points(df)
    assert len(moments) == 1
    m = moments[0]
    assert (m.face_id, m.timestamp, m.from_emotion, m.to_emotion) == (1, 1.0, "neutral", "happy")
    assert m.row_index == 2
    assert m.change == pytest.approx(0.9 - 0.1 / 6, abs=1e-3)


def test_small_changes_are_ignored() -> None:
    df = make_df({1: ["neutral", "happy"]})
    # Near-ties in both frames: the top label flips but the distribution barely moves.
    df.loc[[0, 1], [f"prob_{e}" for e in EMOTIONS]] = 0.02
    df.loc[0, ["prob_neutral", "prob_happy"]] = [0.46, 0.44]
    df.loc[1, ["prob_neutral", "prob_happy"]] = [0.44, 0.46]
    assert detect_change_points(df, threshold=0.35) == []


def test_smoothing_suppresses_single_frame_flicker() -> None:
    df = make_df({1: ["neutral", "neutral", "angry", "neutral", "neutral"]})
    assert len(detect_change_points(df, smoothing=1)) == 2
    assert detect_change_points(df, smoothing=3) == []


def test_change_points_are_per_face() -> None:
    df = make_df({1: ["happy", "happy"], 2: ["sad", "surprise"]})
    moments = detect_change_points(df)
    assert [(m.face_id, m.to_emotion) for m in moments] == [(2, "surprise")]


def test_summary_is_json_serializable() -> None:
    df = make_df({1: ["neutral", "happy", "happy"]})
    result = make_result(df)
    summary = build_summary(result, model_id="some/model", sample_fps=2.0)
    parsed = json.loads(summary_json(summary))
    assert parsed["overall_dominant_emotion"] == {"emotion": "happy", "percent": 66.7}
    assert parsed["stats"]["faces"] == 1
    assert parsed["stats"]["processing_seconds"] == 1.23
    assert parsed["faces"][0]["dominant_emotion"] == "happy"
    assert parsed["notable_moments"][0]["to_emotion"] == "happy"
    assert parsed["model"] == "some/model"
    assert parsed["warnings"] == ["note"]


def test_summary_without_faces() -> None:
    summary = build_summary(make_result(make_df({})))
    assert summary["overall_dominant_emotion"] is None
    assert summary["faces"] == []
    assert summary_stats(make_result(make_df({})))["faces"] == 0


def test_detections_csv_roundtrip() -> None:
    df = make_df({1: ["happy", "sad"]})
    text = detections_csv(df).decode("utf-8")
    assert text.splitlines()[0].startswith("frame_index,timestamp,face_id")
    assert len(text.splitlines()) == 3
