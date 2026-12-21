"""Tests for drawing helpers and Plotly chart builders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from emotion_insights.face_detector import Box
from emotion_insights.visualize import (
    EMOTION_COLORS,
    Annotation,
    distribution_figure,
    draw_annotations,
    emotion_color,
    hex_to_bgr,
    probability_columns,
    timeline_figure,
)
from tests.test_insights import make_df


def test_hex_to_bgr() -> None:
    assert hex_to_bgr("#FF8000") == (0, 128, 255)


def test_emotion_color_known_and_unknown() -> None:
    assert emotion_color("happy") == EMOTION_COLORS["happy"]
    assert emotion_color("bored").startswith("#")


def test_draw_annotations_does_not_modify_input() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    out = draw_annotations(frame, [Annotation(Box(50, 60, 80, 80), 1, "happy", 0.91)])
    assert frame.sum() == 0
    assert out.shape == frame.shape
    assert out.sum() > 0
    # Box color is the "happy" color (BGR) on the box edge.
    assert tuple(out[100, 50]) == hex_to_bgr(EMOTION_COLORS["happy"])


def test_draw_label_below_box_at_top_edge() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    out = draw_annotations(frame, [Annotation(Box(10, 0, 60, 60), 2, "sad", 0.5)])
    assert out[61:80, 10:60].sum() > 0  # label drawn under the box


def test_probability_columns() -> None:
    df = make_df({1: ["happy"]})
    assert probability_columns(df)[0] == "prob_angry"
    assert len(probability_columns(df)) == 7


def test_timeline_figure_has_one_trace_per_emotion() -> None:
    df = make_df({1: ["neutral", "happy", "happy"], 2: ["sad"]})
    fig = timeline_figure(df, face_id=1)
    assert len(fig.data) == 7
    happy = next(trace for trace in fig.data if trace.name == "happy")
    assert list(happy.x) == [0.0, 0.5, 1.0]
    assert "Face #1" in fig.layout.title.text


def test_distribution_figure() -> None:
    fig = distribution_figure(pd.Series({"happy": 75.0, "neutral": 25.0}))
    bar = fig.data[0]
    assert list(bar.y) == ["neutral", "happy"]
    assert list(bar.text) == ["25%", "75%"]
