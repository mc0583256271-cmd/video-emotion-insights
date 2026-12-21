"""Drawing face boxes/labels on frames and building Plotly charts from analysis results."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from emotion_insights.face_detector import Box
from emotion_insights.video_io import Frame

EMOTION_COLORS: dict[str, str] = {
    "angry": "#D62728",
    "disgust": "#8C564B",
    "fear": "#9467BD",
    "happy": "#F2B701",
    "neutral": "#7F7F7F",
    "sad": "#1F77B4",
    "surprise": "#2CA02C",
}
DEFAULT_COLOR = "#17BECF"
PROB_PREFIX = "prob_"


@dataclass(frozen=True)
class Annotation:
    """What to draw for one face: its box, track ID and predicted emotion."""

    box: Box
    face_id: int
    label: str
    confidence: float


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    """Convert ``#RRGGBB`` to an OpenCV BGR tuple."""
    value = color.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def emotion_color(label: str) -> str:
    """Hex color used for an emotion everywhere in the app."""
    return EMOTION_COLORS.get(label, DEFAULT_COLOR)


def draw_annotations(frame: Frame, annotations: list[Annotation]) -> Frame:
    """Return a copy of ``frame`` with a box and an ``ID<n> emotion xx%`` label per face."""
    canvas = frame.copy()
    height = canvas.shape[0]
    scale = max(0.4, min(1.0, height / 720))
    thickness = max(1, round(2 * scale))
    for ann in annotations:
        color = hex_to_bgr(emotion_color(ann.label))
        x, y, w, h = ann.box.x, ann.box.y, ann.box.w, ann.box.h
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness + 1)
        text = f"ID{ann.face_id} {ann.label} {ann.confidence:.0%}"  # Hershey fonts lack a clean "#"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, thickness)
        top = y - th - baseline - 4 if y - th - baseline - 4 > 0 else y + h
        cv2.rectangle(canvas, (x, top), (x + tw + 6, top + th + baseline + 4), color, -1)
        cv2.putText(
            canvas,
            text,
            (x + 3, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6 * scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return canvas


def probability_columns(df: pd.DataFrame) -> list[str]:
    """Names of the per-emotion probability columns in a detections DataFrame."""
    return [c for c in df.columns if c.startswith(PROB_PREFIX)]


def timeline_figure(df: pd.DataFrame, face_id: int) -> go.Figure:
    """Line chart of every emotion's probability over time for one face."""
    face = df[df["face_id"] == face_id].sort_values("timestamp")
    long = face.melt(
        id_vars=["timestamp"],
        value_vars=probability_columns(df),
        var_name="emotion",
        value_name="p",
    )
    long["emotion"] = long["emotion"].str.removeprefix(PROB_PREFIX)
    fig = px.line(
        long,
        x="timestamp",
        y="p",
        color="emotion",
        markers=True,
        color_discrete_map=EMOTION_COLORS,
        labels={"timestamp": "Time (s)", "p": "Probability", "emotion": "Emotion"},
    )
    fig.update_layout(
        yaxis_range=[0, 1],
        height=340,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        title=f"Face #{face_id}: emotion probability over time",
    )
    return fig


def distribution_figure(distribution: pd.Series) -> go.Figure:
    """Horizontal bar chart of emotion shares (percentages)."""
    data = distribution.sort_values()
    fig = go.Figure(
        go.Bar(
            x=data.to_numpy(),
            y=data.index.tolist(),
            orientation="h",
            marker_color=[emotion_color(str(e)) for e in data.index],
            text=[f"{v:.0f}%" for v in data.to_numpy()],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=300,
        margin={"l": 10, "r": 30, "t": 30, "b": 10},
        xaxis_title="Share of detections (%)",
        xaxis_range=[0, 110],
        title="Overall emotion mix",
    )
    return fig
