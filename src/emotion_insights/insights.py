"""Turning per-frame detections into insights: dominant emotions, notable changes, summaries."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from emotion_insights import __version__
from emotion_insights.analyzer import AnalysisResult
from emotion_insights.visualize import PROB_PREFIX, probability_columns


@dataclass(frozen=True)
class NotableMoment:
    """A sharp change in one face's expression between two consecutive analyzed frames."""

    face_id: int
    timestamp: float
    frame_index: int
    row_index: int
    from_emotion: str
    to_emotion: str
    change: float  # total-variation distance between the two distributions, in [0, 1]


def overall_distribution(df: pd.DataFrame) -> pd.Series:
    """Percentage of all face detections per top emotion, highest first."""
    if df.empty:
        return pd.Series(dtype=float, name="percent")
    shares = df["emotion"].value_counts(normalize=True) * 100
    return shares.rename("percent").sort_values(ascending=False)


def overall_dominant(df: pd.DataFrame) -> tuple[str, float] | None:
    """The most frequent emotion across all detections and its percentage, or ``None``."""
    distribution = overall_distribution(df)
    if distribution.empty:
        return None
    return str(distribution.index[0]), float(distribution.iloc[0])


def dominant_emotions(df: pd.DataFrame) -> pd.DataFrame:
    """One row per face: dominant emotion, its share (%), detection count and time span.

    The dominant emotion is the most frequent top label; ties are broken by the higher mean
    probability of the tied emotions.
    """
    columns = ["face_id", "dominant_emotion", "share", "detections", "first_seen", "last_seen",
               "mean_confidence"]  # fmt: skip
    rows: list[dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame(rows, columns=columns)
    for face_id, face in df.groupby("face_id", sort=True):
        counts = face["emotion"].value_counts()
        tied = counts[counts == counts.max()].index
        mean_probs = {e: face.get(f"{PROB_PREFIX}{e}", pd.Series([0.0])).mean() for e in tied}
        dominant = max(tied, key=lambda e: (mean_probs[e], e))
        rows.append({
            "face_id": int(face_id),  # type: ignore[call-overload]
            "dominant_emotion": str(dominant),
            "share": round(float(counts[dominant]) / len(face) * 100, 1),
            "detections": len(face),
            "first_seen": float(face["timestamp"].min()),
            "last_seen": float(face["timestamp"].max()),
            "mean_confidence": round(float(face["confidence"].mean()), 3),
        })  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def detect_change_points(
    df: pd.DataFrame, threshold: float = 0.35, smoothing: int = 1
) -> list[NotableMoment]:
    """Find moments where a face's top emotion changes and its distribution shifts sharply.

    For each face, consecutive analyzed frames are compared. A moment is reported when the top
    emotion differs *and* the total-variation distance ``0.5 * sum(|p - q|)`` between the two
    probability vectors is at least ``threshold``. ``smoothing`` > 1 applies a rolling mean over that
    many frames first, which suppresses single-frame flicker.
    """
    prob_cols = probability_columns(df)
    if df.empty or not prob_cols:
        return []
    labels = [c.removeprefix(PROB_PREFIX) for c in prob_cols]
    moments: list[NotableMoment] = []
    for face_id, face in df.groupby("face_id", sort=True):
        face = face.sort_values("timestamp")
        probs = face[prob_cols].rolling(max(1, smoothing), min_periods=1).mean().to_numpy()
        for i in range(1, len(face)):
            prev, cur = probs[i - 1], probs[i]
            before, after = labels[int(np.argmax(prev))], labels[int(np.argmax(cur))]
            change = 0.5 * float(np.abs(cur - prev).sum())
            if before != after and change >= threshold:
                row = face.iloc[i]
                moments.append(
                    NotableMoment(
                        face_id=int(face_id),  # type: ignore[call-overload]
                        timestamp=float(row["timestamp"]),
                        frame_index=int(row["frame_index"]),
                        row_index=int(face.index[i]),
                        from_emotion=before,
                        to_emotion=after,
                        change=round(change, 3),
                    )
                )
    return sorted(moments, key=lambda m: (m.timestamp, m.face_id))


def summary_stats(result: AnalysisResult) -> dict[str, Any]:
    """Headline numbers for an analysis run."""
    return {
        "media_type": result.media_type,
        "faces": result.face_count,
        "detections": len(result.detections),
        "analyzed_frames": result.analyzed_frames,
        "total_frames": result.total_frames,
        "duration_seconds": round(result.duration, 2),
        "processing_seconds": round(result.processing_seconds, 2),
        "truncated": result.truncated,
        "skipped_small_faces": result.skipped_small_faces,
    }


def build_summary(
    result: AnalysisResult,
    moments: list[NotableMoment] | None = None,
    model_id: str | None = None,
    sample_fps: float | None = None,
) -> dict[str, Any]:
    """A JSON-serializable summary of the analysis (stats, dominant emotions, notable moments)."""
    df = result.detections
    moments = detect_change_points(df) if moments is None else moments
    dominant = overall_dominant(df)
    return {
        "app_version": __version__,
        "model": model_id,
        "sample_fps": sample_fps,
        "stats": summary_stats(result),
        "overall_dominant_emotion": (
            {"emotion": dominant[0], "percent": round(dominant[1], 1)} if dominant else None
        ),
        "overall_distribution_percent": {
            str(k): round(float(v), 1) for k, v in overall_distribution(df).items()
        },
        "faces": dominant_emotions(df).to_dict(orient="records"),
        "notable_moments": [asdict(m) for m in moments],
        "warnings": list(result.warnings),
    }


def summary_json(summary: dict[str, Any]) -> str:
    """Pretty-printed JSON for a summary dict."""
    return json.dumps(summary, indent=2, ensure_ascii=False)


def detections_csv(df: pd.DataFrame) -> bytes:
    """Per-frame detections as UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")
