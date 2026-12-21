"""Face detection with MediaPipe, plus box utilities shared by the rest of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

from emotion_insights.video_io import Frame


@dataclass(frozen=True)
class Box:
    """An axis-aligned face box in pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    score: float = 1.0

    @property
    def area(self) -> int:
        """Box area in pixels."""
        return max(self.w, 0) * max(self.h, 0)

    @property
    def center(self) -> tuple[float, float]:
        """Box center ``(cx, cy)``."""
        return (self.x + self.w / 2, self.y + self.h / 2)


class FaceDetector(Protocol):
    """Anything that returns face boxes for a BGR frame."""

    def detect(self, frame: Frame) -> list[Box]:
        """Return the faces found in ``frame``."""
        ...


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes (0.0 when they do not overlap)."""
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def clip_box(box: Box, width: int, height: int) -> Box:
    """Clip ``box`` to the image bounds."""
    x1, y1 = max(0, box.x), max(0, box.y)
    x2, y2 = min(width, box.x + box.w), min(height, box.y + box.h)
    return Box(x1, y1, max(0, x2 - x1), max(0, y2 - y1), box.score)


def crop_face(frame: Frame, box: Box, margin: float = 0.2) -> Frame:
    """Crop a face from ``frame`` with ``margin`` (fraction of box size) added on every side."""
    height, width = frame.shape[:2]
    dx, dy = int(box.w * margin), int(box.h * margin)
    padded = clip_box(Box(box.x - dx, box.y - dy, box.w + 2 * dx, box.h + 2 * dy), width, height)
    return frame[padded.y : padded.y + padded.h, padded.x : padded.x + padded.w]


class MediaPipeFaceDetector:
    """Wrapper around MediaPipe Face Detection (BlazeFace, CPU-only, bundled weights).

    Args:
        min_confidence: minimum detection score to keep a face.
        model_selection: 0 = short-range model (faces within ~2 m), 1 = full-range (~5 m).
    """

    def __init__(self, min_confidence: float = 0.5, model_selection: int = 1) -> None:
        import mediapipe as mp

        self._detector: Any = mp.solutions.face_detection.FaceDetection(
            model_selection=model_selection, min_detection_confidence=min_confidence
        )

    def detect(self, frame: Frame) -> list[Box]:
        """Detect faces in a BGR frame and return boxes in pixel coordinates."""
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._detector.process(np.ascontiguousarray(rgb))
        boxes: list[Box] = []
        for detection in result.detections or []:
            rel = detection.location_data.relative_bounding_box
            raw = Box(
                int(rel.xmin * width),
                int(rel.ymin * height),
                int(rel.width * width),
                int(rel.height * height),
                float(detection.score[0]),
            )
            box = clip_box(raw, width, height)
            if box.area > 0:
                boxes.append(box)
        return boxes

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._detector.close()

    def __enter__(self) -> MediaPipeFaceDetector:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
