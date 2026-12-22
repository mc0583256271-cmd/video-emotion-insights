"""Face detection with MediaPipe, plus box utilities shared by the rest of the pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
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


MODEL_FILE = Path(__file__).parent / "models" / "blaze_face_full_range.tflite"
# SHA-256 of the bundled model; checked on load so a swapped or corrupted file is rejected.
MODEL_SHA256 = "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b"


def load_model_bytes(path: Path = MODEL_FILE, expected_sha256: str = MODEL_SHA256) -> bytes:
    """Read the bundled BlazeFace model and verify its checksum.

    Raises:
        RuntimeError: if the file's SHA-256 does not match ``expected_sha256``.
    """
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(f"Face detector model checksum mismatch for {path.name}: {digest}")
    return data


class MediaPipeFaceDetector:
    """Wrapper around the MediaPipe Tasks face detector (BlazeFace full-range, CPU-only).

    The model file ships with this package (``models/blaze_face_full_range.tflite``, Apache-2.0)
    and is passed to MediaPipe as an in-memory buffer after its checksum is verified.

    Args:
        min_confidence: minimum detection score to keep a face.
    """

    def __init__(self, min_confidence: float = 0.5) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_buffer=load_model_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self._detector: Any = vision.FaceDetector.create_from_options(options)

    def detect(self, frame: Frame) -> list[Box]:
        """Detect faces in a BGR frame and return boxes in pixel coordinates."""
        import mediapipe as mp

        height, width = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self._detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        boxes: list[Box] = []
        for detection in result.detections:
            bbox = detection.bounding_box
            score = float(detection.categories[0].score) if detection.categories else 0.0
            raw = Box(
                int(bbox.origin_x), int(bbox.origin_y), int(bbox.width), int(bbox.height), score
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
