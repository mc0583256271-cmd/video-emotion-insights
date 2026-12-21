"""Test doubles for the face detector and emotion classifier (no model download)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from emotion_insights.emotion_classifier import EMOTIONS, EmotionPrediction
from emotion_insights.face_detector import Box


class BrightBlobDetector:
    """Treats every bright rectangle in the frame as a "face"."""

    def __init__(self, extra_boxes: Sequence[Box] = ()) -> None:
        self.extra_boxes = list(extra_boxes)
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[Box]:
        self.calls += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [Box(*cv2.boundingRect(c), score=0.9) for c in contours]
        return sorted(boxes, key=lambda b: b.x) + self.extra_boxes


class ScriptedClassifier:
    """Returns a fixed sequence of emotions, one per call (repeating the last one)."""

    labels = EMOTIONS

    def __init__(self, script: Sequence[str]) -> None:
        self.script = list(script)
        self.calls = 0
        self.batch_sizes: list[int] = []

    def predict(self, crops: Sequence[np.ndarray]) -> list[EmotionPrediction]:
        self.batch_sizes.append(len(crops))
        label = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return [one_hot(label) for _ in crops]


def one_hot(label: str, confidence: float = 0.9) -> EmotionPrediction:
    """A prediction with ``confidence`` on ``label`` and the rest spread evenly."""
    rest = (1 - confidence) / (len(EMOTIONS) - 1)
    probs = {e: (confidence if e == label else rest) for e in EMOTIONS}
    return EmotionPrediction(label, confidence, probs)
