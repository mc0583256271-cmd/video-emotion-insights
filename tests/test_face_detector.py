"""Tests for box utilities and the MediaPipe wrapper (MediaPipe weights ship with the package)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from emotion_insights import face_detector
from emotion_insights.face_detector import Box, MediaPipeFaceDetector, clip_box, crop_face, iou


def test_iou_identical_disjoint_and_partial() -> None:
    a = Box(0, 0, 10, 10)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(20, 20, 10, 10)) == 0.0
    assert iou(a, Box(5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou(Box(0, 0, 0, 0), Box(0, 0, 0, 0)) == 0.0


def test_box_properties() -> None:
    box = Box(10, 20, 30, 40)
    assert box.area == 1200
    assert box.center == (25.0, 40.0)


def test_clip_box_to_image() -> None:
    assert clip_box(Box(-10, -5, 50, 50), 30, 30) == Box(0, 0, 30, 30)


def test_crop_face_adds_margin_and_stays_inside_image() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert crop_face(frame, Box(40, 40, 20, 20), margin=0.5).shape == (40, 40, 3)
    assert crop_face(frame, Box(0, 0, 20, 20), margin=0.5).shape == (30, 30, 3)


def test_mediapipe_detector_on_blank_image_finds_nothing() -> None:
    with MediaPipeFaceDetector(min_confidence=0.5) as detector:
        assert detector.detect(np.zeros((120, 160, 3), dtype=np.uint8)) == []


def test_bundled_model_matches_pinned_checksum() -> None:
    data = face_detector.load_model_bytes()
    assert hashlib.sha256(data).hexdigest() == face_detector.MODEL_SHA256


def test_model_with_wrong_checksum_is_refused(tmp_path: Path) -> None:
    tampered = tmp_path / "model.tflite"
    tampered.write_bytes(face_detector.MODEL_FILE.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="checksum"):
        face_detector.load_model_bytes(tampered)
