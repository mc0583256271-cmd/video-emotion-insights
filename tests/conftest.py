"""Shared fixtures: small generated videos and images (no network, no model download)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def make_video(
    path: Path, frames: int = 30, fps: float = 10.0, size: tuple[int, int] = (160, 120)
) -> Path:
    """Write a synthetic video with a moving bright square (OpenCV mp4v)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    width, height = size
    for i in range(frames):
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        x = (i * 3) % (width - 30)
        cv2.rectangle(frame, (x, 40), (x + 30, 70), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """A 3-second, 10 fps synthetic video (30 frames)."""
    return make_video(tmp_path / "clip.mp4")


@pytest.fixture
def sample_image() -> np.ndarray:
    """A 120x160 BGR test image."""
    image = np.full((120, 160, 3), 90, dtype=np.uint8)
    cv2.circle(image, (80, 60), 30, (200, 180, 160), -1)
    return image
