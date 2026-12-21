"""Tests for video/image reading, frame sampling, validation and writing."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from emotion_insights import video_io
from emotion_insights.video_io import MediaError


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("a.jpg", "image"),
        ("b.JPEG", "image"),
        ("c.png", "image"),
        ("d.mp4", "video"),
        ("e.MOV", "video"),
    ],
)
def test_media_kind_supported(name: str, kind: str) -> None:
    assert video_io.media_kind(name) == kind


@pytest.mark.parametrize("name", ["doc.pdf", "movie.avi", "noextension", "archive.zip"])
def test_media_kind_unsupported(name: str) -> None:
    with pytest.raises(MediaError, match="Unsupported"):
        video_io.media_kind(name)


def test_sample_indices_two_fps_of_ten_fps_video() -> None:
    indices = video_io.sample_frame_indices(frame_count=30, video_fps=10, sample_fps=2)
    assert indices == [0, 5, 10, 15, 20, 25]


def test_sample_indices_non_integer_step() -> None:
    indices = video_io.sample_frame_indices(frame_count=60, video_fps=29.97, sample_fps=2)
    assert len(indices) == 4
    assert indices[0] == 0
    assert all(b > a for a, b in itertools.pairwise(indices))


def test_sample_indices_rate_above_video_rate_returns_all_frames() -> None:
    assert video_io.sample_frame_indices(5, 10, 50) == [0, 1, 2, 3, 4]


def test_sample_indices_respects_max_seconds() -> None:
    indices = video_io.sample_frame_indices(
        frame_count=1000, video_fps=10, sample_fps=1, max_seconds=5
    )
    assert indices == [0, 10, 20, 30, 40]


def test_sample_indices_empty_and_invalid() -> None:
    assert video_io.sample_frame_indices(0, 10, 2) == []
    with pytest.raises(ValueError, match="positive"):
        video_io.sample_frame_indices(10, 10, 0)


def test_probe_video(sample_video: Path) -> None:
    info = video_io.probe_video(sample_video)
    assert info.frame_count == 30
    assert info.fps == pytest.approx(10)
    assert (info.width, info.height) == (160, 120)
    assert info.duration == pytest.approx(3.0)


def test_iter_video_frames_marks_sampled_frames(sample_video: Path) -> None:
    frames = list(video_io.iter_video_frames(sample_video, sample_fps=2))
    analyzed = [f.index for f in frames if f.analyze]
    assert analyzed == [0, 5, 10, 15, 20, 25]
    assert len(frames) == 30
    assert frames[5].timestamp == pytest.approx(0.5)
    assert frames[0].image.shape == (120, 160, 3)


def test_iter_video_frames_caps_duration_and_resizes(sample_video: Path) -> None:
    frames = list(
        video_io.iter_video_frames(sample_video, sample_fps=2, max_seconds=1, max_side=80)
    )
    assert [f.index for f in frames if f.analyze] == [0, 5]
    assert len(frames) == 10  # every frame of the first second is yielded
    assert max(frames[0].image.shape[:2]) == 80


def test_probe_corrupted_video_raises(tmp_path: Path) -> None:
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(MediaError):
        video_io.probe_video(bad)


def test_probe_empty_video_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(MediaError):
        video_io.probe_video(empty)


def test_decode_image_roundtrip(sample_image: np.ndarray) -> None:
    data = video_io.encode_image(sample_image, ".png")
    decoded = video_io.decode_image(data)
    np.testing.assert_array_equal(decoded, sample_image)


def test_read_image(tmp_path: Path, sample_image: np.ndarray) -> None:
    path = tmp_path / "img.png"
    path.write_bytes(video_io.encode_image(sample_image))
    assert video_io.read_image(path).shape == sample_image.shape


@pytest.mark.parametrize("data", [b"", b"not an image at all"])
def test_decode_invalid_image_raises(data: bytes) -> None:
    with pytest.raises(MediaError, match="decode"):
        video_io.decode_image(data)


def test_resize_max_side_keeps_small_images(sample_image: np.ndarray) -> None:
    assert video_io.resize_max_side(sample_image, 500) is sample_image
    assert video_io.resize_max_side(sample_image, 0) is sample_image
    assert video_io.resize_max_side(sample_image, 80).shape == (60, 80, 3)


def test_video_writer_produces_readable_h264(tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    with video_io.VideoWriter(out, fps=10, size=(96, 64)) as writer:
        for i in range(10):
            frame[:] = i * 20
            writer.write(frame)
        writer.write(np.zeros((32, 48, 3), dtype=np.uint8))  # resized automatically
    info = video_io.probe_video(out)
    assert info.frame_count == 11
    assert (info.width, info.height) == (96, 64)
