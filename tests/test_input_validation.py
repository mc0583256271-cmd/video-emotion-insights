"""Security tests for upload validation: type, size, content, bombs and video limits."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from emotion_insights import video_io
from emotion_insights.analyzer import EmotionAnalyzer
from emotion_insights.video_io import MediaError, VideoInfo
from tests.conftest import make_video
from tests.fakes import BrightBlobDetector, ScriptedClassifier


def _analyzer() -> EmotionAnalyzer:
    return EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["happy"]))


def _png(width: int, height: int, mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


def _gif() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="GIF")
    return buffer.getvalue()


@pytest.fixture
def private_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point :mod:`tempfile` at an empty directory so leftover temp files can be detected."""
    directory = tmp_path / "tmp"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    return directory


# ---------- wrong type ----------


@pytest.mark.parametrize("name", ["doc.pdf", "script.py", "archive.zip", "noextension", ".mp4.exe"])
def test_wrong_extension_is_rejected(name: str) -> None:
    with pytest.raises(MediaError, match="Unsupported file type"):
        video_io.validate_upload(b"some bytes", name)


def test_image_extension_with_other_format_is_rejected() -> None:
    with pytest.raises(MediaError, match="Unsupported image format GIF"):
        video_io.validate_upload(_gif(), "photo.jpg")


def test_non_image_bytes_with_image_extension_are_rejected() -> None:
    with pytest.raises(MediaError, match="not a valid JPEG or PNG"):
        video_io.validate_upload(b"<html><script>alert(1)</script></html>", "photo.png")


# ---------- size ----------


def test_empty_file_is_rejected() -> None:
    with pytest.raises(MediaError, match="empty"):
        video_io.validate_upload(b"", "clip.mp4")


def test_oversized_file_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_io, "MAX_UPLOAD_BYTES", 1024 * 1024)
    data = b"\0" * (1024 * 1024 + 1)
    with pytest.raises(MediaError, match="larger than the 1 MB limit"):
        video_io.validate_upload(data, "clip.mp4")


def test_oversized_upload_is_rejected_before_writing_to_disk(
    monkeypatch: pytest.MonkeyPatch, private_tmp: Path, sample_video: Path
) -> None:
    monkeypatch.setattr(video_io, "MAX_UPLOAD_BYTES", 100)
    with pytest.raises(MediaError, match="larger than"):
        _analyzer().analyze_bytes(sample_video.read_bytes(), "clip.mp4")
    assert list(private_tmp.iterdir()) == []


def test_default_upload_limit_matches_streamlit_config() -> None:
    config = (Path(__file__).parents[1] / ".streamlit" / "config.toml").read_text()
    limit_mb = video_io.MAX_UPLOAD_BYTES // (1024 * 1024)
    assert f"maxUploadSize = {limit_mb}" in config


# ---------- decompression bombs ----------


def test_pil_pixel_limit_is_set() -> None:
    assert Image.MAX_IMAGE_PIXELS == video_io.MAX_IMAGE_PIXELS


def test_decompression_bomb_is_rejected_from_header() -> None:
    # A 1-bit 10000x5000 PNG is a few kB on disk but 50 megapixels when decoded.
    bomb = _png(10_000, 5_000, mode="1")
    assert len(bomb) < 100_000
    with pytest.raises(MediaError, match="too many pixels"):
        video_io.validate_upload(bomb, "bomb.png")
    with pytest.raises(MediaError, match="too many pixels"):
        video_io.decode_image(bomb)


def test_image_above_configured_pixel_limit_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_io, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(MediaError, match="the limit is 100 pixels"):
        video_io.check_image_header(_png(20, 20))


def test_valid_image_passes(sample_image: np.ndarray) -> None:
    data = video_io.encode_image(sample_image, ".png")
    assert video_io.validate_upload(data, "photo.PNG") == "image"
    assert video_io.check_image_header(data) == (sample_image.shape[1], sample_image.shape[0])


# ---------- corrupted files ----------


def test_truncated_image_is_rejected(sample_image: np.ndarray) -> None:
    data = video_io.encode_image(sample_image, ".png")
    with pytest.raises(MediaError, match="decode"):
        video_io.decode_image(data[:60])


def test_corrupted_video_is_rejected_and_temp_files_are_deleted(private_tmp: Path) -> None:
    with pytest.raises(MediaError, match="corrupted"):
        _analyzer().analyze_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 4096, "clip.mp4")
    assert list(private_tmp.iterdir()) == []


def test_truncated_video_is_rejected(tmp_path: Path, private_tmp: Path) -> None:
    data = make_video(tmp_path / "clip.mp4").read_bytes()
    with pytest.raises(MediaError):
        _analyzer().analyze_bytes(data[:200], "clip.mp4")
    assert list(private_tmp.iterdir()) == []


# ---------- video limits ----------


def test_too_long_video_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, private_tmp: Path
) -> None:
    monkeypatch.setattr(video_io, "MAX_VIDEO_SECONDS", 2.0)
    data = make_video(tmp_path / "clip.mp4", frames=30, fps=10.0).read_bytes()  # 3 s
    with pytest.raises(MediaError, match="3 s long; the limit is 2 s"):
        _analyzer().analyze_bytes(data, "clip.mp4")
    assert list(private_tmp.iterdir()) == []


def test_video_with_too_many_frames_is_rejected() -> None:
    info = VideoInfo(fps=240.0, frame_count=video_io.MAX_VIDEO_FRAMES + 1, width=64, height=64)
    with pytest.raises(MediaError, match="frames"):
        video_io.check_video_limits(info)


def test_video_above_4k_is_rejected() -> None:
    with pytest.raises(MediaError, match="above 4K"):
        video_io.check_video_limits(VideoInfo(fps=25.0, frame_count=10, width=7680, height=4320))


def test_video_within_limits_passes() -> None:
    video_io.check_video_limits(VideoInfo(fps=25.0, frame_count=250, width=1920, height=1080))


def test_upload_name_is_never_used_as_a_path(sample_video: Path, private_tmp: Path) -> None:
    created: list[Path] = []
    original = Path.write_bytes

    def spy(self: Path, data: bytes) -> int:
        created.append(self)
        return original(self, data)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "write_bytes", spy)
        _analyzer().analyze_bytes(sample_video.read_bytes(), "../../etc/evil.mp4")
    assert created, "the upload should be written to a temp file"
    for path in created:
        assert path.name == "input.mp4"
        assert path.resolve().is_relative_to(private_tmp.resolve())
    assert list(private_tmp.iterdir()) == []


def test_jpeg_upload_still_works() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (50, 50), (255, 255, 255), -1)
    data = video_io.encode_image(image, ".jpg")
    assert _analyzer().analyze_bytes(data, "photo.jpeg").media_type == "image"
