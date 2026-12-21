"""Reading images and videos, sampling frames at a target rate, and writing annotated videos."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

Frame = NDArray[np.uint8]
MediaKind = Literal["image", "video"]

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov"})


class MediaError(ValueError):
    """Raised when a file is unsupported, unreadable, corrupted or empty."""


@dataclass(frozen=True)
class VideoInfo:
    """Basic properties of a video file."""

    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass(frozen=True)
class SampledFrame:
    """A frame read from a video, with a flag telling whether it should be analyzed."""

    index: int
    timestamp: float
    image: Frame
    analyze: bool


def media_kind(filename: str) -> MediaKind:
    """Return ``"image"`` or ``"video"`` based on the file extension.

    Raises:
        MediaError: if the extension is not supported.
    """
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    supported = ", ".join(sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS))
    raise MediaError(f"Unsupported file type '{suffix or filename}'. Supported: {supported}.")


def decode_image(data: bytes) -> Frame:
    """Decode encoded image bytes (JPEG/PNG) into a BGR array.

    Raises:
        MediaError: if the bytes are not a valid image.
    """
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise MediaError("Could not decode the image: the file is empty or corrupted.")
    return np.asarray(image, dtype=np.uint8)


def read_image(path: str | Path) -> Frame:
    """Read an image file into a BGR array (works with non-ASCII paths)."""
    return decode_image(Path(path).read_bytes())


def encode_image(image: Frame, extension: str = ".png") -> bytes:
    """Encode a BGR array as image bytes."""
    ok, buffer = cv2.imencode(extension, image)
    if not ok:
        raise MediaError(f"Could not encode image as {extension}.")
    return bytes(buffer.tobytes())


def resize_max_side(image: Frame, max_side: int) -> Frame:
    """Downscale ``image`` so its longest side is at most ``max_side`` pixels."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if max_side <= 0 or longest <= max_side:
        return image
    scale = max_side / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(cv2.resize(image, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)


def probe_video(path: str | Path) -> VideoInfo:
    """Open a video and return its properties.

    Raises:
        MediaError: if the video cannot be opened or contains no frames.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise MediaError("Could not open the video: the file is corrupted or not a video.")
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_count <= 0:
            ok, _ = capture.read()
            if not ok:
                raise MediaError("The video contains no readable frames.")
            frame_count = _count_frames(path)
    finally:
        capture.release()
    if fps <= 0 or fps > 240:
        logger.warning("Invalid FPS %.2f reported; assuming 25.", fps)
        fps = 25.0
    return VideoInfo(fps=fps, frame_count=frame_count, width=width, height=height)


def _count_frames(path: str | Path) -> int:
    """Count frames by decoding (fallback for containers that do not report a count)."""
    capture = cv2.VideoCapture(str(path))
    count = 0
    while capture.grab():
        count += 1
    capture.release()
    return count


def sample_frame_indices(
    frame_count: int, video_fps: float, sample_fps: float, max_seconds: float | None = None
) -> list[int]:
    """Return the indices of the frames to analyze when sampling ``sample_fps`` frames per second.

    The first frame is always included. If ``sample_fps`` is greater than or equal to the
    video's own rate, every frame is returned. ``max_seconds`` caps the analyzed duration.
    """
    if frame_count <= 0 or video_fps <= 0:
        return []
    if sample_fps <= 0:
        raise ValueError("sample_fps must be positive")
    limit = frame_count
    if max_seconds is not None:
        limit = min(frame_count, max(1, int(round(max_seconds * video_fps))))
    step = max(video_fps / sample_fps, 1.0)
    indices: list[int] = []
    position = 0.0
    while round(position) < limit:
        index = int(round(position))
        if not indices or index != indices[-1]:
            indices.append(index)
        position += step
    return indices


def frame_limit(info: VideoInfo, max_seconds: float | None) -> int:
    """Number of frames to read when the analyzed duration is capped at ``max_seconds``."""
    if max_seconds is None:
        return info.frame_count
    return min(info.frame_count, max(1, int(round(max_seconds * info.fps))))


def iter_video_frames(
    path: str | Path,
    sample_fps: float,
    max_seconds: float | None = None,
    max_side: int = 0,
) -> Iterator[SampledFrame]:
    """Yield every frame up to ``max_seconds``, marking the ones selected for analysis.

    Frames are read sequentially (more reliable than seeking with many codecs). All frames are
    yielded so that an annotated output video can keep the original frame rate.
    """
    info = probe_video(path)
    selected = set(sample_frame_indices(info.frame_count, info.fps, sample_fps, max_seconds))
    limit = frame_limit(info, max_seconds)
    capture = cv2.VideoCapture(str(path))
    try:
        index = 0
        while index < limit:
            ok, frame = capture.read()
            if not ok:
                break
            image = resize_max_side(np.asarray(frame, dtype=np.uint8), max_side)
            yield SampledFrame(index, index / info.fps, image, index in selected)
            index += 1
    finally:
        capture.release()


class VideoWriter:
    """Write BGR frames to an MP4 file.

    Uses H.264 through the ffmpeg binary bundled with ``imageio-ffmpeg`` so the result plays in
    browsers; falls back to OpenCV's ``mp4v`` encoder if that is unavailable.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.fps = fps
        self.size = size  # (width, height)
        self._ffmpeg_gen: Any = None  # imageio-ffmpeg generator (untyped)
        self._cv_writer: cv2.VideoWriter | None = None
        self._open()

    def _open(self) -> None:
        try:
            import imageio_ffmpeg

            generator = imageio_ffmpeg.write_frames(
                str(self.path),
                self.size,
                fps=self.fps,
                codec="libx264",
                pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p",
                macro_block_size=2,
                quality=6,
                ffmpeg_log_level="error",
            )
            generator.send(None)
            self._ffmpeg_gen = generator
        except Exception as error:  # pragma: no cover - depends on the environment
            logger.warning("H.264 writer unavailable (%s); falling back to mp4v.", error)
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, self.size)

    def write(self, frame: Frame) -> None:
        """Append one BGR frame (resized to the writer size if needed)."""
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = np.asarray(cv2.resize(frame, self.size), dtype=np.uint8)
        if self._ffmpeg_gen is not None:
            self._ffmpeg_gen.send(np.ascontiguousarray(frame))
        elif self._cv_writer is not None:  # pragma: no cover - fallback path
            self._cv_writer.write(frame)

    def close(self) -> None:
        """Flush and close the output file."""
        if self._ffmpeg_gen is not None:
            self._ffmpeg_gen.close()
            self._ffmpeg_gen = None
        if self._cv_writer is not None:  # pragma: no cover - fallback path
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
