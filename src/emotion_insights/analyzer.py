"""The analysis pipeline: frames -> face detection -> tracking -> emotion classification."""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from emotion_insights.emotion_classifier import EmotionClassifier
from emotion_insights.face_detector import Box, FaceDetector, crop_face
from emotion_insights.tracker import IoUTracker
from emotion_insights.video_io import (
    VIDEO_EXTENSIONS,
    Frame,
    MediaError,
    MediaKind,
    VideoWriter,
    check_video_limits,
    decode_image,
    encode_image,
    frame_limit,
    iter_video_frames,
    media_kind,
    probe_video,
    read_image,
    resize_max_side,
    validate_upload,
)
from emotion_insights.visualize import PROB_PREFIX, Annotation, draw_annotations

ProgressCallback = Callable[[float], None]
BASE_COLUMNS = [
    "frame_index", "timestamp", "face_id", "x", "y", "w", "h", "detection_score", "emotion",
    "confidence",
]  # fmt: skip


@dataclass(frozen=True)
class AnalysisConfig:
    """Tunable parameters of the pipeline."""

    sample_fps: float = 2.0
    max_seconds: float = 60.0
    min_face_size: int = 24
    face_margin: float = 0.2
    max_side: int = 960
    thumbnail_size: int = 96


@dataclass
class AnalysisResult:
    """Everything produced by one analysis run."""

    media_type: MediaKind
    detections: pd.DataFrame
    labels: tuple[str, ...]
    analyzed_frames: int
    total_frames: int
    duration: float
    processing_seconds: float
    fps: float | None = None
    truncated: bool = False
    skipped_small_faces: int = 0
    thumbnails: dict[int, Frame] = field(default_factory=dict)
    annotated_image: Frame | None = None
    annotated_video: Path | None = None
    annotated_bytes: bytes | None = None
    annotated_mime: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def face_count(self) -> int:
        """Number of distinct tracked faces."""
        return int(self.detections["face_id"].nunique()) if not self.detections.empty else 0


class EmotionAnalyzer:
    """Runs the full pipeline with any detector/classifier implementing the protocols."""

    def __init__(
        self,
        detector: FaceDetector,
        classifier: EmotionClassifier,
        config: AnalysisConfig | None = None,
    ) -> None:
        self.detector = detector
        self.classifier = classifier
        self.config = config or AnalysisConfig()

    def analyze_file(
        self, path: str | Path, output_dir: str | Path | None = None,
        progress: ProgressCallback | None = None,
    ) -> AnalysisResult:  # fmt: skip
        """Analyze an image or video file; annotated videos are written into ``output_dir``."""
        path = Path(path)
        if media_kind(path.name) == "image":
            return self.analyze_image(read_image(path))
        output = Path(output_dir) / f"{path.stem}_annotated.mp4" if output_dir else None
        return self.analyze_video(path, output, progress)

    def analyze_bytes(
        self, data: bytes, filename: str, progress: ProgressCallback | None = None
    ) -> AnalysisResult:
        """Analyze uploaded file bytes without keeping anything on disk.

        Videos are written to a private temporary directory that is deleted before returning; the
        annotated output is returned in memory as ``annotated_bytes`` (MP4 for videos, PNG for
        images).
        """
        kind = validate_upload(data, filename)
        if kind == "image":
            result = self.analyze_image(decode_image(data))
            if result.annotated_image is None:  # pragma: no cover - analyze_image always sets it
                raise RuntimeError("analyze_image did not produce an annotated image")
            result.annotated_bytes, result.annotated_mime = (
                encode_image(result.annotated_image),
                "image/png",
            )
            return result
        # The upload's name is never used in a path: only its validated extension is kept, on a
        # fixed file name inside a private (0700) temporary directory that is always removed.
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_EXTENSIONS:  # pragma: no cover - guaranteed by validate_upload
            raise MediaError(f"Unsupported video extension {suffix!r}")
        with tempfile.TemporaryDirectory(prefix="emotion-insights-") as workdir:
            source = Path(workdir) / f"input{suffix}"
            source.write_bytes(data)
            result = self.analyze_video(source, Path(workdir) / "annotated.mp4", progress)
            if result.annotated_video is not None:
                result.annotated_bytes = result.annotated_video.read_bytes()
                result.annotated_mime = "video/mp4"
            result.annotated_video = None  # the temporary file is deleted with the directory
        return result

    def analyze_image(self, image: Frame) -> AnalysisResult:
        """Detect and classify every face in a single BGR image."""
        start = time.perf_counter()
        image = resize_max_side(image, self.config.max_side)
        state = _RunState(IoUTracker())
        annotations = self._process_frame(image, 0, 0.0, state)
        result = self._build_result("image", state, analyzed=1, total=1, duration=0.0, start=start)
        result.annotated_image = draw_annotations(image, annotations)
        return result

    def analyze_video(
        self, path: str | Path, output_path: str | Path | None = None,
        progress: ProgressCallback | None = None,
    ) -> AnalysisResult:  # fmt: skip
        """Analyze a video, sampling ``config.sample_fps`` frames per second.

        If ``output_path`` is given, every frame (up to ``max_seconds``) is written there with the
        most recent face annotations drawn on it, at the original frame rate.
        """
        start = time.perf_counter()
        cfg = self.config
        info = probe_video(path)
        check_video_limits(info)
        truncated = info.duration > cfg.max_seconds + 1e-6
        state = _RunState(IoUTracker())
        writer: VideoWriter | None = None
        annotations: list[Annotation] = []
        analyzed = 0
        last_index = max(1, frame_limit(info, cfg.max_seconds) - 1)
        try:
            for frame in iter_video_frames(path, cfg.sample_fps, cfg.max_seconds, cfg.max_side):
                if frame.analyze:
                    annotations = self._process_frame(
                        frame.image, frame.index, frame.timestamp, state
                    )
                    analyzed += 1
                if output_path is not None:
                    if writer is None:
                        size = (frame.image.shape[1], frame.image.shape[0])
                        writer = VideoWriter(output_path, info.fps, size)
                    writer.write(draw_annotations(frame.image, annotations))
                if progress is not None:
                    progress(min(1.0, frame.index / last_index))
        finally:
            if writer is not None:
                writer.close()
        duration = min(info.duration, cfg.max_seconds)
        result = self._build_result("video", state, analyzed, info.frame_count, duration, start)
        result.fps, result.truncated = info.fps, truncated
        if writer is not None and output_path is not None:
            result.annotated_video = Path(output_path)
        if truncated:
            result.warnings.insert(
                0,
                f"The video is {info.duration:.0f} s long; only the first "
                f"{cfg.max_seconds:.0f} s were analyzed.",
            )
        return result

    def _process_frame(
        self, image: Frame, frame_index: int, timestamp: float, state: _RunState
    ) -> list[Annotation]:
        """Detect, filter, track and classify the faces of one frame; record rows in ``state``."""
        boxes: list[Box] = []
        # Left-to-right order, so new faces get IDs in reading order (existing tracks keep theirs).
        for box in sorted(self.detector.detect(image), key=lambda b: (b.x, b.y)):
            if min(box.w, box.h) < self.config.min_face_size:
                state.skipped_small += 1
            else:
                boxes.append(box)
        if not boxes:
            state.tracker.update([])
            return []
        face_ids = state.tracker.update(boxes)
        crops = [crop_face(image, box, self.config.face_margin) for box in boxes]
        predictions = self.classifier.predict(crops)
        annotations: list[Annotation] = []
        for box, face_id, crop, pred in zip(boxes, face_ids, crops, predictions, strict=True):
            row: dict[str, Any] = {
                "frame_index": frame_index, "timestamp": round(timestamp, 3), "face_id": face_id,
                "x": box.x, "y": box.y, "w": box.w, "h": box.h,
                "detection_score": round(box.score, 4), "emotion": pred.label,
                "confidence": round(pred.confidence, 4),
            }  # fmt: skip
            row.update({f"{PROB_PREFIX}{k}": round(v, 4) for k, v in pred.probabilities.items()})
            state.thumbnails[len(state.rows)] = _thumbnail(crop, self.config.thumbnail_size)
            state.rows.append(row)
            annotations.append(Annotation(box, face_id, pred.label, pred.confidence))
        return annotations

    def _build_result(
        self, kind: MediaKind, state: _RunState, analyzed: int, total: int, duration: float,
        start: float,
    ) -> AnalysisResult:  # fmt: skip
        labels = tuple(self.classifier.labels)
        columns = BASE_COLUMNS + [f"{PROB_PREFIX}{label}" for label in labels]
        df = pd.DataFrame(state.rows, columns=columns)
        warnings: list[str] = []
        if df.empty:
            warnings.append("No faces were found. Try a clearer, front-facing, well-lit file.")
        if state.skipped_small:
            warnings.append(
                f"Ignored {state.skipped_small} detection(s) smaller than "
                f"{self.config.min_face_size}px (too small to classify reliably)."
            )
        return AnalysisResult(
            media_type=kind,
            detections=df,
            labels=labels,
            analyzed_frames=analyzed,
            total_frames=total,
            duration=duration,
            processing_seconds=time.perf_counter() - start,
            skipped_small_faces=state.skipped_small,
            thumbnails=state.thumbnails,
            warnings=warnings,
        )


@dataclass
class _RunState:
    """Mutable state accumulated during one analysis run."""

    tracker: IoUTracker
    rows: list[dict[str, Any]] = field(default_factory=list)
    thumbnails: dict[int, Frame] = field(default_factory=dict)
    skipped_small: int = 0


def _thumbnail(crop: Frame, size: int) -> Frame:
    """Resize a face crop so its longest side equals ``size``."""
    height, width = crop.shape[:2]
    scale = size / max(height, width, 1)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(cv2.resize(crop, new_size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
