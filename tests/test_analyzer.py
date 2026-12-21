"""Integration tests of the full pipeline with mocked detector and classifier."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from emotion_insights import video_io
from emotion_insights.analyzer import AnalysisConfig, EmotionAnalyzer
from emotion_insights.emotion_classifier import EMOTIONS
from emotion_insights.face_detector import Box
from emotion_insights.video_io import MediaError
from tests.conftest import make_video
from tests.fakes import BrightBlobDetector, ScriptedClassifier

SCRIPT = ["neutral", "neutral", "neutral", "happy", "happy", "happy"]


def test_video_pipeline_end_to_end(sample_video: Path, tmp_path: Path) -> None:
    classifier = ScriptedClassifier(SCRIPT)
    analyzer = EmotionAnalyzer(BrightBlobDetector(), classifier, AnalysisConfig(sample_fps=2))
    progress: list[float] = []
    result = analyzer.analyze_video(sample_video, tmp_path / "out.mp4", progress.append)

    df = result.detections
    assert result.media_type == "video"
    assert result.analyzed_frames == 6
    assert result.total_frames == 30
    assert result.duration == pytest.approx(3.0)
    assert result.face_count == 1  # the moving square keeps one ID
    assert df["face_id"].unique().tolist() == [1]
    assert df["timestamp"].tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert df["emotion"].tolist() == SCRIPT
    assert {f"prob_{e}" for e in EMOTIONS} <= set(df.columns)
    assert len(result.thumbnails) == len(df)
    assert classifier.batch_sizes == [1] * 6
    assert progress[-1] == pytest.approx(1.0)
    assert result.warnings == []

    assert result.annotated_video is not None
    info = video_io.probe_video(result.annotated_video)
    assert info.frame_count == 30  # every frame written, at the original rate
    assert info.fps == pytest.approx(10)


def test_multiple_faces_are_batched_and_tracked(tmp_path: Path) -> None:
    path = tmp_path / "two.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 10, (200, 100))
    for i in range(20):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i, 30), (50 + i, 70), (255, 255, 255), -1)
        cv2.rectangle(frame, (140 - i, 30), (180 - i, 70), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    classifier = ScriptedClassifier(["sad"])
    result = EmotionAnalyzer(BrightBlobDetector(), classifier).analyze_video(path)
    assert result.face_count == 2
    assert classifier.batch_sizes == [2] * result.analyzed_frames  # one batch per frame
    per_frame = result.detections.groupby("frame_index")["face_id"].apply(sorted).tolist()
    assert all(ids == [1, 2] for ids in per_frame)
    assert result.annotated_video is None


def test_image_pipeline(sample_image: np.ndarray) -> None:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (60, 70), (255, 255, 255), -1)
    cv2.rectangle(image, (100, 30), (140, 80), (255, 255, 255), -1)
    result = EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["surprise"])).analyze_image(
        image
    )
    assert result.media_type == "image"
    assert result.face_count == 2
    assert result.detections["emotion"].tolist() == ["surprise", "surprise"]
    assert result.annotated_image is not None
    assert result.annotated_image.shape == image.shape
    assert not np.array_equal(result.annotated_image, image)  # boxes were drawn


def test_no_faces_found(sample_image: np.ndarray) -> None:
    result = EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["happy"])).analyze_image(
        np.zeros((50, 50, 3), dtype=np.uint8)
    )
    assert result.detections.empty
    assert result.face_count == 0
    assert any("No faces" in w for w in result.warnings)


def test_small_faces_are_skipped(sample_video: Path) -> None:
    detector = BrightBlobDetector(extra_boxes=[Box(0, 0, 8, 8)])
    config = AnalysisConfig(min_face_size=24)
    result = EmotionAnalyzer(detector, ScriptedClassifier(["happy"]), config).analyze_video(
        sample_video
    )
    assert result.skipped_small_faces == result.analyzed_frames
    assert (result.detections["w"] >= 24).all()
    assert any("smaller than 24px" in w for w in result.warnings)


def test_long_video_is_capped_with_warning(tmp_path: Path) -> None:
    path = make_video(tmp_path / "long.mp4", frames=50, fps=10)  # 5 s
    config = AnalysisConfig(sample_fps=1, max_seconds=2)
    result = EmotionAnalyzer(
        BrightBlobDetector(), ScriptedClassifier(["happy"]), config
    ).analyze_video(path, tmp_path / "out.mp4")
    assert result.truncated
    assert result.analyzed_frames == 2
    assert result.duration == pytest.approx(2.0)
    assert "only the first 2 s" in result.warnings[0]
    assert result.annotated_video is not None
    assert video_io.probe_video(result.annotated_video).frame_count == 20


def test_analyze_file_dispatches_by_type(sample_video: Path, tmp_path: Path) -> None:
    analyzer = EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["happy"]))
    video_result = analyzer.analyze_file(sample_video, output_dir=tmp_path)
    assert video_result.annotated_video == tmp_path / "clip_annotated.mp4"

    image = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (50, 50), (255, 255, 255), -1)
    image_path = tmp_path / "face.png"
    image_path.write_bytes(video_io.encode_image(image))
    assert analyzer.analyze_file(image_path).media_type == "image"


@pytest.mark.parametrize(("name", "content"), [("notes.txt", b"hello"), ("broken.mp4", b"garbage")])
def test_invalid_input_raises_media_error(tmp_path: Path, name: str, content: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    analyzer = EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["happy"]))
    with pytest.raises(MediaError):
        analyzer.analyze_file(path)


def test_analyze_bytes_video_keeps_nothing_on_disk(
    sample_video: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    analyzer = EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["happy"]))
    result = analyzer.analyze_bytes(sample_video.read_bytes(), "upload.MP4")
    assert result.annotated_mime == "video/mp4"
    assert result.annotated_bytes is not None
    assert result.annotated_bytes[4:8] == b"ftyp"  # MP4 container
    assert result.annotated_video is None
    assert list((tmp_path / "tmp").iterdir()) == []  # temp files deleted


def test_analyze_bytes_image() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2.rectangle(image, (10, 10), (50, 50), (255, 255, 255), -1)
    analyzer = EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["fear"]))
    result = analyzer.analyze_bytes(video_io.encode_image(image, ".jpg"), "photo.jpg")
    assert result.annotated_mime == "image/png"
    assert result.annotated_bytes is not None
    assert result.annotated_bytes.startswith(b"\x89PNG")
    assert result.detections["emotion"].tolist() == ["fear"]


def test_analyze_bytes_rejects_unsupported_type() -> None:
    analyzer = EmotionAnalyzer(BrightBlobDetector(), ScriptedClassifier(["fear"]))
    with pytest.raises(MediaError):
        analyzer.analyze_bytes(b"%PDF", "doc.pdf")


def test_new_faces_get_ids_left_to_right() -> None:
    class RightToLeftDetector:
        def detect(self, frame: np.ndarray) -> list[Box]:
            return [Box(100, 10, 30, 30), Box(10, 10, 30, 30), Box(55, 10, 30, 30)]

    image = np.zeros((60, 160, 3), dtype=np.uint8)
    result = EmotionAnalyzer(RightToLeftDetector(), ScriptedClassifier(["happy"])).analyze_image(
        image
    )
    df = result.detections.sort_values("x")
    assert df["face_id"].tolist() == [1, 2, 3]
