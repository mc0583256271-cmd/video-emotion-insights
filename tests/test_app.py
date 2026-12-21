"""UI tests for the Streamlit app (mocked models) and a server health-check smoke test."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from emotion_insights.face_detector import Box
from tests.fakes import ScriptedClassifier

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


class FakeDetector:
    """Returns two fixed face boxes; mimics MediaPipeFaceDetector's context-manager API."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.boxes = [Box(40, 60, 120, 120, 0.9), Box(300, 60, 120, 120, 0.9)]

    def detect(self, frame: np.ndarray) -> list[Box]:
        return self.boxes

    def __enter__(self) -> FakeDetector:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture(autouse=True)
def clear_model_cache() -> Iterator[None]:
    """The app caches the model with st.cache_resource, which outlives a single AppTest run."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture
def patched_models() -> Iterator[None]:
    classifier = ScriptedClassifier(["neutral", "neutral", "happy"])
    with (
        mock.patch("emotion_insights.face_detector.MediaPipeFaceDetector", FakeDetector),
        mock.patch(
            "emotion_insights.emotion_classifier.HFEmotionClassifier.from_pretrained",
            return_value=classifier,
        ),
    ):
        yield


def test_app_renders_without_errors() -> None:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.endswith("Video Emotion Insights")
    assert any("Privacy" in info.value for info in at.info)
    assert at.button[0].label == "Analyze"


def test_analyze_sample_image(patched_models: None) -> None:
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox[0].select_index([o for o in at.selectbox[0].options].index("faces.jpg")).run()
    at.button[0].click().run()
    assert not at.exception
    assert at.subheader[0].value == "Results: faces.jpg"
    assert next(m for m in at.metric if m.label == "Faces (tracked)").value == "2"


def test_analyze_sample_video(patched_models: None) -> None:
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox[0].select_index([o for o in at.selectbox[0].options].index("demo.mp4")).run()
    at.button[0].click().run()
    assert not at.exception
    headers = [s.value for s in at.subheader]
    assert "Emotion timeline" in headers
    assert "Notable moments" in headers
    assert "Export" in headers


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_streamlit_health_endpoint() -> None:
    """Start the real server and poll /_stcore/health (the endpoint Docker's HEALTHCHECK uses)."""
    port = _free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", APP, "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/_stcore/health", timeout=2
                ) as r:
                    assert r.status == 200
                    assert r.read().decode() == "ok"
                    return
            except OSError:
                time.sleep(0.5)
        pytest.fail("Streamlit health endpoint did not respond within 60 s")
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_model_download_failure_shows_error() -> None:
    with mock.patch(
        "emotion_insights.emotion_classifier.HFEmotionClassifier.from_pretrained",
        side_effect=OSError("network unreachable"),
    ):
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.button[0].click().run()
    assert not at.exception
    assert "Could not load the emotion model" in at.error[0].value
