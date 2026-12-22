"""Tests for the emotion classifier.

The fast tests build the real ViT architecture from the model's config with tiny random weights
(no download). The ``slow`` test downloads and runs the real pretrained model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from emotion_insights.emotion_classifier import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    EMOTIONS,
    HFEmotionClassifier,
    probabilities_to_predictions,
    softmax,
)

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG_DIR = FIXTURES / "vit-config"


def test_softmax_rows_sum_to_one() -> None:
    probs = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]]))
    np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0])
    assert probs[0].argmax() == 2
    np.testing.assert_allclose(probs[1], [1 / 3] * 3)


def test_probabilities_to_predictions() -> None:
    probs = np.array([[0.1, 0.7, 0.2], [0.5, 0.25, 0.25]])
    preds = probabilities_to_predictions(probs, ["a", "b", "c"])
    assert [p.label for p in preds] == ["b", "a"]
    assert preds[0].confidence == pytest.approx(0.7)
    assert preds[1].probabilities == {"a": 0.5, "b": 0.25, "c": 0.25}


@pytest.fixture(scope="module")
def tiny_classifier() -> HFEmotionClassifier:
    """Real ViT pipeline code with a tiny randomly initialized model built from the real config."""
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

    config = AutoConfig.from_pretrained(CONFIG_DIR)
    config.update(
        {
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
        }
    )
    model = AutoModelForImageClassification.from_config(config)
    processor = AutoImageProcessor.from_pretrained(CONFIG_DIR)
    return HFEmotionClassifier(model, processor, batch_size=2)


def test_labels_come_from_model_config(tiny_classifier: HFEmotionClassifier) -> None:
    assert tiny_classifier.labels == EMOTIONS


def test_predict_batches_and_returns_distributions(tiny_classifier: HFEmotionClassifier) -> None:
    rng = np.random.default_rng(0)
    crops = [
        rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for h, w in [(40, 30), (64, 64), (90, 70)]
    ]
    preds = tiny_classifier.predict(crops)  # 3 crops with batch_size=2 -> two batches
    assert len(preds) == 3
    for pred in preds:
        assert pred.label in EMOTIONS
        assert set(pred.probabilities) == set(EMOTIONS)
        assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert pred.confidence == pytest.approx(max(pred.probabilities.values()))


def test_predict_empty_list(tiny_classifier: HFEmotionClassifier) -> None:
    assert tiny_classifier.predict([]) == []


@pytest.mark.slow
def test_real_model_classifies_a_face() -> None:
    """Downloads the real model (~340 MB) and classifies the sample face image."""
    from emotion_insights.face_detector import MediaPipeFaceDetector, crop_face
    from emotion_insights.video_io import read_image

    image = read_image(Path(__file__).parents[1] / "samples" / "faces.jpg")
    with MediaPipeFaceDetector() as detector:
        boxes = detector.detect(image)
    assert boxes, "expected at least one face in the sample image"
    classifier = HFEmotionClassifier.from_pretrained(DEFAULT_MODEL_ID)
    assert classifier.labels == EMOTIONS
    preds = classifier.predict([crop_face(image, box) for box in boxes])
    assert len(preds) == len(boxes)
    assert all(0.0 < p.confidence <= 1.0 for p in preds)
    print({i: (p.label, round(p.confidence, 3)) for i, p in enumerate(preds)})


def test_default_model_revision_is_a_pinned_commit() -> None:
    assert len(DEFAULT_MODEL_REVISION) == 40
    assert int(DEFAULT_MODEL_REVISION, 16) >= 0  # a full commit hash, not a branch name


def test_other_model_requires_an_explicit_revision() -> None:
    with pytest.raises(ValueError, match="revision"):
        HFEmotionClassifier.from_pretrained("someone/other-model")
