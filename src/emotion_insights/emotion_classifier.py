"""Facial-expression classification with a pretrained Hugging Face image model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from emotion_insights.video_io import Frame

DEFAULT_MODEL_ID = "trpakov/vit-face-expression"
# Exact Hub commit of DEFAULT_MODEL_ID: a change on the Hub cannot silently change what is loaded.
DEFAULT_MODEL_REVISION = "ef0bc6fc34241b6587e7e009e7711357be28c024"
EMOTIONS: tuple[str, ...] = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


@dataclass(frozen=True)
class EmotionPrediction:
    """Top label, its confidence, and the full probability distribution for one face."""

    label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)


class EmotionClassifier(Protocol):
    """Anything that classifies a batch of BGR face crops."""

    labels: tuple[str, ...]

    def predict(self, crops: Sequence[Frame]) -> list[EmotionPrediction]:
        """Return one prediction per crop, in order."""
        ...


def softmax(logits: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """Numerically stable softmax over the last axis."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted.astype(np.float64))
    result: NDArray[np.float64] = exp / exp.sum(axis=-1, keepdims=True)
    return result


def probabilities_to_predictions(
    probabilities: NDArray[np.floating[Any]], labels: Sequence[str]
) -> list[EmotionPrediction]:
    """Convert an ``(n_faces, n_labels)`` probability matrix into predictions."""
    predictions: list[EmotionPrediction] = []
    for row in np.atleast_2d(probabilities):
        best = int(np.argmax(row))
        distribution = {label: float(p) for label, p in zip(labels, row, strict=True)}
        predictions.append(EmotionPrediction(labels[best], float(row[best]), distribution))
    return predictions


class HFEmotionClassifier:
    """Batch facial-expression classifier backed by a ``transformers`` image model (CPU).

    Use :meth:`from_pretrained` to download/load a model from the Hugging Face Hub. The
    constructor accepts an already-loaded model and processor (useful for tests).
    """

    def __init__(self, model: Any, processor: Any, batch_size: int = 16) -> None:
        self.model = model.eval()
        self.processor = processor
        self.batch_size = max(1, batch_size)
        id2label: dict[int, str] = model.config.id2label
        self.labels: tuple[str, ...] = tuple(
            str(id2label[i]).lower() for i in sorted(int(k) for k in id2label)
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        batch_size: int = 16,
        cache_dir: str | None = None,
        revision: str | None = None,
    ) -> HFEmotionClassifier:
        """Load ``model_id`` from the Hugging Face Hub (cached locally after the first download).

        The default model is pinned to ``DEFAULT_MODEL_REVISION``; other models must be given an
        explicit ``revision`` (a commit hash). Only ``safetensors`` weights are accepted, never
        pickle-based ``.bin`` files.
        """
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        if revision is None:
            if model_id != DEFAULT_MODEL_ID:
                raise ValueError(f"Pass an explicit revision (commit hash) for model {model_id!r}.")
            revision = DEFAULT_MODEL_REVISION
        processor = AutoImageProcessor.from_pretrained(
            model_id, revision=revision, cache_dir=cache_dir
        )
        model = AutoModelForImageClassification.from_pretrained(
            model_id, revision=revision, cache_dir=cache_dir, use_safetensors=True
        )
        return cls(model, processor, batch_size=batch_size)

    def predict(self, crops: Sequence[Frame]) -> list[EmotionPrediction]:
        """Classify BGR face crops in batches of ``batch_size``."""
        import torch
        from PIL import Image

        predictions: list[EmotionPrediction] = []
        for start in range(0, len(crops), self.batch_size):
            batch = crops[start : start + self.batch_size]
            images = [Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in batch]
            inputs = self.processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                logits = self.model(**inputs).logits.float().cpu().numpy()
            predictions.extend(probabilities_to_predictions(softmax(logits), self.labels))
        return predictions
