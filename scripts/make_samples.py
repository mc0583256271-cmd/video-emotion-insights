"""Generate the demo files in ``samples/`` with synthetic, drawn faces (no real people).

    python scripts/make_samples.py

Creates:
  * ``samples/faces.jpg``      - three faces with different expressions (neutral, happy, surprised)
  * ``samples/demo.mp4``       - two faces moving across the frame whose expressions change
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emotion_insights.video_io import VideoWriter, encode_image  # noqa: E402

SKIN_TONES = [(150, 180, 225), (110, 150, 200), (80, 110, 160)]  # BGR
HAIR = [(30, 30, 40), (40, 60, 90), (20, 20, 20)]


@dataclass(frozen=True)
class Expression:
    """Continuous expression parameters (all in [0, 1] unless noted)."""

    smile: float = 0.0  # mouth corners up
    open_mouth: float = 0.0  # jaw drop
    brow_raise: float = 0.0  # eyebrows up (surprise)
    brow_frown: float = 0.0  # inner brows down (anger)
    eye_open: float = 0.5  # 0 = squint, 1 = wide


NEUTRAL = Expression()
HAPPY = Expression(smile=1.0, open_mouth=0.25, eye_open=0.35)
SURPRISED = Expression(open_mouth=1.0, brow_raise=1.0, eye_open=1.0)
ANGRY = Expression(smile=-0.6, brow_frown=1.0, eye_open=0.35)
SAD = Expression(smile=-1.0, brow_raise=0.4, eye_open=0.3)


def blend(a: Expression, b: Expression, t: float) -> Expression:
    """Linear interpolation between two expressions."""
    t = float(np.clip(t, 0, 1))
    return Expression(
        *[(1 - t) * x + t * y for x, y in zip(vars(a).values(), vars(b).values(), strict=True)]
    )


def draw_face(
    canvas: np.ndarray, cx: int, cy: int, size: int, expr: Expression, style: int = 0
) -> None:
    """Draw a shaded, front-facing face centered at (cx, cy); ``size`` is the face height."""
    skin, hair = SKIN_TONES[style % 3], HAIR[style % 3]
    w, h = int(size * 0.38), int(size * 0.5)
    shade = tuple(int(c * 0.8) for c in skin)
    # Neck, hair back, ears, face.
    cv2.rectangle(canvas, (cx - w // 3, cy + h - 10), (cx + w // 3, cy + h + size // 4), shade, -1)
    cv2.ellipse(canvas, (cx, cy - h // 6), (int(w * 1.12), int(h * 1.05)), 0, 0, 360, hair, -1)
    for side in (-1, 1):
        cv2.ellipse(canvas, (cx + side * w, cy + h // 12), (w // 7, h // 5), 0, 0, 360, shade, -1)
    cv2.ellipse(canvas, (cx, cy), (w, h), 0, 0, 360, skin, -1)
    # Hairline.
    cv2.ellipse(
        canvas, (cx, cy - int(h * 0.62)), (int(w * 0.95), int(h * 0.42)), 0, 180, 360, hair, -1
    )

    eye_y, eye_dx = cy - h // 8, int(w * 0.42)
    eye_w = int(w * 0.24)
    eye_h = max(2, int(h * (0.04 + 0.08 * expr.eye_open)))
    for side in (-1, 1):
        ex = cx + side * eye_dx
        cv2.ellipse(canvas, (ex, eye_y), (eye_w, eye_h), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(canvas, (ex, eye_y), max(2, int(eye_w * 0.45)), (50, 70, 90), -1)
        cv2.circle(canvas, (ex, eye_y), max(1, int(eye_w * 0.22)), (10, 10, 10), -1)
        cv2.ellipse(canvas, (ex, eye_y), (eye_w, eye_h), 0, 0, 360, (40, 40, 60), 2)
        # Eyebrow: raised for surprise, inner end lowered for anger, inner end raised for sadness.
        brow_y = eye_y - int(h * (0.13 + 0.09 * expr.brow_raise))
        inner = (
            brow_y
            + int(h * 0.07 * expr.brow_frown)
            - int(h * 0.05 * max(0.0, -expr.smile) * expr.brow_raise)
        )
        p_outer = (ex + side * int(eye_w * 1.2), brow_y)
        p_inner = (ex - side * int(eye_w * 1.0), inner)
        cv2.line(canvas, p_outer, p_inner, hair, max(3, size // 40))

    # Nose.
    nose_top, nose_bottom = (cx, eye_y + h // 12), (cx, cy + int(h * 0.22))
    cv2.line(canvas, nose_top, nose_bottom, shade, max(2, size // 60))
    cv2.ellipse(
        canvas, nose_bottom, (int(w * 0.16), int(h * 0.05)), 0, 0, 180, shade, max(2, size // 60)
    )

    # Mouth: corners move with smile, jaw opens with open_mouth.
    my = cy + int(h * 0.48)
    mw = int(w * (0.42 + 0.16 * max(expr.smile, 0) - 0.18 * expr.open_mouth))
    corner_lift = int(h * 0.2 * expr.smile)
    opening = int(h * 0.4 * expr.open_mouth)
    left, right = (cx - mw, my - corner_lift), (cx + mw, my - corner_lift)
    bottom_mid = (cx, my + int(h * 0.12 * expr.smile) + opening)
    top_mid = (cx, my - int(h * 0.02 * expr.smile) - opening // 4)
    lower = _curve(left, bottom_mid, right)
    upper = _curve(left, top_mid, right)
    if opening > 2 or expr.smile > 0.3:
        polygon = np.vstack([upper, lower[::-1]]).astype(np.int32)
        cv2.fillPoly(canvas, [polygon], (40, 30, 90))
        if expr.smile > 0.3:  # teeth
            teeth = np.vstack(
                [upper, _curve(left, (cx, top_mid[1] + max(4, opening // 2 + 6)), right)[::-1]]
            )
            cv2.fillPoly(canvas, [teeth.astype(np.int32)], (235, 235, 235))
    cv2.polylines(canvas, [upper.astype(np.int32)], False, (60, 50, 140), max(2, size // 50))
    cv2.polylines(canvas, [lower.astype(np.int32)], False, (60, 50, 140), max(2, size // 50))


def _curve(
    p0: tuple[int, int], p1: tuple[int, int], p2: tuple[int, int], n: int = 24
) -> np.ndarray:
    """Quadratic Bezier curve through control point ``p1``."""
    t = np.linspace(0, 1, n)[:, None]
    a, b, c = (np.array(p, dtype=float) for p in (p0, p1, p2))
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t**2 * c


def background(width: int, height: int) -> np.ndarray:
    """A soft vertical gradient background."""
    ramp = np.linspace(0, 1, height)[:, None, None]
    top, bottom = np.array([200, 190, 170]), np.array([140, 130, 115])
    return (
        np.broadcast_to((1 - ramp) * top + ramp * bottom, (height, width, 3))
        .astype(np.uint8)
        .copy()
    )


def finish(frame: np.ndarray) -> np.ndarray:
    """Slight blur and noise so the drawing looks less synthetic to the detector."""
    frame = cv2.GaussianBlur(frame, (3, 3), 0)
    noise = np.random.default_rng(0).normal(0, 3, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


def make_image(path: Path) -> None:
    """Three faces side by side with different expressions."""
    canvas = background(900, 420)
    for i, expr in enumerate([NEUTRAL, HAPPY, SURPRISED]):
        draw_face(canvas, 160 + i * 290, 200, 300, expr, style=i)
    path.write_bytes(encode_image(finish(canvas), ".jpg"))


def make_video(path: Path, seconds: float = 10.0, fps: int = 20) -> None:
    """Two faces drifting horizontally while their expressions change."""
    width, height = 640, 360
    frames = int(seconds * fps)
    # (time, expression) keyframes per face.
    timeline = {
        0: [(0.0, NEUTRAL), (2.5, NEUTRAL), (3.5, HAPPY), (6.5, HAPPY), (7.5, SURPRISED)],
        1: [(0.0, SAD), (4.0, SAD), (5.0, NEUTRAL), (7.0, NEUTRAL), (8.0, ANGRY)],
    }
    with VideoWriter(path, fps, (width, height)) as writer:
        for i in range(frames):
            t = i / fps
            canvas = background(width, height)
            for face, keys in timeline.items():
                cx = int(170 + face * 300 + 40 * np.sin(2 * np.pi * t / seconds + face))
                cy = int(175 + 10 * np.cos(2 * np.pi * t / 4 + face))
                draw_face(canvas, cx, cy, 230, _expression_at(keys, t), style=face)
            writer.write(finish(canvas))


def _expression_at(keys: list[tuple[float, Expression]], t: float) -> Expression:
    """Interpolate the expression at time ``t`` from keyframes."""
    for (t0, e0), (t1, e1) in itertools.pairwise(keys):
        if t0 <= t <= t1:
            return blend(e0, e1, (t - t0) / (t1 - t0))
    return keys[-1][1]


def main() -> None:
    """Write all sample files."""
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    make_image(out / "faces.jpg")
    make_video(out / "demo.mp4")
    for file in sorted(out.iterdir()):
        print(f"{file.name}: {file.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
