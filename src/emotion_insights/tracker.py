"""Simple multi-face tracker: keeps a stable ID per face across frames using IoU and distance."""

from __future__ import annotations

import math
from dataclasses import dataclass

from emotion_insights.face_detector import Box, iou


@dataclass
class Track:
    """A tracked face: its ID, last known box and how many updates it has been unseen."""

    track_id: int
    box: Box
    missed: int = 0


class IoUTracker:
    """Greedy IoU tracker with a center-distance fallback.

    Each call to :meth:`update` receives the boxes detected in one analyzed frame and returns one ID
    per box. A detection is matched to an existing track when their IoU is at least
    ``iou_threshold``; if no track overlaps enough, the closest track whose center lies within
    ``max_center_distance`` (as a multiple of the track's box size) is used instead. This fallback
    matters because frames are sampled sparsely (e.g. 2 fps), so faces can move between samples.
    Tracks unseen for more than ``max_missed`` updates are dropped; unmatched detections start new
    tracks with fresh IDs.
    """

    def __init__(
        self, iou_threshold: float = 0.3, max_center_distance: float = 1.0, max_missed: int = 3
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_center_distance = max_center_distance
        self.max_missed = max_missed
        self._tracks: list[Track] = []
        self._next_id = 1

    @property
    def tracks(self) -> list[Track]:
        """Currently active tracks."""
        return list(self._tracks)

    def update(self, boxes: list[Box]) -> list[int]:
        """Assign track IDs to ``boxes`` (in the same order) and update internal state."""
        assigned: list[int | None] = [None] * len(boxes)
        free_tracks = set(range(len(self._tracks)))
        free_boxes = set(range(len(boxes)))

        for score, t_idx, b_idx in self._candidate_pairs(boxes):
            if t_idx in free_tracks and b_idx in free_boxes and score > 0:
                track = self._tracks[t_idx]
                track.box, track.missed = boxes[b_idx], 0
                assigned[b_idx] = track.track_id
                free_tracks.discard(t_idx)
                free_boxes.discard(b_idx)

        for t_idx in free_tracks:
            self._tracks[t_idx].missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]

        for b_idx in sorted(free_boxes):
            track = Track(self._next_id, boxes[b_idx])
            self._next_id += 1
            self._tracks.append(track)
            assigned[b_idx] = track.track_id
        return [track_id for track_id in assigned if track_id is not None]

    def _candidate_pairs(self, boxes: list[Box]) -> list[tuple[float, int, int]]:
        """Score every (track, box) pair; IoU matches always rank above distance matches."""
        pairs: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._tracks):
            for b_idx, box in enumerate(boxes):
                overlap = iou(track.box, box)
                if overlap >= self.iou_threshold:
                    pairs.append((1.0 + overlap, t_idx, b_idx))
                    continue
                distance = _normalized_center_distance(track.box, box)
                if distance <= self.max_center_distance:
                    pairs.append((1.0 - distance / (self.max_center_distance + 1e-9), t_idx, b_idx))
        pairs.sort(key=lambda pair: pair[0], reverse=True)
        return pairs


def _normalized_center_distance(a: Box, b: Box) -> float:
    """Distance between box centers divided by the larger side of ``a``."""
    (ax, ay), (bx, by) = a.center, b.center
    scale = max(a.w, a.h, 1)
    return math.hypot(ax - bx, ay - by) / scale
