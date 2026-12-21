"""Tests for the IoU face tracker."""

from __future__ import annotations

from emotion_insights.face_detector import Box
from emotion_insights.tracker import IoUTracker


def test_ids_stay_stable_across_frames() -> None:
    tracker = IoUTracker()
    first = tracker.update([Box(10, 10, 50, 50), Box(200, 10, 50, 50)])
    second = tracker.update([Box(14, 12, 50, 50), Box(205, 11, 50, 50)])
    third = tracker.update([Box(18, 14, 50, 50), Box(210, 12, 50, 50)])
    assert first == [1, 2]
    assert second == [1, 2]
    assert third == [1, 2]


def test_order_of_detections_does_not_change_ids() -> None:
    tracker = IoUTracker()
    tracker.update([Box(10, 10, 50, 50), Box(200, 10, 50, 50)])
    assert tracker.update([Box(202, 10, 50, 50), Box(12, 10, 50, 50)]) == [2, 1]


def test_new_face_gets_new_id() -> None:
    tracker = IoUTracker()
    assert tracker.update([Box(10, 10, 50, 50)]) == [1]
    assert tracker.update([Box(12, 10, 50, 50), Box(300, 200, 40, 40)]) == [1, 2]


def test_center_distance_fallback_for_fast_motion() -> None:
    tracker = IoUTracker(iou_threshold=0.3, max_center_distance=1.0)
    tracker.update([Box(0, 0, 100, 100)])
    # Moved 80 px: IoU ~0.06 (below threshold) but center within one box size.
    assert tracker.update([Box(80, 0, 100, 100)]) == [1]


def test_far_away_face_is_not_matched() -> None:
    tracker = IoUTracker(max_center_distance=1.0)
    tracker.update([Box(0, 0, 50, 50)])
    assert tracker.update([Box(400, 400, 50, 50)]) == [2]


def test_track_survives_short_gap_and_expires_after_long_gap() -> None:
    tracker = IoUTracker(max_missed=2)
    tracker.update([Box(10, 10, 50, 50)])
    tracker.update([])
    tracker.update([])
    assert tracker.update([Box(11, 10, 50, 50)]) == [1]  # missed 2 updates: still alive
    for _ in range(3):
        tracker.update([])
    assert tracker.tracks == []
    assert tracker.update([Box(11, 10, 50, 50)]) == [2]  # expired: new ID


def test_one_detection_cannot_claim_two_tracks() -> None:
    tracker = IoUTracker()
    tracker.update([Box(10, 10, 50, 50), Box(30, 10, 50, 50)])
    ids = tracker.update([Box(20, 10, 50, 50)])
    assert len(ids) == 1
    assert ids[0] in (1, 2)
    assert len(tracker.tracks) == 2


def test_empty_update_returns_empty_list() -> None:
    assert IoUTracker().update([]) == []
