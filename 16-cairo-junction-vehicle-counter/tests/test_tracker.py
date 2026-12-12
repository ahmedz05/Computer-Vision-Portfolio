
from types import SimpleNamespace

from traffic_vision.tracker import CentroidTracker


def det(x, y, cls="car"):
    return SimpleNamespace(
        bbox=(x, y, 20, 20),
        class_name=cls,
        confidence=0.9,
    )


def test_tracker_assigns_stable_id_to_moving_object():
    tracker = CentroidTracker(max_distance=50)

    first = tracker.update([det(10, 10)])
    second = tracker.update([det(15, 12)])

    assert first[0].track_id == second[0].track_id


def test_tracker_creates_new_id_for_distant_object():
    tracker = CentroidTracker(max_distance=10)

    first = tracker.update([det(0, 0)])
    original_id = first[0].track_id

    second = tracker.update([det(200, 200)])

    new_tracks = [
        track for track in second
        if track.centroid == (210, 210)
    ]

    assert len(new_tracks) == 1
    assert new_tracks[0].track_id != original_id


def test_tracker_keeps_track_for_short_miss():
    tracker = CentroidTracker(max_missed=2)

    first = tracker.update([det(10, 10)])[0]
    second = tracker.update([])[0]

    assert second.track_id == first.track_id
