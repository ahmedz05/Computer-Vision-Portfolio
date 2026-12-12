from types import SimpleNamespace

import pytest

from traffic_vision.counter import LineCounter


def track(tid, y, cls="car"):
    return SimpleNamespace(
        track_id=tid,
        centroid=(50, y),
        class_name=cls,
    )


def test_counts_one_crossing_once():
    counter = LineCounter("horizontal", 0.5)
    shape = (100, 100, 3)

    counter.update([track(1, 40)], shape)
    counter.update([track(1, 60)], shape)
    counter.update([track(1, 40)], shape)

    assert counter.total == 1
    assert counter.counts["car"] == 1


def test_counts_vehicle_classes_separately():
    counter = LineCounter("horizontal", 0.5)
    shape = (100, 100, 3)

    counter.update([track(1, 40, "bus")], shape)
    counter.update([track(1, 60, "bus")], shape)

    assert counter.counts["bus"] == 1


def test_vertical_line_direction():
    counter = LineCounter("vertical", 0.5)
    shape = (100, 100, 3)

    left = SimpleNamespace(
        track_id=2, centroid=(40, 50), class_name="truck"
    )
    right = SimpleNamespace(
        track_id=2, centroid=(60, 50), class_name="truck"
    )

    counter.update([left], shape)
    counter.update([right], shape)

    assert counter.directions["right"] == 1


@pytest.mark.parametrize("orientation", ["bad", "", None])
def test_invalid_orientation(orientation):
    with pytest.raises(ValueError):
        LineCounter(orientation)