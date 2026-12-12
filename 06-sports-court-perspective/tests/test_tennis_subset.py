import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_tennis_subset import assign_video_splits, extract_video_id
from evaluate_tennis_court import score_lines


def test_extract_tennis_video_id_from_frame_id():
    assert extract_video_id("PuXlxKdUIes_2450") == "PuXlxKdUIes"


def test_tennis_video_splits_are_disjoint_and_reproducible():
    video_ids = [f"video_{index:02d}" for index in range(20)]
    first = assign_video_splits(video_ids, seed=11)
    second = assign_video_splits(video_ids, seed=11)
    assert first == second
    assert set(first.values()) == {"train", "val", "test"}


def test_tennis_keypoint_line_support_perfect_prediction():
    points = [
        [10, 10], [90, 10], [10, 90], [90, 90],
        [25, 10], [25, 90], [75, 10], [75, 90],
        [25, 30], [75, 30], [25, 70], [75, 70],
        [50, 30], [50, 70],
    ]
    from evaluate_tennis_court import COURT_SEGMENTS
    lines = [[*points[a], *points[b]] for a, b in COURT_SEGMENTS]
    metrics = score_lines(lines, points, distance_threshold=1.0)
    assert metrics["ground_truth_line_recall"] == pytest.approx(1.0)
    assert metrics["predicted_line_precision"] == pytest.approx(1.0)
    assert metrics["line_support_f1"] == pytest.approx(1.0)



def test_tennis_ground_truth_segment_is_clipped_to_visible_frame():
    from evaluate_tennis_court import _clip_segment_to_image
    import numpy as np

    clipped = _clip_segment_to_image(
        np.array([-20.0, 10.0]),
        np.array([120.0, 10.0]),
        width=100,
        height=80,
    )
    assert clipped is not None
    assert clipped[0].tolist() == pytest.approx([0.0, 10.0])
    assert clipped[1].tolist() == pytest.approx([99.0, 10.0])
