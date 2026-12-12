import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_pfujisize import estimate_candidates, regression_metrics, split_apple_ids


def test_pfujisize_specimen_splits_are_disjoint_and_complete():
    records = [
        {"apple_id": f"2018_01_{index:03d}"} for index in range(1, 21)
    ] + [
        {"apple_id": f"2020_01_{index:03d}"} for index in range(1, 11)
    ]
    split_map = split_apple_ids(records, seed=7)
    assert set(split_map) == {row["apple_id"] for row in records}
    assert set(split_map.values()) == {"train", "val", "test"}
    assert len(split_map) == len(set(split_map))


def test_pfujisize_estimators_return_positive_diameters_for_spherical_cloud():
    rng = np.random.default_rng(3)
    directions = rng.normal(size=(5000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    points = directions * 0.035
    estimates = estimate_candidates(points)
    assert estimates
    assert all(np.isfinite(value) and value > 0 for value in estimates.values())
    assert estimates["xy_mean_extent_q01_99"] == pytest.approx(70, abs=3)


def test_pfujisize_regression_metrics():
    metrics = regression_metrics([50.0, 60.0, 70.0], [52.0, 58.0, 70.0])
    assert metrics["specimens"] == 3
    assert metrics["mae_mm"] == pytest.approx(4 / 3)
    assert metrics["within_5mm_percent"] == pytest.approx(100)
