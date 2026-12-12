
from types import SimpleNamespace

import numpy as np
import pytest

from crowd_vision.density import CrowdDensityAnalyzer


def detection(x, y, width=20, height=40):
    return SimpleNamespace(
        bbox=(x, y, width, height),
        confidence=0.9,
    )


def test_empty_frame_has_zero_people():
    analyzer = CrowdDensityAnalyzer(rows=2, columns=2)

    result = analyzer.analyze([], (100, 100, 3))

    assert result["total_people"] == 0
    assert result["grid_counts"].sum() == 0
    assert result["busiest_cell"] is None


def test_people_are_assigned_to_grid_cells():
    analyzer = CrowdDensityAnalyzer(rows=2, columns=2)

    result = analyzer.analyze(
        [
            detection(10, 10),
            detection(15, 15),
            detection(75, 10),
        ],
        (100, 100, 3),
    )

    assert result["total_people"] == 3
    assert result["grid_counts"].sum() == 3
    assert result["grid_counts"][1, 0] == 2
    assert result["grid_counts"][1, 1] == 1


def test_density_map_has_expected_shape():
    analyzer = CrowdDensityAnalyzer(rows=3, columns=4)

    result = analyzer.analyze(
        [detection(10, 10)],
        (120, 160, 3),
    )

    assert result["density_map"].shape == (3, 4)
    assert np.isfinite(result["density_map"]).all()


@pytest.mark.parametrize(
    "ratio,expected",
    [
        (0.0, "low"),
        (0.14, "low"),
        (0.15, "moderate"),
        (0.34, "moderate"),
        (0.35, "high"),
        (0.59, "high"),
        (0.60, "critical"),
        (1.0, "critical"),
    ],
)
def test_congestion_classification(ratio, expected):
    assert (
        CrowdDensityAnalyzer.classify_congestion(ratio)
        == expected
    )


@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_invalid_congestion_ratio(ratio):
    with pytest.raises(ValueError):
        CrowdDensityAnalyzer.classify_congestion(ratio)


def test_invalid_grid_dimensions():
    with pytest.raises(ValueError):
        CrowdDensityAnalyzer(rows=0, columns=4)


def test_heatmap_dimensions():
    analyzer = CrowdDensityAnalyzer(rows=2, columns=2)

    result = analyzer.analyze(
        [detection(10, 10)],
        (100, 160, 3),
    )

    heatmap = analyzer.create_heatmap(
        result,
        (100, 160, 3),
    )

    assert heatmap.shape == (100, 160, 3)
    assert heatmap.dtype == np.uint8
