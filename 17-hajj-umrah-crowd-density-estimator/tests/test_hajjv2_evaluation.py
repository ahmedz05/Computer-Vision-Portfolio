import csv

import numpy as np
import pytest

from evaluate_hajjv2 import load_annotations, regression_metrics


def test_load_annotations_reads_documented_schema(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_text(
        "video_id,time_s,gt_count\nclip_01,1.0,120\nclip_01,2.0,135\n",
        encoding="utf-8",
    )

    rows = load_annotations(path)

    assert rows == [
        {"video_id": "clip_01", "time_s": 1.0, "gt_count": 120},
        {"video_id": "clip_01", "time_s": 2.0, "gt_count": 135},
    ]


def test_load_annotations_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("video_id,count\nclip_01,4\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain columns"):
        load_annotations(path)


@pytest.mark.parametrize(
    "row",
    ["clip,-1,4", "clip,1,-4", "clip,nan,4", ",1,4", "clip,nope,4"],
)
def test_load_annotations_rejects_invalid_values(tmp_path, row):
    path = tmp_path / "bad.csv"
    path.write_text(f"video_id,time_s,gt_count\n{row}\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_annotations(path)


def test_load_annotations_rejects_empty_csv(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("video_id,time_s,gt_count\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no data rows"):
        load_annotations(path)


def test_regression_metrics():
    metrics = regression_metrics([100, 200, 300], [110, 180, 330])

    assert metrics["frames_evaluated"] == 3
    assert metrics["mae"] == pytest.approx(20.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(700))
    assert metrics["mean_error_bias"] == pytest.approx(0.0)
    assert metrics["within_10_percent"] == pytest.approx(1.0)


def test_regression_metrics_rejects_empty_or_mismatched_inputs():
    with pytest.raises(ValueError):
        regression_metrics([], [])
    with pytest.raises(ValueError):
        regression_metrics([1], [1, 2])
