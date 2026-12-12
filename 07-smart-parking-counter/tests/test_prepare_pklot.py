import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.prepare_pklot import build_manifest, parse_annotation, _split_for_dates


def _make_pair(root: Path, lot: str, weather: str, date: str, stamp: str,
               occupied: int = 0) -> None:
    folder = root / lot / weather / date
    folder.mkdir(parents=True, exist_ok=True)
    image = np.full((80, 120, 3), 100, dtype=np.uint8)
    assert cv2.imwrite(str(folder / f"{stamp}.jpg"), image)
    xml = f"""<parking id="{lot}">
      <space id="1" occupied="{occupied}">
        <rotatedRect><center x="30" y="30"/><size w="20" h="30"/><angle d="0"/></rotatedRect>
        <contour>
          <point x="20" y="15"/><point x="40" y="15"/>
          <point x="40" y="45"/><point x="20" y="45"/>
        </contour>
      </space>
    </parking>"""
    (folder / f"{stamp}.xml").write_text(xml, encoding="utf-8")


def test_parse_annotation_reads_polygon_and_occupancy(tmp_path):
    xml = tmp_path / "sample.xml"
    xml.write_text(
        '<parking id="UFPR04"><space id="7" occupied="1"><contour>'
        '<point x="1" y="2"/><point x="8" y="2"/><point x="8" y="9"/>'
        '</contour></space></parking>',
        encoding="utf-8",
    )
    result = parse_annotation(xml, 20, 20)
    assert result["parking_lot_id"] == "UFPR04"
    assert result["spaces"][0]["id"] == "7"
    assert result["spaces"][0]["occupied"] == 1
    assert result["spaces"][0]["polygon"] == [[1.0, 2.0], [8.0, 2.0], [8.0, 9.0]]


def test_parse_annotation_rejects_out_of_bounds_point(tmp_path):
    xml = tmp_path / "bad.xml"
    xml.write_text(
        '<parking><space id="1" occupied="0"><contour>'
        '<point x="1" y="2"/><point x="80" y="2"/><point x="8" y="9"/>'
        '</contour></space></parking>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Out-of-bounds"):
        parse_annotation(xml, 20, 20)


def test_date_split_has_all_splits_and_no_overlap():
    dates = [f"2024-01-{day:02d}" for day in range(1, 11)]
    assignments = _split_for_dates(dates, 42)
    assert set(assignments.values()) == {"train", "validation", "test"}
    assert len(assignments) == len(dates)


def test_date_split_rejects_too_few_dates():
    with pytest.raises(ValueError, match="at least 3"):
        _split_for_dates(["2024-01-01", "2024-01-02"], 42)


def test_build_manifest_indexes_real_image_xml_pairs_and_writes_card(tmp_path):
    dataset_root = tmp_path / "PKLot"
    for index, day in enumerate(("2013-01-01", "2013-01-02", "2013-01-03",
                                 "2013-01-04", "2013-01-05", "2013-01-06")):
        _make_pair(dataset_root, "UFPR04", "Sunny", day, f"{day}_06_00_00",
                   occupied=index % 2)

    output = tmp_path / "prepared"
    result = build_manifest(dataset_root, output, seed=7)

    records = [json.loads(line) for line in result["manifest"].read_text(
        encoding="utf-8").splitlines()]
    card = json.loads(result["dataset_card"].read_text(encoding="utf-8"))

    assert len(records) == 6
    assert {record["split"] for record in records} == {"train", "validation", "test"}
    assert all(record["spaces"][0]["polygon"] for record in records)
    assert card["image_count"] == 6
    assert card["split_image_counts"]["train"] > 0
    assert card["split_space_class_counts"]["train"]



def test_parse_annotation_preserves_missing_occupancy_as_unknown(tmp_path):
    xml = tmp_path / "unknown.xml"
    xml.write_text(
        '<parking id="UFPR04"><space id="9"><contour>'
        '<point x="1" y="2"/><point x="8" y="2"/><point x="8" y="9"/>'
        '</contour></space></parking>',
        encoding="utf-8",
    )
    result = parse_annotation(xml, 20, 20)
    assert result["spaces"][0]["occupied"] is None
