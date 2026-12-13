import pytest

from src.pklot_dataset import evaluate_pklot_predictions, parse_pklot_annotation


@pytest.fixture
def pklot_xml(tmp_path):
    path = tmp_path / "sample.xml"
    path.write_text(
        """<?xml version="1.0"?>
        <parking id="UFPR04">
          <space id="1" occupied="1">
            <contour>
              <point x="10" y="10"/><point x="40" y="10"/>
              <point x="40" y="30"/><point x="10" y="30"/>
            </contour>
          </space>
          <space id="2" occupied="0">
            <contour>
              <point x="50" y="10"/><point x="80" y="10"/>
              <point x="80" y="30"/><point x="50" y="30"/>
            </contour>
          </space>
          <space id="3">
            <contour>
              <point x="90" y="10"/><point x="120" y="10"/>
              <point x="120" y="30"/><point x="90" y="30"/>
            </contour>
          </space>
        </parking>""",
        encoding="utf-8",
    )
    return path


def test_parse_pklot_xml(pklot_xml):
    result = parse_pklot_annotation(pklot_xml, (100, 150, 3))
    assert result["parking_lot_id"] == "UFPR04"
    assert result["total_spaces"] == 3
    assert result["occupied_spaces"] == 1
    assert result["empty_spaces"] == 1
    assert result["unknown_spaces"] == 1
    assert result["spaces"][0] == {
        "id": "1",
        "polygon": [[10, 10], [40, 10], [40, 30], [10, 30]],
        "status": "occupied",
    }


def test_parse_rejects_coordinates_outside_image(pklot_xml):
    with pytest.raises(ValueError, match="outside the image"):
        parse_pklot_annotation(pklot_xml, (20, 20, 3))


def test_parse_rejects_invalid_xml(tmp_path):
    path = tmp_path / "broken.xml"
    path.write_text("<parking>", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not read"):
        parse_pklot_annotation(path, (100, 150, 3))


def test_parse_rejects_empty_annotation(tmp_path):
    path = tmp_path / "empty.xml"
    path.write_text('<parking id="UFPR04"/>', encoding="utf-8")
    with pytest.raises(ValueError, match="No <space>"):
        parse_pklot_annotation(path, (100, 150, 3))


def test_evaluate_predictions_reports_binary_metrics(pklot_xml):
    annotation = parse_pklot_annotation(pklot_xml, (100, 150, 3))
    metrics = evaluate_pklot_predictions(
        {"1": "occupied", "2": "occupied", "3": "empty"},
        annotation,
    )
    assert metrics["evaluated_spaces"] == 2
    assert metrics["true_positive"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["true_negative"] == 0
    assert metrics["false_negative"] == 0
    assert metrics["accuracy"] == 0.5
    assert metrics["overall_error_rate"] == 0.5


def test_evaluate_rejects_no_matching_ids(pklot_xml):
    annotation = parse_pklot_annotation(pklot_xml, (100, 150, 3))
    with pytest.raises(ValueError, match="No prediction IDs match"):
        evaluate_pklot_predictions({"other": "empty"}, annotation)
