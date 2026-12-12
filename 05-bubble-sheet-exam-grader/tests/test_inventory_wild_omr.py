import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inventory_wild_omr import inventory


def test_inventory_reports_images_csv_columns_and_json_keys(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "images").mkdir()
    (root / "images" / "sheet.jpg").write_bytes(b"fake-image")
    (root / "answers.csv").write_text("sheet_id,q1,q2\nS01,A,B\n", encoding="utf-8")
    (root / "metadata.json").write_text('{"sheet_id":"S01","capture":"flat"}', encoding="utf-8")
    (root / "README.md").write_text("Wild OMR", encoding="utf-8")

    output = tmp_path / "inventory.json"
    report = inventory(root, output)

    assert report["image_file_count"] == 1
    assert report["annotation_files"][0]["columns"] == ["sheet_id", "q1", "q2"]
    assert any(item.get("top_level_keys") == ["sheet_id", "capture"] for item in report["annotation_files"])
    assert json.loads(output.read_text(encoding="utf-8"))["file_count"] == 4
