import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_midv_subset import build_annotation_rows, extract_document_archive, split_documents


def test_document_splits_keep_each_document_type_in_one_partition():
    ids = [f"doc_{index}" for index in range(10)]
    first = split_documents(ids, seed=23)
    second = split_documents(ids, seed=23)
    assert first == second
    assert set(first.values()) == {"train", "val", "test"}


def test_midv_zip_extraction_and_corner_mapping(tmp_path):
    archive_path = tmp_path / "doc.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(
            "smartengines.com/midv-500/dataset/doc_a/ground_truth/TS_1/000001.json",
            json.dumps({"quad": [[10, 10], [100, 10], [100, 80], [10, 80]]}),
        )
        archive.writestr(
            "smartengines.com/midv-500/dataset/doc_a/images/TS_1/000001.tif",
            b"not-a-real-tiff",
        )
        archive.writestr(
            "smartengines.com/midv-500/dataset/doc_a/ground_truth/TS_1/metadata.txt",
            "ignore",
        )
    output_root = tmp_path / "dataset"

    extracted = extract_document_archive(archive_path, output_root, "doc_a")
    rows = build_annotation_rows(output_root, "doc_a", "test")

    assert extracted == 2
    assert len(rows) == 1
    assert rows[0]["video_id"] == "doc_a/TS_1"
    assert rows[0]["document_id"] == "doc_a"
    assert rows[0]["split"] == "test"
    assert json.loads(rows[0]["corner_points"])[2] == [100, 80]
