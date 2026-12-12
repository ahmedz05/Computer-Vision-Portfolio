import io
import tarfile
from pathlib import Path

import pytest

from scripts.download_pklot_subset import extract_subset


def _archive() -> io.BytesIO:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        entries = [
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-01/frame1.jpg",
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-01/frame1.xml",
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-02/frame2.jpg",
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-02/frame2.xml",
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-03/frame3.jpg",
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-03/frame3.xml",
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-04/frame4.jpg",
            "PKLot/PKLot/UFPR04/Cloudy/2012-09-04/frame4.xml",
        ]
        for name in entries:
            payload = b"test-image-or-xml"
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    buffer.seek(0)
    return buffer


def test_extract_subset_keeps_only_requested_capture_dates(tmp_path):
    with tarfile.open(fileobj=_archive(), mode="r:gz") as archive:
        report = extract_subset(
            archive, tmp_path / "dataset", max_dates_per_lot=3,
            selected_lots={"UFPR04"},
        )

    assert report["selected_dates"]["UFPR04"] == [
        "2012-09-01", "2012-09-02", "2012-09-03"
    ]
    assert report["copied_files_by_lot"]["UFPR04"] == 6
    assert (tmp_path / "dataset/UFPR04/Cloudy/2012-09-01/frame1.jpg").is_file()
    assert not (tmp_path / "dataset/UFPR04/Cloudy/2012-09-04/frame4.jpg").exists()


def test_extract_subset_requires_three_dates(tmp_path):
    with tarfile.open(fileobj=_archive(), mode="r:gz") as archive:
        with pytest.raises(ValueError, match="at least 3"):
            extract_subset(
                archive, tmp_path / "dataset", max_dates_per_lot=2,
                selected_lots={"UFPR04"},
            )


def test_extract_subset_rejects_unsafe_member_paths(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        name = "PKLot/PKLot/UFPR04/Cloudy/2012-09-01/frame.jpg"
        payload = b"good"
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
        name = "PKLot/PKLot/UFPR04/Cloudy/2012-09-01/../../escape.jpg"
        info = tarfile.TarInfo(name)
        info.size = len(b"bad")
        archive.addfile(info, io.BytesIO(b"bad"))
        for day in ("2012-09-02", "2012-09-03"):
            name = f"PKLot/PKLot/UFPR04/Cloudy/{day}/frame.jpg"
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    buffer.seek(0)
    with tarfile.open(fileobj=buffer, mode="r:gz") as archive:
        report = extract_subset(
            archive, tmp_path / "dataset", max_dates_per_lot=3,
            selected_lots={"UFPR04"},
        )
    assert report["skipped_files"].get("unsafe_path", 0) == 1
    assert not (tmp_path / "escape.jpg").exists()
