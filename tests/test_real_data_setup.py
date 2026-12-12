from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.prepare_real_data import DOWNLOADERS, PROJECTS, safe_extract_zip


def test_data_setup_registers_all_18_projects():
    assert list(PROJECTS) == [f"{number:02d}" for number in range(1, 19)]


def test_data_setup_only_marks_implemented_downloaders():
    assert set(DOWNLOADERS).issubset(PROJECTS)
    assert {"02", "04", "07", "08", "10", "12", "17", "18"} == set(DOWNLOADERS)


def test_safe_zip_extraction_rejects_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("../outside.txt", "not allowed")

    destination = tmp_path / "extracted"
    with pytest.raises(ValueError, match="Unsafe archive path"):
        safe_extract_zip(archive, destination)

    assert not (tmp_path / "outside.txt").exists()
