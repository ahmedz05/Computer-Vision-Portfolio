"""Inspect the research-only PFuji-Size apple point-cloud archive and ground truth."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

EXPECTED_MD5 = {
    "3-apple_point_clouds.zip": "18bfcefd1efddea646c21d87ad422398",
    "4-apples_GT_diameter_and_centre.txt": "6e8b54de9fe8d34af786265f2f95092d",
    "LICENSE.txt": "2b33a5086efb72954c18f52838a80ca3",
    "readme.txt": "d25a874889b51199d0ffef3c96cb75e5",
}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect(dataset_root: str | Path) -> dict:
    root = Path(dataset_root).resolve()
    checksums = {}
    for name, expected in EXPECTED_MD5.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = md5(path)
        checksums[name] = {
            "expected_md5": expected,
            "actual_md5": actual,
            "matches": actual == expected,
        }
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {name}: {actual}")

    archive_path = root / "3-apple_point_clouds.zip"
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        extensions = Counter(
            PurePosixPath(name).suffix.lower() or "[no extension]"
            for name in names
        )
        top_level = Counter(
            PurePosixPath(name).parts[0]
            for name in names
            if PurePosixPath(name).parts
        )
        pointcloud_files = [
            name for name in names
            if PurePosixPath(name).suffix.lower() in {
                ".ply", ".pcd", ".xyz", ".las", ".laz", ".txt", ".csv",
                ".npy", ".bin", ".obj", ".asc", ".gz", ".zip"
            }
        ]
        first_pointcloud = pointcloud_files[0] if pointcloud_files else (
            names[0] if names else None
        )
        header = ""
        if first_pointcloud:
            with archive.open(first_pointcloud) as handle:
                header = handle.read(8192).decode("ascii", errors="replace")
            if "end_header" in header:
                header = header.split("end_header", 1)[0] + "end_header"

    gt_text = (root / "4-apples_GT_diameter_and_centre.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    readme = (root / "readme.txt").read_text(encoding="utf-8", errors="replace")
    license_text = (root / "LICENSE.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    report = {
        "dataset": "PFuji-Size",
        "source": "https://zenodo.org/records/4723302",
        "doi": "10.5281/zenodo.4723302",
        "data_license": "CC BY-NC-SA 4.0 (research/education only; non-commercial)",
        "pointcloud_archive": {
            "file_count": len(names),
            "pointcloud_count": len(pointcloud_files),
            "total_uncompressed_bytes": sum(
                info.file_size for info in archive.infolist()
            ),
            "extension_counts": dict(extensions),
            "top_level_counts": dict(top_level),
            "sample_paths": names[:60],
            "first_pointcloud_path": first_pointcloud,
            "first_pointcloud_header": header,
        },
        "checksums": checksums,
        "ground_truth": {
            "line_count": len(gt_text.splitlines()),
            "sample": gt_text.splitlines()[:30],
        },
        "readme": readme,
        "license": license_text,
        "scope": (
            "This archive contains segmented apple point clouds and measured "
            "diameter ground truth. It supports a 3D point-cloud sizing benchmark, "
            "not direct validation of the existing 2D calibrated-image pipeline."
        ),
        "limitations": [
            "The dataset is Fuji apples from Spanish orchards/lab, not Egyptian produce.",
            "The license prohibits commercial use and requires attribution and share-alike.",
            "Point-cloud diameter results do not validate the existing 2D image sizer.",
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/pfuji_inventory.json"))
    args = parser.parse_args()
    report = inspect(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "pointcloud_count": report["pointcloud_archive"]["pointcloud_count"],
        "extensions": report["pointcloud_archive"]["extension_counts"],
        "gt_line_count": report["ground_truth"]["line_count"],
        "checksums_verified": all(
            value["matches"] for value in report["checksums"].values()
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
