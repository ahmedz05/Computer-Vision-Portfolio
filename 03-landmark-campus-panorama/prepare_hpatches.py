"""Acquire a balanced HPatches full-sequence subset and ground-truth pairs.

HPatches full sequences provide six real images per scene and H_1_X homographies.
The adapter keeps all images from one scene in one split. The repository code is
MIT; source photographs retain their underlying rights, so this workflow keeps
the data ephemeral and does not redistribute images.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

ARCHIVE_URL = "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip"
SOURCE_URL = "https://github.com/hpatches/hpatches-dataset"
IMAGE_NAMES = {f"{index}.ppm" for index in range(1, 7)}
HOMOGRAPHY_NAMES = {f"H_1_{index}" for index in range(2, 7)}


def assign_sequence_splits(sequence_names: list[str], seed: int = 42) -> dict[str, str]:
    groups = {
        "illumination": sorted(name for name in sequence_names if name.startswith("i_")),
        "viewpoint": sorted(name for name in sequence_names if name.startswith("v_")),
    }
    if not groups["illumination"] or not groups["viewpoint"]:
        raise ValueError("HPatches must contain both illumination and viewpoint sequences")

    rng = random.Random(seed)
    split_map = {}
    for group in groups.values():
        rng.shuffle(group)
        count = len(group)
        train_end = max(1, int(count * 0.70))
        val_end = max(train_end + 1, int(count * 0.85))
        val_end = min(val_end, count - 1)
        for index, name in enumerate(group):
            split_map[name] = (
                "train" if index < train_end
                else "val" if index < val_end
                else "test"
            )
    return split_map


def _download_archive(archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        ARCHIVE_URL,
        headers={"User-Agent": "ComputerVisionPortfolio/1.0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        with archive_path.open("wb") as destination:
            shutil.copyfileobj(response, destination)


def _sequence_members(names: list[str]) -> tuple[list[str], dict[str, dict[str, str]]]:
    members: dict[str, dict[str, str]] = {}
    for name in names:
        parts = PurePosixPath(name).parts
        sequence = next(
            (part for part in parts if part.startswith("i_") or part.startswith("v_")),
            None,
        )
        if sequence is None or not parts:
            continue
        basename = parts[-1]
        if basename in IMAGE_NAMES | HOMOGRAPHY_NAMES:
            members.setdefault(sequence, {})[basename] = name
    sequences = sorted(
        sequence for sequence, files in members.items()
        if IMAGE_NAMES.issubset(files) and HOMOGRAPHY_NAMES.issubset(files)
    )
    return sequences, members


def prepare_archive(archive_path: str | Path, output_dir: str | Path,
                    max_sequences: int = 50, seed: int = 42) -> dict:
    if max_sequences < 6:
        raise ValueError("max_sequences must be at least 6")
    archive_path = Path(archive_path)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path) as archive:
        sequence_names, members = _sequence_members(archive.namelist())
        if len(sequence_names) < 6:
            raise RuntimeError("No usable HPatches full-image sequences found")

        illumination = [name for name in sequence_names if name.startswith("i_")]
        viewpoint = [name for name in sequence_names if name.startswith("v_")]
        per_group = max_sequences // 2
        selected = illumination[:per_group] + viewpoint[:per_group]
        if max_sequences % 2:
            extra_pool = illumination[per_group:] or viewpoint[per_group:]
            selected.append(extra_pool[0])
        selected = selected[:max_sequences]

        split_map = assign_sequence_splits(selected, seed)
        rows = []
        extracted_images = 0

        for sequence in selected:
            sequence_dir = output_dir / sequence
            sequence_dir.mkdir(parents=True, exist_ok=True)
            required_names = sorted(IMAGE_NAMES | HOMOGRAPHY_NAMES)
            for basename in required_names:
                member_name = members[sequence][basename]
                destination = sequence_dir / basename
                with archive.open(member_name) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
                if basename in IMAGE_NAMES:
                    extracted_images += 1

            for target_index in range(2, 7):
                homography_path = sequence_dir / f"H_1_{target_index}"
                homography = np.loadtxt(homography_path, dtype=np.float64)
                if homography.shape != (3, 3) or not np.isfinite(homography).all():
                    raise ValueError(f"Invalid HPatches homography: {homography_path}")
                rows.append({
                    "image1": f"{sequence}/1.ppm",
                    "image2": f"{sequence}/{target_index}.ppm",
                    "scene_id": sequence,
                    "split": split_map[sequence],
                    "pair_id": f"{sequence}_1_{target_index}",
                    "homography_json": json.dumps(homography.tolist(), separators=(",", ":")),
                })

    csv_path = output_dir / "pairs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image1", "image2", "scene_id", "split", "pair_id", "homography_json"],
        )
        writer.writeheader()
        writer.writerows(rows)

    split_counts = {
        split: sum(row["split"] == split for row in rows)
        for split in ("train", "val", "test")
    }
    sequence_counts = {
        split: sum(value == split for value in split_map.values())
        for split in ("train", "val", "test")
    }
    card = {
        "dataset": "HPatches full image sequences",
        "source": SOURCE_URL,
        "archive_url": ARCHIVE_URL,
        "citation": (
            "Balntas et al., HPatches: A benchmark and evaluation of handcrafted "
            "and learned local descriptors, CVPR 2017."
        ),
        "repository_license": "MIT",
        "image_rights_note": (
            "The dataset repository is MIT-licensed, but source photographs originate "
            "from multiple datasets and retain their underlying rights. Use only under "
            "the relevant source terms; do not redistribute images."
        ),
        "sequence_count": len(selected),
        "image_count": extracted_images,
        "pair_count": len(rows),
        "sequence_split_counts": sequence_counts,
        "pair_split_counts": split_counts,
        "sequence_types": {
            "illumination": sum(name.startswith("i_") for name in selected),
            "viewpoint": sum(name.startswith("v_") for name in selected),
        },
        "split_unit": "scene sequence; all five reference-target pairs remain together",
        "homography_direction": "H_1_X maps reference image 1 into target image X",
        "evaluation_direction": "the estimated project homography maps target image X back into reference image 1",
        "limitations": [
            "This validates feature matching and homography geometry, not seam quality or full panorama aesthetics.",
            "HPatches contains planar-dominant scenes; it does not validate arbitrary 3D campus scenes.",
            "No Egyptian campus images are included.",
        ],
    }
    (output_dir / "DATASET_CARD.json").write_text(
        json.dumps(card, indent=2), encoding="utf-8"
    )
    return card


def download_and_prepare(output_dir: str | Path, max_sequences: int = 50,
                         seed: int = 42, archive_path: str | Path | None = None) -> dict:
    output_dir = Path(output_dir)
    archive_path = Path(archive_path) if archive_path else output_dir.parent / "hpatches-sequences-release.zip"
    if not archive_path.is_file():
        _download_archive(archive_path)
    return prepare_archive(archive_path, output_dir, max_sequences, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/hpatches"))
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--max-sequences", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    card = download_and_prepare(args.output, args.max_sequences, args.seed, args.archive)
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
