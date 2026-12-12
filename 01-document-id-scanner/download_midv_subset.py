"""Download a bounded MIDV-500 document subset and export corner annotations.

MIDV-500 contains 500 mobile-video clips across 50 document types. The paper
states that source document images are public-domain or publicly licensed.
This script evaluates document geometry only: it exports no OCR text, field
values, face crops, or other identity attributes.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import time
import zipfile
import posixpath
import urllib.parse
from ftplib import FTP, all_errors
from pathlib import Path, PurePosixPath

DOCUMENT_TYPES = [
    "01_alb_id",
    "02_aut_drvlic_new",
    "03_aut_id_old",
    "04_aut_id",
    "05_aze_passport",
    "06_bra_passport",
    "07_chl_id",
    "08_chn_homereturn",
    "09_chn_id",
    "10_cze_id",
]
FTP_ROOT = "ftp://smartengines.com/midv-500/dataset"


def split_documents(document_ids: list[str], seed: int = 42) -> dict[str, str]:
    if len(document_ids) < 6:
        raise ValueError("At least 6 document types are required for train/val/test")
    shuffled = list(document_ids)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    train_end = max(1, int(count * 0.70))
    val_end = max(train_end + 1, int(count * 0.85))
    val_end = min(val_end, count - 1)
    return {
        document_id: (
            "train" if index < train_end
            else "val" if index < val_end
            else "test"
        )
        for index, document_id in enumerate(shuffled)
    }


def extract_document_archive(archive_path: str | Path, output_root: str | Path,
                             document_id: str) -> int:
    output_root = Path(output_root).resolve()
    document_root = output_root / document_id
    document_root.mkdir(parents=True, exist_ok=True)
    extracted = 0

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            normalized = member.filename.replace("\\", "/")
            parts = PurePosixPath(normalized).parts
            if not parts or ".." in parts or PurePosixPath(normalized).is_absolute():
                continue
            if "ground_truth" not in parts and "images" not in parts:
                continue
            suffix = PurePosixPath(parts[-1]).suffix.lower()
            if "ground_truth" in parts and suffix != ".json":
                continue
            if "images" in parts and suffix not in {".tif", ".tiff"}:
                continue
            # Provider ZIPs may include the full FTP directory prefix
            # (for example smartengines.com/midv-500/dataset/<document>/...).
            # Strip everything through the selected document directory so the
            # extracted layout is always <output>/<document>/{images,ground_truth}.
            if document_id in parts:
                document_index = parts.index(document_id)
                parts = parts[document_index + 1:]
                if not parts:
                    continue
            target = document_root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            extracted += 1

    if extracted == 0:
        raise RuntimeError(f"No MIDV images/annotations found in {archive_path}")
    return extracted


def build_annotation_rows(dataset_root: str | Path, document_id: str,
                          split: str) -> list[dict]:
    dataset_root = Path(dataset_root).resolve()
    document_root = dataset_root / document_id
    rows = []

    for annotation_path in sorted(document_root.rglob("ground_truth/*.json")):
        try:
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        corners = annotation.get("quad")
        if not isinstance(corners, list) or len(corners) != 4:
            continue
        if any(not isinstance(point, list) or len(point) != 2 for point in corners):
            continue

        relative = annotation_path.relative_to(document_root)
        parts = list(relative.parts)
        ground_truth_index = parts.index("ground_truth")
        # MIDV-500 stores frames as <condition-device>/<clip>_<frame>.json.
        # The clip identifier is the filename stem without its final frame index.
        clip_id = annotation_path.stem.rsplit("_", 1)[0]
        video_path = parts[ground_truth_index + 1] if len(parts) > ground_truth_index + 2 else ""
        video_id = f"{document_id}/{video_path}/{clip_id}".strip("/")
        image_parts = parts.copy()
        image_parts[ground_truth_index] = "images"
        image_parts[-1] = Path(image_parts[-1]).with_suffix(".tif").name
        image_path = document_root.joinpath(*image_parts)
        if not image_path.is_file():
            continue

        rows.append({
            "image_path": (Path(document_id) / Path(*image_parts)).as_posix(),
            "video_id": video_id,
            "document_id": document_id,
            "split": split,
            "corner_points": json.dumps(corners, separators=(",", ":")),
        })
    return rows


def download_and_prepare(output_root: str | Path, document_ids: list[str] | None = None,
                         seed: int = 42) -> dict:
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    document_ids = document_ids or DOCUMENT_TYPES
    split_map = split_documents(document_ids, seed)
    total_extracted = 0
    rows = []

    for document_id in document_ids:
        archive_path = output_root.parent / f"{document_id}.zip"
        url = f"{FTP_ROOT}/{document_id}.zip"
        parsed = urllib.parse.urlsplit(url)
        remote_directory, remote_filename = posixpath.split(parsed.path)
        ftp = FTP()
        try:
            ftp.connect(parsed.hostname, parsed.port or 21, timeout=180)
            ftp.login()
            ftp.set_pasv(True)
            ftp.cwd(remote_directory)
            with archive_path.open("wb") as destination:
                ftp.retrbinary(
                    f"RETR {remote_filename}",
                    destination.write,
                    blocksize=1024 * 1024,
                )
        except all_errors + (OSError,) as error:
            archive_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Could not download MIDV-500 archive {url}: {error}"
            ) from error
        finally:
            try:
                ftp.quit()
            except all_errors:
                ftp.close()
        time.sleep(0.25)

        total_extracted += extract_document_archive(
            archive_path, output_root, document_id
        )
        archive_path.unlink(missing_ok=True)
        rows.extend(build_annotation_rows(
            output_root, document_id, split_map[document_id]
        ))

    if not rows:
        raise RuntimeError("MIDV-500 subset produced no annotated frames")

    annotation_csv = output_root / "annotations.csv"
    with annotation_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "video_id", "document_id", "split", "corner_points"],
        )
        writer.writeheader()
        writer.writerows(rows)

    card = {
        "dataset": "MIDV-500",
        "source": "https://arxiv.org/abs/1807.05786",
        "download_source": FTP_ROOT,
        "citation": "Arlazarov et al., MIDV-500, Computer Optics 43(5), 818–824, 2019. DOI: 10.18287/2412-6179-2019-43-5-818-824.",
        "source_rights": (
            "The paper states that source document images are public-domain or publicly "
            "licensed. Rights are source-specific; retain attribution and do not "
            "redistribute the downloaded archive."
        ),
        "selected_document_types": document_ids,
        "split_document_counts": {
            split: sum(value == split for value in split_map.values())
            for split in ("train", "val", "test")
        },
        "annotated_frames": len(rows),
        "extracted_files": total_extracted,
        "split_frame_counts": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "val", "test")
        },
        "split_unit": "document type; all videos and frames for one document type stay in one split",
        "evaluation_scope": "document boundary localization and four-corner geometry only",
        "privacy_limitations": [
            "Identity-document imagery can contain visible personal information.",
            "The pipeline evaluates only document corners; it does not OCR, store, or report personal fields or face crops.",
            "Raw frames are not uploaded as workflow artifacts or committed to Git.",
        ],
        "conditions": [
            "table",
            "keyboard",
            "hand",
            "partial",
            "clutter",
        ],
    }
    (output_root / "DATASET_CARD.json").write_text(
        json.dumps(card, indent=2), encoding="utf-8"
    )
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/midv500"))
    parser.add_argument("--documents", nargs="+", default=DOCUMENT_TYPES)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    card = download_and_prepare(args.output, args.documents, args.seed)
    print(json.dumps({
        "annotated_frames": card["annotated_frames"],
        "split_document_counts": card["split_document_counts"],
        "split_frame_counts": card["split_frame_counts"],
        "source_rights": card["source_rights"],
    }, indent=2))


if __name__ == "__main__":
    main()
