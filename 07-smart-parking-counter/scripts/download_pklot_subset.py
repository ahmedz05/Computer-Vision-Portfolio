"""Stream a small, reproducible subset of the public PKLot archive.

The full official archive is several gigabytes. This downloader streams it
without storing the archive, extracting only the first N distinct capture dates
per parking lot. It preserves original JPG/XML pairs and never changes labels.

The source is CC BY 4.0; cite Almeida et al. (2015). This is a benchmark subset,
not Cairo-local validation.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

SOURCE_URL = "https://web.inf.ufpr.br/vri/databases/PKLot.tar.gz"
LOT_NAMES = {"PUCPR", "UFPR04", "UFPR05"}
WEATHER_NAMES = {"Cloudy", "Rainy", "Sunny"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def extract_subset(archive: tarfile.TarFile, output_dir: str | Path,
                   max_dates_per_lot: int = 5,
                   selected_lots: set[str] | None = None) -> dict:
    """Extract JPG/XML files for a fixed number of dates from each selected lot."""
    if max_dates_per_lot < 3:
        raise ValueError("max_dates_per_lot must be at least 3 for train/val/test.")
    selected_lots = selected_lots or set(LOT_NAMES)
    unknown = selected_lots - LOT_NAMES
    if unknown or not selected_lots:
        raise ValueError(f"Unknown or empty lot selection: {sorted(unknown)}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dates_by_lot: dict[str, list[str]] = defaultdict(list)
    copied = Counter()
    skipped = Counter()

    for member in archive:
        if not member.isfile():
            continue
        source_path = PurePosixPath(member.name)
        parts = source_path.parts
        lot_index = next((i for i, part in enumerate(parts) if part in LOT_NAMES), None)
        if lot_index is None or lot_index + 3 >= len(parts):
            continue

        lot, weather, date = parts[lot_index:lot_index + 3]
        if lot not in selected_lots or weather not in WEATHER_NAMES:
            continue
        if len(date) != 10 or date[4:5] != "-" or date[7:8] != "-":
            continue

        suffix = PurePosixPath(parts[-1]).suffix.lower()
        if suffix not in IMAGE_SUFFIXES | {".xml"}:
            continue

        selected_dates = dates_by_lot[lot]
        if date not in selected_dates:
            if len(selected_dates) >= max_dates_per_lot:
                skipped["outside_date_limit"] += 1
                continue
            selected_dates.append(date)

        relative = PurePosixPath(*parts[lot_index:])
        if relative.is_absolute() or ".." in relative.parts:
            skipped["unsafe_path"] += 1
            continue

        target = output_dir.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        source = archive.extractfile(member)
        if source is None:
            skipped["unreadable_member"] += 1
            continue
        with source, target.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        copied[lot] += 1

    if not any(copied.values()):
        raise RuntimeError("No PKLot JPG/XML files were extracted; archive layout may have changed.")
    for lot in selected_lots:
        if len(dates_by_lot[lot]) < 3:
            raise RuntimeError(
                f"Only {len(dates_by_lot[lot])} dates found for {lot}; "
                "at least 3 are required for leakage-safe train/val/test."
            )

    report = {
        "dataset": "PKLot",
        "source_url": SOURCE_URL,
        "license": "CC BY 4.0",
        "citation": "Almeida et al., PKLot – A robust dataset for parking lot classification, Expert Systems with Applications, 42(11), 2015.",
        "subset_policy": f"First {max_dates_per_lot} distinct capture dates per selected lot in archive order; all available weather folders for those dates.",
        "selected_lots": sorted(selected_lots),
        "selected_dates": {lot: dates_by_lot[lot] for lot in sorted(selected_lots)},
        "copied_files_by_lot": dict(copied),
        "skipped_files": dict(skipped),
        "local_root": str(output_dir),
        "limitations": [
            "This is a deterministic subset of the official archive, not the full dataset.",
            "The source scenes are Brazilian university parking lots, not Cairo.",
            "The subset order follows the archive's file order; the held-out split is by capture date.",
        ],
    }
    (output_dir / "ACQUISITION_CARD.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def download_subset(output_dir: str | Path, max_dates_per_lot: int = 5,
                    selected_lots: set[str] | None = None) -> dict:
    request = urllib.request.Request(
        SOURCE_URL,
        headers={"User-Agent": "ComputerVisionPortfolioDatasetAcquirer/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            return extract_subset(
                archive, output_dir, max_dates_per_lot, selected_lots
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/pklot_subset"))
    parser.add_argument("--max-dates-per-lot", type=int, default=5)
    parser.add_argument("--lots", nargs="+", choices=sorted(LOT_NAMES),
                        default=sorted(LOT_NAMES))
    args = parser.parse_args()
    report = download_subset(args.output, args.max_dates_per_lot, set(args.lots))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
