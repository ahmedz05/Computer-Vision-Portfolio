"""Inspect the public 7.25 GB tennis keypoint ZIP using HTTP range reads.

The inventory reads ZIP metadata and small text annotations only. It does not
download or upload image pixels.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import PurePosixPath
from remotezip import RemoteZip

DATASET_URL = (
    "https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset/"
    "resolve/1a4d5378fa691bbaab5328f84021dfa1f2bacd56/tennis_court_det_dataset.zip"
)
DATASET_CARD = {
    "dataset": "Tennis Court Keypoints Dataset",
    "source": "https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset",
    "revision": "1a4d5378fa691bbaab5328f84021dfa1f2bacd56",
    "license": "MIT (dataset mirror declaration)",
    "reported_images": 8841,
    "reported_keypoints_per_image": 14,
    "reported_resolution": "1280x720",
    "reported_split": "75% train / 25% validation",
    "rights_note": (
        "The mirror declares MIT, but the source README says images were extracted "
        "from YouTube tournament highlights. Do not redistribute image pixels; "
        "validate underlying video rights before commercial use."
    ),
    "split_limitation": (
        "The provider documents train/validation proportions but does not document "
        "video-level grouping. Treat the validation split as potentially frame-correlated."
    ),
}


def summarize_names(names: list[str]) -> dict:
    extensions = Counter(PurePosixPath(name).suffix.lower() or "[no extension]" for name in names)
    top_level = Counter(PurePosixPath(name).parts[0] for name in names if PurePosixPath(name).parts)
    text_files = [
        name for name in names
        if PurePosixPath(name).suffix.lower() in {".txt", ".csv", ".json", ".yaml", ".yml"}
    ]
    return {
        "file_count": len(names),
        "extension_counts": dict(extensions),
        "top_level_counts": dict(top_level),
        "text_files": text_files[:100],
        "sample_paths": names[:100],
    }


def inspect_archive(url: str = DATASET_URL) -> dict:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=45) as response:
        accept_ranges = response.headers.get("Accept-Ranges", "").lower()
        content_length = response.headers.get("Content-Length")
        final_url = response.geturl()
    if accept_ranges != "bytes":
        raise RuntimeError(
            "The dataset host did not advertise byte-range support; refusing to "
            "download the full 7.25 GB archive for an inventory."
        )

    with RemoteZip(url) as archive:
        names = archive.namelist()
        report = {
            **DATASET_CARD,
            "final_url_host": urllib.request.urlparse(final_url).netloc if hasattr(urllib.request, "urlparse") else "huggingface.co",
            "content_length_bytes": int(content_length) if content_length else None,
            **summarize_names(names),
        }
        samples = {}
        for name in report["text_files"]:
            info = archive.getinfo(name)
            if info.file_size > 2_000_000:
                continue
            try:
                samples[name] = archive.read(name).decode("utf-8", errors="replace")[:12000]
            except Exception as error:
                samples[name] = f"Could not read text member: {error}"
            if len(samples) >= 10:
                break
        report["text_samples"] = samples
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="outputs/tennis_dataset_inventory.json")
    parser.add_argument("--url", type=str, default=DATASET_URL)
    args = parser.parse_args()
    report = inspect_archive(args.url)
    output = __import__("pathlib").Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "file_count": report["file_count"],
        "extension_counts": report["extension_counts"],
        "top_level_counts": report["top_level_counts"],
        "text_files": report["text_files"],
    }, indent=2))


if __name__ == "__main__":
    main()
