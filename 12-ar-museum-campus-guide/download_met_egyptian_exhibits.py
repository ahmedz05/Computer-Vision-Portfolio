"""Download public-domain Egyptian exhibit references from The Met Collection API.

The Met's Open Access images are CC0. Only records explicitly marked
isPublicDomain=true are accepted. The primary image is the reference; additional
official photographs of the same object are held-out query views. All views of
one object stay in the same split.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

API_ROOT = "https://collectionapi.metmuseum.org/public/collection"
SEARCH_URL = API_ROOT + "/v1.1/search"
OBJECT_URL = API_ROOT + "/v1/objects/{object_id}"
DEPARTMENT_ID = 10
SOURCE_URL = "https://www.metmuseum.org/hubs/open-access"


def fetch_json(url: str, retries: int = 4) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": "ComputerVisionPortfolio/1.0 (educational dataset use)"}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Unreachable retry state")


def download_image(url: str, path: Path) -> bool:
    if not url:
        return False
    safe_url = urllib.parse.quote(url, safe=":/?&=%#")
    request = urllib.request.Request(
        safe_url, headers={"User-Agent": "ComputerVisionPortfolio/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError):
        return False
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), image))


def assign_object_splits(records: list[dict], seed: int = 42) -> list[dict]:
    if len(records) < 6:
        raise ValueError("at least 6 multi-view objects are required for object-level splits")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    train_end = max(1, int(count * 0.70))
    validation_end = max(train_end + 1, int(count * 0.85))
    validation_end = min(validation_end, count - 1)
    for index, record in enumerate(shuffled):
        record["split"] = (
            "train" if index < train_end
            else "val" if index < validation_end
            else "test"
        )
    return shuffled


def download_dataset(output_dir: str | Path, max_objects: int = 40,
                     max_query_images: int = 1, seed: int = 42) -> dict:
    if max_objects < 6:
        raise ValueError("max_objects must be at least 6")
    if max_query_images < 1:
        raise ValueError("max_query_images must be positive")

    output_dir = Path(output_dir).expanduser().resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    selected = []
    seen_ids = set()
    for offset in range(0, 1000, 100):
        params = urllib.parse.urlencode({
            "departmentId": DEPARTMENT_ID,
            "hasImages": "true",
            "isPublicDomain": "true",
            "q": "Egyptian",
            "limit": 100,
            "offset": offset,
        })
        search = fetch_json(f"{SEARCH_URL}?{params}")
        object_ids = search.get("objectIDs") or []
        if not object_ids:
            break

        for object_id in object_ids:
            if object_id in seen_ids:
                continue
            seen_ids.add(object_id)
            try:
                record = fetch_json(OBJECT_URL.format(object_id=object_id))
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    continue  # stale/deaccessioned search result; not a usable object record
                raise
            time.sleep(0.10)  # stay comfortably below the museum's published rate limit

            if record.get("department") != "Egyptian Art" or record.get("isPublicDomain") is not True:
                continue
            primary_url = record.get("primaryImageSmall") or record.get("primaryImage")
            additional_urls = [
                url for url in (record.get("additionalImages") or []) if url
            ][:max_query_images]
            if not primary_url or not additional_urls:
                continue

            stem = f"met_{int(object_id)}"
            primary_path = image_dir / f"{stem}_reference.jpg"
            if not download_image(primary_url, primary_path):
                continue

            query_paths = []
            for query_index, query_url in enumerate(additional_urls, start=1):
                query_path = image_dir / f"{stem}_query_{query_index:02d}.jpg"
                if download_image(query_url, query_path):
                    query_paths.append(query_path.relative_to(output_dir).as_posix())
            if not query_paths:
                primary_path.unlink(missing_ok=True)
                continue

            title = (record.get("title") or record.get("objectName") or f"Egyptian Art Object {object_id}").strip()
            object_name = (record.get("objectName") or "").strip()
            period = (record.get("period") or "").strip()
            object_date = (record.get("objectDate") or "").strip()
            medium = (record.get("medium") or "").strip()
            description = "; ".join(part for part in (object_name, period, object_date, medium) if part)
            gallery = (record.get("GalleryNumber") or "").strip()
            location = f"The Met, Egyptian Art Gallery {gallery}" if gallery else "The Met, Egyptian Art Department"

            selected.append({
                "object_id": str(object_id),
                "name": title,
                "description": description or title,
                "location": location,
                "period": period,
                "object_date": object_date,
                "medium": medium,
                "object_url": record.get("objectURL", ""),
                "reference_image": primary_path.relative_to(output_dir).as_posix(),
                "query_images": query_paths,
            })
            if len(selected) >= max_objects:
                break

        if len(selected) >= max_objects:
            break

    if len(selected) < 6:
        raise RuntimeError(
            f"Only {len(selected)} multi-view public-domain objects were downloaded; "
            "at least 6 are required."
        )

    selected = assign_object_splits(selected, seed)
    manifest_path = output_dir / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in selected),
        encoding="utf-8",
    )

    csv_path = output_dir / "exhibits.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_path", "exhibit_id", "name", "description", "location", "split"],
        )
        writer.writeheader()
        for item in selected:
            paths = [item["reference_image"], *item["query_images"]]
            for image_path in paths:
                writer.writerow({
                    "image_path": image_path,
                    "exhibit_id": item["object_id"],
                    "name": item["name"],
                    "description": item["description"],
                    "location": item["location"],
                    "split": item["split"],
                })

    split_counts = {
        split: sum(item["split"] == split for item in selected)
        for split in ("train", "val", "test")
    }
    card = {
        "dataset": "The Met Open Access — Egyptian Art multi-view subset",
        "source": SOURCE_URL,
        "api": SEARCH_URL,
        "department_id": DEPARTMENT_ID,
        "query": "Egyptian; hasImages=true; isPublicDomain=true",
        "license": "CC0 1.0 for public-domain images and collection data",
        "objects": len(selected),
        "reference_images": len(selected),
        "query_images": sum(len(item["query_images"]) for item in selected),
        "split_object_counts": split_counts,
        "split_unit": "object_id; reference and query views for one object stay together",
        "query_protocol": "primaryImageSmall reference; additionalImages query views from the same official object record",
        "limitations": [
            "These are official museum photographs, not mobile-camera visitor captures.",
            "The benchmark evaluates multi-view object recognition under museum photography conditions, not live AR tracking.",
            "A correct retrieval does not establish robust performance under arbitrary lighting, occlusion, or phone-camera motion.",
        ],
        "attribution": "The Metropolitan Museum of Art, Open Access Collection API (CC0).",
    }
    (output_dir / "DATASET_CARD.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/met_egyptian"))
    parser.add_argument("--max-objects", type=int, default=40)
    parser.add_argument("--max-query-images", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    card = download_dataset(args.output, args.max_objects, args.max_query_images, args.seed)
    print(json.dumps(card, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
