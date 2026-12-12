"""Extract a bounded tennis-court keypoint subset from the pinned HF ZIP by HTTP ranges.

The provider's train/validation lists can contain frames from the same YouTube
video. This adapter merges both lists and creates new video-ID-disjoint splits.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from remotezip import RemoteZip

DATASET_URL = (
    "https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset/"
    "resolve/1a4d5378fa691bbaab5328f84021dfa1f2bacd56/tennis_court_det_dataset.zip"
)
REVISION = "1a4d5378fa691bbaab5328f84021dfa1f2bacd56"


def extract_video_id(frame_id: str) -> str:
    if "_" not in frame_id:
        raise ValueError(f"Frame ID does not contain a video/frame separator: {frame_id}")
    video_id, frame_number = frame_id.rsplit("_", 1)
    if not video_id or not frame_number.isdigit():
        raise ValueError(f"Invalid tennis frame ID: {frame_id}")
    return video_id


def assign_video_splits(video_ids: list[str], seed: int = 42) -> dict[str, str]:
    if len(video_ids) < 6:
        raise ValueError("At least 6 source videos are required for grouped splits")
    shuffled = sorted(set(video_ids))
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    train_end = max(1, int(count * 0.70))
    val_end = max(train_end + 1, int(count * 0.85))
    val_end = min(val_end, count - 1)
    return {
        video_id: (
            "train" if index < train_end
            else "val" if index < val_end
            else "test"
        )
        for index, video_id in enumerate(shuffled)
    }


def prepare_subset(output_dir: str | Path, max_videos: int = 60,
                   frames_per_video: int = 5, seed: int = 42,
                   url: str = DATASET_URL) -> dict:
    if max_videos < 6 or frames_per_video < 1:
        raise ValueError("max_videos must be >= 6 and frames_per_video must be positive")
    output_dir = Path(output_dir).expanduser().resolve()
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    with RemoteZip(url) as archive:
        train_records = json.loads(archive.read("data/data_train.json"))
        provider_val_records = json.loads(archive.read("data/data_val.json"))
        all_records = train_records + provider_val_records

        by_video = defaultdict(list)
        for record in all_records:
            frame_id = str(record["id"])
            keypoints = record.get("kps")
            if not isinstance(keypoints, list) or len(keypoints) != 14:
                continue
            if any(
                not isinstance(point, list) or len(point) != 2
                or not all(isinstance(value, (int, float)) for value in point)
                for point in keypoints
            ):
                continue
            by_video[extract_video_id(frame_id)].append(record)

        eligible_videos = sorted(
            video_id for video_id, records in by_video.items()
            if len(records) >= frames_per_video
        )
        rng = random.Random(seed)
        rng.shuffle(eligible_videos)
        selected_videos = sorted(eligible_videos[:max_videos])
        if len(selected_videos) < 6:
            raise RuntimeError(
                f"Only {len(selected_videos)} source videos have enough frames"
            )
        split_map = assign_video_splits(selected_videos, seed)

        provider_train_videos = {
            extract_video_id(str(record["id"])) for record in train_records
        }
        provider_val_videos = {
            extract_video_id(str(record["id"])) for record in provider_val_records
        }
        provider_overlap = provider_train_videos & provider_val_videos

        rows = []
        extracted_images = 0
        for video_id in selected_videos:
            video_records = sorted(
                by_video[video_id],
                key=lambda record: int(str(record["id"]).rsplit("_", 1)[1]),
            )
            indices = np.linspace(
                0, len(video_records) - 1, frames_per_video, dtype=int
            )
            for index in sorted(set(indices.tolist())):
                record = video_records[index]
                frame_id = str(record["id"])
                member = f"data/images/{frame_id}.png"
                payload = archive.read(member)
                image = cv2.imdecode(
                    np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if image is None:
                    raise ValueError(f"Could not decode archive image {member}")
                destination = image_dir / f"{frame_id}.png"
                destination.write_bytes(payload)
                extracted_images += 1
                rows.append({
                    "image_path": f"images/{frame_id}.png",
                    "frame_id": frame_id,
                    "sequence_id": video_id,
                    "split": split_map[video_id],
                    "court_points_json": json.dumps(
                        record["kps"], separators=(",", ":")
                    ),
                })

    annotation_path = output_dir / "annotations.csv"
    with annotation_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_path", "frame_id", "sequence_id", "split",
                "court_points_json",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    split_video_counts = {
        split: sum(value == split for value in split_map.values())
        for split in ("train", "val", "test")
    }
    split_frame_counts = {
        split: sum(row["split"] == split for row in rows)
        for split in ("train", "val", "test")
    }
    card = {
        "dataset": "Tennis Court Keypoints Dataset",
        "source": "https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset",
        "archive_url": url,
        "revision": REVISION,
        "license": "MIT declared by the dataset mirror; source video rights may vary",
        "provider_train_records": len(train_records),
        "provider_validation_records": len(provider_val_records),
        "provider_video_ids_in_both_splits": len(provider_overlap),
        "provider_overlap_video_sample": sorted(provider_overlap)[:20],
        "selected_source_videos": len(selected_videos),
        "selected_images": extracted_images,
        "frames_per_video": frames_per_video,
        "video_split_counts": split_video_counts,
        "frame_split_counts": split_frame_counts,
        "split_unit": "source YouTube video ID extracted from frame ID",
        "keypoints_per_image": 14,
        "image_size": "1280x720",
        "sampling": "Evenly spaced frames within each selected source video",
        "limitations": [
            "The provider's original train/validation split contains source video IDs in both splits; this adapter merges the records and re-splits by video ID.",
            "The mirror declares MIT, but the images were extracted from YouTube tournament highlights; underlying video rights may vary.",
            "The project evaluates classical Hough line support against the annotated court lines; it does not train a 14-keypoint model.",
            "The dataset is broadcast tennis footage, not a local sports-court capture.",
        ],
    }
    (output_dir / "DATASET_CARD.json").write_text(
        json.dumps(card, indent=2), encoding="utf-8"
    )
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/tennis_subset"))
    parser.add_argument("--max-videos", type=int, default=60)
    parser.add_argument("--frames-per-video", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    card = prepare_subset(
        args.output, args.max_videos, args.frames_per_video, args.seed
    )
    print(json.dumps({
        "selected_source_videos": card["selected_source_videos"],
        "selected_images": card["selected_images"],
        "provider_video_ids_in_both_splits": card["provider_video_ids_in_both_splits"],
        "video_split_counts": card["video_split_counts"],
        "frame_split_counts": card["frame_split_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
