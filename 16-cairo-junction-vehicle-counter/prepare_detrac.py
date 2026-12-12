"""Convert official UA-DETRAC sequence XML annotations to frame manifests.

The official train/test XML directories are treated as immutable sequence-level
splits. The script never re-splits individual frames and does not copy raw data.
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

CLASS_MAP = {"car": "car", "bus": "bus", "van": "van", "other": "others", "others": "others"}


def _required_float(element, key, context):
    try:
        value = float(element.attrib[key])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Missing or invalid {key} in {context}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {key} in {context}")
    return value


def parse_sequence_xml(xml_path: Path, split: str) -> list[dict]:
    root = ET.parse(xml_path).getroot()
    if root.tag != "sequence":
        raise ValueError(f"Expected <sequence> root in {xml_path}")
    sequence_id = root.attrib.get("name") or xml_path.stem
    records = []
    seen_frames = set()
    for frame in root.findall("frame"):
        frame_number = int(frame.attrib["num"])
        if frame_number in seen_frames:
            raise ValueError(f"Duplicate frame {frame_number} in {xml_path}")
        seen_frames.add(frame_number)
        vehicles = []
        target_list = frame.find("target_list")
        if target_list is not None:
            for target in target_list.findall("target"):
                box = target.find("box")
                attribute = target.find("attribute")
                if box is None or attribute is None:
                    raise ValueError(f"Incomplete target in {xml_path}, frame {frame_number}")
                vehicle_type = attribute.attrib.get("vehicle_type", "").strip().lower()
                if vehicle_type not in CLASS_MAP:
                    raise ValueError(f"Unknown vehicle_type '{vehicle_type}' in {xml_path}")
                left = _required_float(box, "left", xml_path)
                top = _required_float(box, "top", xml_path)
                width = _required_float(box, "width", xml_path)
                height = _required_float(box, "height", xml_path)
                if width <= 0 or height <= 0:
                    raise ValueError(f"Non-positive bounding box size in {xml_path}")
                vehicles.append({
                    "track_id": target.attrib.get("id"),
                    "class": CLASS_MAP[vehicle_type],
                    "bbox_xywh": [left, top, width, height],
                    "bbox_xyxy": [left, top, left + width, top + height],
                    "truncation_ratio": float(attribute.attrib.get("truncation_ratio", 0)),
                })
        records.append({
            "sequence_id": sequence_id,
            "frame_number": frame_number,
            "image": f"DETRAC-Images/{sequence_id}/img{frame_number:05d}.jpg",
            "split": split,
            "vehicles": vehicles,
            "vehicle_count": len(vehicles),
        })
    if not records:
        raise ValueError(f"No frame annotations found in {xml_path}")
    return records


def prepare_detrac(dataset_root: str | Path, output_dir: str | Path) -> dict:
    root = Path(dataset_root).expanduser().resolve()
    output = Path(output_dir)
    sources = {
        "train": root / "DETRAC-Train-Annotations-XML",
        "test": root / "DETRAC-Test-Annotations-XML",
    }
    all_sequences = {}
    for split, directory in sources.items():
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing UA-DETRAC annotation directory: {directory}")
        xml_files = sorted(directory.glob("*.xml"))
        if not xml_files:
            raise ValueError(f"No XML annotation files found in {directory}")
        rows = []
        for xml_path in xml_files:
            records = parse_sequence_xml(xml_path, split)
            sequence_id = records[0]["sequence_id"]
            if sequence_id in all_sequences:
                raise ValueError(f"Sequence {sequence_id} occurs in multiple official splits")
            all_sequences[sequence_id] = split
            rows.extend(records)
        all_sequences[f"__{split}_frames"] = len(rows)
        output.mkdir(parents=True, exist_ok=True)
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    card = {
        "dataset": "UA-DETRAC",
        "dataset_root": str(root),
        "split_policy": "official train/test annotation directories; sequence-level separation",
        "sequence_counts": {
            split: sum(value == split for key, value in all_sequences.items()
                       if not key.startswith("__"))
            for split in sources
        },
        "frame_counts": {
            split: all_sequences[f"__{split}_frames"] for split in sources
        },
        "class_mapping": CLASS_MAP,
        "limitations": [
            "This creates ground-truth manifests; it does not run the project's detector or tracker.",
            "The default image path assumes DETRAC-Images/<sequence>/imgNNNNN.jpg; verify the extracted archive layout before inference.",
            "The dataset contains Chinese traffic scenes, not Cairo junction footage.",
            "Tracking/count evaluation must account for ignored regions and benchmark protocol.",
            "Cairo domain validation requires separately permitted footage and manual ground truth.",
        ],
    }
    (output / "DATASET_CARD.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", default="data/ua_detrac_manifests")
    args = parser.parse_args()
    print(json.dumps(prepare_detrac(args.dataset_root, args.output), indent=2))


if __name__ == "__main__":
    main()
