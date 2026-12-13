"""Utilities for reading the original PKLot XML parking-space annotations."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path


def parse_pklot_annotation(xml_path, image_shape):
    """Parse a PKLot XML file into pixel-coordinate polygons and occupancy labels.

    PKLot stores the parking-lot identifier on the root element, each space as
    a <space id="..." occupied="0|1"> element, and polygon vertices under
    <contour><point x="..." y="..."/></contour>.
    """
    xml_path = Path(xml_path)
    if len(image_shape) < 2:
        raise ValueError("image_shape must include height and width")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")

    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ValueError(f"Could not read PKLot annotation: {xml_path}") from exc

    spaces = []
    seen_ids = set()
    for element in root.findall("space"):
        raw_id = element.get("id")
        if raw_id is None or not raw_id.strip():
            raise ValueError("Every PKLot space must have an id")
        space_id = str(raw_id).strip()
        if space_id in seen_ids:
            raise ValueError(f"Duplicate PKLot space id: {space_id}")
        seen_ids.add(space_id)

        contour = element.find("contour")
        if contour is None:
            raise ValueError(f"Space {space_id} has no contour")

        points = []
        for point in contour.findall("point"):
            try:
                x = float(point.attrib["x"])
                y = float(point.attrib["y"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Space {space_id} has an invalid contour point") from exc
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"Space {space_id} has coordinates outside the image")
            points.append([int(round(x)), int(round(y))])

        if len(points) < 3:
            raise ValueError(f"Space {space_id} contour needs at least 3 points")

        occupied_value = element.get("occupied")
        if occupied_value is None:
            status = "unknown"
        elif occupied_value.strip() == "1":
            status = "occupied"
        elif occupied_value.strip() == "0":
            status = "empty"
        else:
            raise ValueError(
                f"Space {space_id} has unsupported occupied value: {occupied_value}"
            )

        spaces.append({
            "id": space_id,
            "polygon": points,
            "status": status,
        })

    if not spaces:
        raise ValueError(f"No <space> annotations found in {xml_path}")

    return {
        "parking_lot_id": root.get("id"),
        "spaces": spaces,
        "total_spaces": len(spaces),
        "occupied_spaces": sum(s["status"] == "occupied" for s in spaces),
        "empty_spaces": sum(s["status"] == "empty" for s in spaces),
        "unknown_spaces": sum(s["status"] == "unknown" for s in spaces),
    }


def evaluate_pklot_predictions(predictions, annotation):
    """Compare {space_id: status} predictions against parsed PKLot labels."""
    if not isinstance(predictions, dict):
        raise ValueError("predictions must be a dictionary keyed by space id")

    ground_truth = {
        space["id"]: space["status"]
        for space in annotation["spaces"]
        if space["status"] in {"occupied", "empty"}
    }
    if not ground_truth:
        raise ValueError("Annotation contains no known occupancy labels")

    evaluated_ids = sorted(set(predictions) & set(ground_truth))
    if not evaluated_ids:
        raise ValueError("No prediction IDs match the annotated parking spaces")

    tp = tn = fp = fn = 0
    for space_id in evaluated_ids:
        predicted = predictions[space_id]
        actual = ground_truth[space_id]
        if predicted not in {"occupied", "empty"}:
            raise ValueError(f"Invalid prediction for space {space_id}: {predicted}")
        if predicted == "occupied" and actual == "occupied":
            tp += 1
        elif predicted == "empty" and actual == "empty":
            tn += 1
        elif predicted == "occupied" and actual == "empty":
            fp += 1
        else:
            fn += 1

    total = len(evaluated_ids)
    return {
        "evaluated_spaces": total,
        "matched_predictions": total,
        "unmatched_predictions": len(set(predictions) - set(ground_truth)),
        "unpredicted_labeled_spaces": len(set(ground_truth) - set(predictions)),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": (tp + tn) / total,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "overall_error_rate": (fp + fn) / total,
    }
