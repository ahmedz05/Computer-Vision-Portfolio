"""Evaluate a person detector against HAJJv2 frame-level count annotations."""
import argparse
import json
from pathlib import Path

from crowd_vision.detector import PersonDetector
from crowd_vision.hajjv2 import evaluate_annotations, load_annotations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate person-count predictions on HAJJv2 annotations."
    )
    parser.add_argument("--annotations", required=True, help="train_counts.csv or test_counts.csv")
    parser.add_argument("--video-dir", required=True, help="Directory containing <video_id>.mp4")
    parser.add_argument("--model", required=True, help="Compatible YOLOv8 COCO ONNX model")
    parser.add_argument("--output", default="outputs/hajjv2_evaluation.json")
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()

    annotations = load_annotations(args.annotations)
    detector = PersonDetector(args.model, confidence_threshold=args.confidence)
    report = evaluate_annotations(annotations, args.video_dir, detector)
    report.update({
        "dataset": "HAJJv2-CrowdCount",
        "annotations_file": str(args.annotations),
        "video_directory": str(args.video_dir),
        "model": str(args.model),
    })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
