
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.exhibit_database import ExhibitDatabase
from src.exhibit_recognition import process_query, save_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AR Museum and Campus Exhibit Recognition Demo"
    )

    parser.add_argument("--reference", required=True, help="Reference exhibit image")
    parser.add_argument("--query", required=True, help="Image to recognize")
    parser.add_argument("--id", default="exhibit-001")
    parser.add_argument("--name", required=True)
    parser.add_argument("--description", default="Museum or campus exhibit")
    parser.add_argument("--location", default="Unknown location")
    parser.add_argument("--output", default="outputs/recognized_exhibit.jpg")
    parser.add_argument("--report", default="outputs/recognition_report.json")
    parser.add_argument("--catalog", default="outputs/exhibits.json")

    args = parser.parse_args()

    reference = cv2.imread(args.reference, cv2.IMREAD_COLOR)
    query = cv2.imread(args.query, cv2.IMREAD_COLOR)

    if reference is None:
        raise FileNotFoundError(f"Cannot read reference image: {args.reference}")

    if query is None:
        raise FileNotFoundError(f"Cannot read query image: {args.query}")

    metadata = {
        "id": args.id,
        "name": args.name,
        "description": args.description,
        "location": args.location,
    }

    database = ExhibitDatabase()
    database.add(reference, metadata)

    annotated, report = process_query(
        query,
        [database.get(args.id)],
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), annotated):
        raise IOError(f"Could not save output image: {output_path}")

    save_report(report, args.report)
    database.save(args.catalog)

    print("\n--- EXHIBIT RECOGNITION RESULT ---")
    print(f"Recognized: {report['recognized']}")
    print(f"Exhibit: {report['exhibit']}")
    print(f"Good matches: {report['good_matches']}")
    print(f"Inliers: {report['inliers']}")
    print(f"Inlier ratio: {report['inlier_ratio']:.3f}")
    print(f"Annotated image: {output_path}")
    print(f"JSON report: {args.report}")
    print(f"Exhibit catalog: {args.catalog}")


if __name__ == "__main__":
    main()
