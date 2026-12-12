
import argparse

from crowd_vision.detector import PersonDetector
from crowd_vision.density import CrowdDensityAnalyzer
from crowd_vision.pipeline import process_video


def main():
    parser = argparse.ArgumentParser(
        description="Estimate crowd distribution in video footage."
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True)

    parser.add_argument(
        "--output",
        default="outputs/crowd_analysis.mp4",
    )

    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--cell-capacity", type=int, default=20)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--no-heatmap", action="store_true")

    args = parser.parse_args()

    detector = PersonDetector(
        args.model,
        confidence_threshold=args.confidence,
    )

    analyzer = CrowdDensityAnalyzer(
        rows=args.rows,
        columns=args.columns,
    )

    report = process_video(
        video_path=args.video,
        output_path=args.output,
        detector=detector,
        analyzer=analyzer,
        sample_every=args.sample_every,
        display=args.display,
        heatmap_output=not args.no_heatmap,
        cell_capacity=args.cell_capacity,
    )

    print(report)


if __name__ == "__main__":
    main()
