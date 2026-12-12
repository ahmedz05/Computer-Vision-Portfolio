
import argparse

from traffic_vision.detector import YOLODetector
from traffic_vision.tracker import CentroidTracker
from traffic_vision.counter import LineCounter
from traffic_vision.pipeline import process_video


def main():
    parser = argparse.ArgumentParser(
        description="Analyze a junction video for vehicle counts."
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--output",
        default="outputs/annotated_traffic.mp4",
    )
    parser.add_argument(
        "--line",
        choices=["horizontal", "vertical"],
        default="horizontal",
    )
    parser.add_argument("--position", type=float, default=0.5)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--display", action="store_true")

    args = parser.parse_args()

    detector = YOLODetector(
        args.model,
        confidence_threshold=args.confidence,
    )

    tracker = CentroidTracker()

    counter = LineCounter(
        orientation=args.line,
        position=args.position,
    )

    report = process_video(
        args.video,
        args.output,
        detector,
        tracker,
        counter,
        sample_every=args.sample_every,
        display=args.display,
    )

    print(report)


if __name__ == "__main__":
    main()
