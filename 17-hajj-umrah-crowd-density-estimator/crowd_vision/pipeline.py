
from pathlib import Path
import json

import cv2

from .visualization import annotate_frame, overlay_heatmap


# Starting heuristic only. Calibrate this against labelled footage.
DEFAULT_CELL_CAPACITY = 20


def process_video(
    video_path,
    output_path,
    detector,
    analyzer,
    sample_every=1,
    display=False,
    heatmap_output=True,
    cell_capacity=DEFAULT_CELL_CAPACITY,
):
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if sample_every < 1:
        raise ValueError("sample_every must be at least 1")

    if cell_capacity <= 0:
        raise ValueError("cell_capacity must be positive")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(
            f"Could not open video: {video_path}"
        )

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video has invalid dimensions")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / sample_every,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not create output video: {output_path}"
        )

    frame_index = 0
    processed_frames = 0
    people_per_frame = []
    congestion_counts = {
        "low": 0,
        "moderate": 0,
        "high": 0,
        "critical": 0,
    }

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame_index % sample_every == 0:
                detections = detector.detect(frame)

                analysis = analyzer.analyze(
                    detections,
                    frame.shape,
                )

                busiest_count = int(
                    analysis["grid_counts"].max()
                )

                occupancy_ratio = min(
                    1.0,
                    busiest_count / cell_capacity,
                )

                congestion = analyzer.classify_congestion(
                    occupancy_ratio
                )

                annotated = annotate_frame(
                    frame,
                    detections,
                    analysis,
                    congestion,
                )

                if heatmap_output:
                    heatmap = analyzer.create_heatmap(
                        analysis,
                        frame.shape,
                    )

                    annotated = overlay_heatmap(
                        annotated,
                        heatmap,
                        alpha=0.25,
                    )

                writer.write(annotated)

                people_per_frame.append(
                    analysis["total_people"]
                )

                congestion_counts[congestion] += 1
                processed_frames += 1

                if display:
                    cv2.imshow(
                        "Hajj / Umrah Crowd Analysis",
                        annotated,
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            frame_index += 1

    finally:
        capture.release()
        writer.release()

        if display:
            cv2.destroyAllWindows()

    report = {
        "video": str(video_path),
        "frames_read": frame_index,
        "frames_processed": processed_frames,
        "average_detected_people_per_frame": (
            sum(people_per_frame) / len(people_per_frame)
            if people_per_frame else 0
        ),
        "maximum_detected_people_in_frame": (
            max(people_per_frame)
            if people_per_frame else 0
        ),
        "congestion_frame_counts": congestion_counts,
        "cell_capacity_heuristic": cell_capacity,
        "note": (
            "Congestion levels are heuristic image-grid estimates, "
            "not calibrated people-per-square-metre measurements."
        ),
    }

    report_path = output_path.with_suffix(".json")

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report
