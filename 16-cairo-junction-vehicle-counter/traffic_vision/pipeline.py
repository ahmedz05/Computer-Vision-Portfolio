
from pathlib import Path
import json

import cv2


VEHICLE_COLORS = {
    "car": (40, 200, 40),
    "motorcycle": (255, 180, 0),
    "bus": (0, 140, 255),
    "truck": (255, 80, 180),
}


def annotate_frame(frame, detections, tracks, line_counter):
    output = frame.copy()
    height, width = output.shape[:2]

    line = line_counter._line_coordinate(output.shape)

    if line_counter.orientation == "horizontal":
        cv2.line(output, (0, line), (width, line), (0, 255, 255), 2)
    else:
        cv2.line(output, (line, 0), (line, height), (0, 255, 255), 2)

    for track in tracks:
        x, y, box_width, box_height = track.bbox
        color = VEHICLE_COLORS.get(track.class_name, (255, 255, 255))

        cv2.rectangle(
            output,
            (x, y),
            (x + box_width, y + box_height),
            color,
            2,
        )

        cv2.putText(
            output,
            f"ID {track.track_id} {track.class_name}",
            (x, max(18, y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    cv2.putText(
        output,
        f"Total: {line_counter.total}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    return output


def process_video(
    video_path,
    output_path,
    detector,
    tracker,
    counter,
    sample_every=1,
    display=False,
):
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if sample_every < 1:
        raise ValueError("sample_every must be at least 1")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video has invalid dimensions")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / sample_every,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()

            if not ok:
                break

            if frame_index % sample_every == 0:
                detections = detector.detect(frame)
                tracks = tracker.update(detections)

                counter.update(tracks, frame.shape)

                annotated = annotate_frame(
                    frame, detections, tracks, counter
                )

                writer.write(annotated)

                if display:
                    cv2.imshow("Cairo Junction Traffic Analysis", annotated)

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
        "frames_processed": (frame_index + sample_every - 1) // sample_every,
        "vehicle_counts": dict(counter.counts),
        "direction_counts": dict(counter.directions),
        "total_vehicles": counter.total,
    }

    report_path = output_path.with_suffix(".json")

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return report
