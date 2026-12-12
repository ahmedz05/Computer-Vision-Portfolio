
import cv2
import numpy as np


def annotate_frame(frame, detections, analysis, congestion):
    output = frame.copy()

    for detection in detections:
        x, y, width, height = detection.bbox

        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            output,
            f"Person {detection.confidence:.2f}",
            (x, max(18, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
        )

    cv2.putText(
        output,
        f"People: {analysis['total_people']}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        output,
        f"Congestion: {congestion.upper()}",
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    return output


def overlay_heatmap(frame, heatmap, alpha=0.4):
    if frame.shape != heatmap.shape:
        raise ValueError("Frame and heatmap dimensions must match")

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")

    return cv2.addWeighted(
        frame,
        1 - alpha,
        heatmap,
        alpha,
        0,
    )
