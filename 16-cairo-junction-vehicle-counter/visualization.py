
import cv2


def draw_detection(frame, detection):
    output = frame.copy()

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
        f"{detection.class_name} {detection.confidence:.2f}",
        (x, max(18, y - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        2,
    )

    return output
