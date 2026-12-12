
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class PersonDetection:
    bbox: tuple[int, int, int, int]
    confidence: float


class PersonDetector:
    """Person detector for YOLOv8-style COCO ONNX models."""

    def __init__(
        self,
        model_path,
        input_size=640,
        confidence_threshold=0.35,
        nms_threshold=0.45,
    ):
        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        if input_size <= 0:
            raise ValueError("input_size must be positive")

        self.input_size = int(input_size)
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)

        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))

    def detect(self, frame):
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError("frame must be a BGR image")

        height, width = frame.shape[:2]

        scale = min(
            self.input_size / width,
            self.input_size / height,
        )

        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))

        resized = cv2.resize(
            frame,
            (resized_width, resized_height),
        )

        canvas = np.full(
            (self.input_size, self.input_size, 3),
            114,
            dtype=np.uint8,
        )

        pad_x = (self.input_size - resized_width) // 2
        pad_y = (self.input_size - resized_height) // 2

        canvas[
            pad_y:pad_y + resized_height,
            pad_x:pad_x + resized_width,
        ] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            1 / 255.0,
            (self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)
        output = np.asarray(self.net.forward())

        if output.ndim == 3:
            output = output[0]

        if output.ndim != 2:
            raise ValueError(
                f"Unexpected model output shape: {output.shape}"
            )

        # Typical YOLOv8 COCO output: (84, candidates).
        if output.shape[0] < output.shape[1]:
            output = output.T

        boxes = []
        scores = []

        for row in output:
            if row.size < 5:
                continue

            # COCO class 0 is person. YOLOv8 has no objectness field.
            confidence = float(row[4])

            if confidence < self.confidence_threshold:
                continue

            center_x, center_y, box_width, box_height = map(
                float, row[:4]
            )

            x1 = int(round(
                (center_x - box_width / 2 - pad_x) / scale
            ))
            y1 = int(round(
                (center_y - box_height / 2 - pad_y) / scale
            ))
            x2 = int(round(
                (center_x + box_width / 2 - pad_x) / scale
            ))
            y2 = int(round(
                (center_y + box_height / 2 - pad_y) / scale
            ))

            x1 = max(0, min(width, x1))
            y1 = max(0, min(height, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([
                x1, y1, x2 - x1, y2 - y1
            ])
            scores.append(confidence)

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            self.confidence_threshold,
            self.nms_threshold,
        )

        if len(indices) == 0:
            return []

        return [
            PersonDetection(
                bbox=tuple(map(int, boxes[int(index)])),
                confidence=scores[int(index)],
            )
            for index in np.asarray(indices).reshape(-1)
        ]
