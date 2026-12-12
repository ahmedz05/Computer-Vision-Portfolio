from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


COCO_VEHICLES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_name: str


class YOLODetector:
    """OpenCV DNN detector for YOLOv8-style ONNX exports."""

    def __init__(
        self,
        model_path,
        input_size=640,
        confidence_threshold=0.35,
        nms_threshold=0.45,
        class_map=None,
    ):
        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {self.model_path}"
            )

        if input_size <= 0:
            raise ValueError("input_size must be positive")

        self.input_size = int(input_size)
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)
        self.class_map = dict(class_map or COCO_VEHICLES)

        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))

    def detect(self, frame):
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError("frame must be a BGR image")

        height, width = frame.shape[:2]

        # YOLOv8 exports are commonly trained with letterboxed square input.
        # Resize without changing aspect ratio, then pad to the model canvas.
        scale = min(
            self.input_size / width,
            self.input_size / height,
        )
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))

        resized = cv2.resize(
            frame,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )

        pad_x = (self.input_size - resized_width) // 2
        pad_y = (self.input_size - resized_height) // 2

        canvas = np.full(
            (self.input_size, self.input_size, 3),
            114,
            dtype=np.uint8,
        )
        canvas[
            pad_y:pad_y + resized_height,
            pad_x:pad_x + resized_width,
        ] = resized

        scale_x = resized_width / width
        scale_y = resized_height / height

        blob = cv2.dnn.blobFromImage(
            canvas,
            1 / 255.0,
            (self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)
        predictions = np.asarray(self.net.forward())

        if predictions.ndim == 3:
            predictions = predictions[0]

        if predictions.ndim != 2:
            raise ValueError(
                f"Unexpected YOLO output shape: {predictions.shape}"
            )

        # YOLOv8 commonly returns [classes + 4, candidates].
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T

        boxes = []
        scores = []
        class_ids = []

        for row in predictions:
            if row.size < 5:
                continue

            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])

            if (
                class_id not in self.class_map
                or score < self.confidence_threshold
            ):
                continue

            center_x, center_y, box_width, box_height = map(
                float, row[:4]
            )

            x1 = int(round(
                (center_x - box_width / 2 - pad_x) / scale_x
            ))
            y1 = int(round(
                (center_y - box_height / 2 - pad_y) / scale_y
            ))
            x2 = int(round(
                (center_x + box_width / 2 - pad_x) / scale_x
            ))
            y2 = int(round(
                (center_y + box_height / 2 - pad_y) / scale_y
            ))

            x1 = max(0, min(width, x1))
            y1 = max(0, min(height, y1))
            x2 = max(0, min(width, x2))
            y2 = max(0, min(height, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
            class_ids.append(class_id)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            self.confidence_threshold,
            self.nms_threshold,
        )

        if len(indices) == 0:
            return []

        return [
            Detection(
                tuple(map(int, boxes[int(index)])),
                scores[int(index)],
                self.class_map[class_ids[int(index)]],
            )
            for index in np.asarray(indices).reshape(-1)
        ]
