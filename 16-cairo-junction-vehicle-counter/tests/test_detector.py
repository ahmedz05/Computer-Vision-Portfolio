import numpy as np
import pytest

from traffic_vision.detector import YOLODetector


class FakeNet:
    def __init__(self, output):
        self.output = output
        self.blob = None

    def setInput(self, blob):
        self.blob = blob

    def forward(self):
        return self.output


def test_missing_model_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        YOLODetector(tmp_path / "missing.onnx")


def test_invalid_input_size_is_reported(tmp_path, monkeypatch):
    model = tmp_path / "dummy.onnx"
    model.write_bytes(b"")
    monkeypatch.setattr(
        "traffic_vision.detector.cv2.dnn.readNetFromONNX",
        lambda _: FakeNet(np.zeros((1, 84, 100), dtype=np.float32)),
    )

    with pytest.raises(ValueError):
        YOLODetector(model, input_size=0)


def test_non_square_frame_is_letterboxed_and_boxes_are_unpadded(tmp_path, monkeypatch):
    model_path = tmp_path / "dummy.onnx"
    model_path.write_bytes(b"")

    # YOLOv8-style [batch, 4 + classes, candidates] output.
    output = np.zeros((1, 84, 100), dtype=np.float32)
    output[0, 0, 0] = 150.0
    output[0, 1, 0] = 260.0
    output[0, 2, 0] = 100.0
    output[0, 3, 0] = 100.0
    output[0, 4 + 2, 0] = 0.90

    fake_net = FakeNet(output)
    monkeypatch.setattr(
        "traffic_vision.detector.cv2.dnn.readNetFromONNX",
        lambda _: fake_net,
    )

    detector = YOLODetector(model_path, input_size=640)
    frame = np.zeros((320, 640, 3), dtype=np.uint8)

    detections = detector.detect(frame)

    assert fake_net.blob.shape == (1, 3, 640, 640)
    assert len(detections) == 1
    assert detections[0].bbox == (100, 50, 100, 100)
    assert detections[0].class_name == "car"
    assert detections[0].confidence == pytest.approx(0.90)
