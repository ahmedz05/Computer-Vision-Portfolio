import pytest

from traffic_vision.detector import YOLODetector


def test_missing_model_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        YOLODetector(tmp_path / "missing.onnx")


def test_invalid_input_size_is_reported(tmp_path):
    model = tmp_path / "dummy.onnx"
    model.write_bytes(b"")

    with pytest.raises(ValueError):
        YOLODetector(model, input_size=0)