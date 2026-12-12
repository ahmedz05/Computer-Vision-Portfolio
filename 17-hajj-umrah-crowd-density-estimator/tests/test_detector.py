
import pytest

from crowd_vision.detector import PersonDetector


def test_missing_model_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        PersonDetector(tmp_path / "missing.onnx")


def test_invalid_input_size_raises_error(tmp_path):
    model = tmp_path / "dummy.onnx"
    model.write_bytes(b"")

    with pytest.raises(ValueError):
        PersonDetector(model, input_size=0)
