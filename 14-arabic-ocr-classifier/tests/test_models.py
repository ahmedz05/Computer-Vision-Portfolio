
import pytest
import torch

from crop_ocr.models import ArabicCRNN


def test_model_output_shape():
    model = ArabicCRNN(num_classes=30)
    images = torch.randn(2, 1, 64, 128)

    output = model(images)

    assert output.shape == (2, 32, 30)


def test_model_supports_backward():
    model = ArabicCRNN(num_classes=10)
    images = torch.randn(2, 1, 64, 128)

    output = model(images)
    loss = output.mean()
    loss.backward()

    assert model.classifier.weight.grad is not None


@pytest.mark.parametrize("num_classes", [0, 1])
def test_model_rejects_invalid_class_count(num_classes):
    with pytest.raises(ValueError):
        ArabicCRNN(num_classes=num_classes)


def test_model_rejects_invalid_input_shape():
    model = ArabicCRNN(num_classes=10)

    with pytest.raises(ValueError):
        model(torch.randn(1, 64, 128))


def test_model_rejects_rgb_input():
    model = ArabicCRNN(num_classes=10)

    with pytest.raises(ValueError):
        model(torch.randn(1, 3, 64, 128))


def test_output_length():
    assert ArabicCRNN.output_length(512) == 128
    assert ArabicCRNN.output_length(128) == 32
