import pytest
import torch

from medical_screening.models import MedicalCNN, build_cnn
from medical_screening.transfer_learning import (
    build_resnet,
    unfreeze_last_resnet_block,
    count_trainable_parameters,
)


def test_cnn_output_shape():
    model = build_cnn(num_classes=3)
    output = model(torch.randn(2, 3, 224, 224))

    assert output.shape == (2, 3)


def test_cnn_requires_two_classes():
    with pytest.raises(ValueError):
        MedicalCNN(num_classes=1)


def test_cnn_invalid_dropout():
    with pytest.raises(ValueError):
        MedicalCNN(num_classes=2, dropout=1.0)


@pytest.mark.parametrize("backbone", ["resnet18", "resnet50"])
def test_resnet_output_shape(backbone):
    model = build_resnet(
        num_classes=3,
        backbone=backbone,
    )

    model.eval()

    with torch.no_grad():
        output = model(torch.randn(1, 3, 64, 64))

    assert output.shape == (1, 3)


def test_resnet_invalid_backbone():
    with pytest.raises(ValueError):
        build_resnet(3, backbone="invalid")


def test_resnet_requires_two_classes():
    with pytest.raises(ValueError):
        build_resnet(1)


def test_frozen_resnet_parameters():
    model = build_resnet(
        num_classes=3,
        freeze_backbone=True,
    )

    assert all(
        not parameter.requires_grad
        for parameter in model.layer1.parameters()
    )

    assert all(
        parameter.requires_grad
        for parameter in model.fc.parameters()
    )


def test_unfreeze_last_resnet_block():
    model = build_resnet(
        num_classes=3,
        freeze_backbone=True,
    )

    unfreeze_last_resnet_block(model)

    assert all(
        parameter.requires_grad
        for parameter in model.layer4.parameters()
    )


def test_count_trainable_parameters():
    model = build_resnet(
        num_classes=3,
        freeze_backbone=True,
    )

    count = count_trainable_parameters(model)

    assert count > 0
    assert count < sum(
        parameter.numel()
        for parameter in model.parameters()
    )