
import pytest
import torch
from torch import nn

from crop_disease.transfer_learning import (
    SUPPORTED_ARCHITECTURES,
    build_resnet_model,
    configure_trainable_layers,
    count_parameters,
    get_transfer_model_summary,
)


@pytest.fixture
def resnet18():
    return build_resnet_model(
        num_classes=5,
        architecture="resnet18",
        pretrained=False,
    )


@pytest.mark.parametrize("architecture", SUPPORTED_ARCHITECTURES)
def test_builds_supported_architectures(architecture):
    model = build_resnet_model(
        num_classes=4,
        architecture=architecture,
        pretrained=False,
    )

    assert isinstance(model, nn.Module)
    assert isinstance(model.fc, nn.Linear)
    assert model.fc.out_features == 4


def test_default_architecture_is_resnet18():
    model = build_resnet_model(
        num_classes=3,
        pretrained=False,
    )

    assert model.leaf_model_config["architecture"] == "resnet18"


def test_replaces_classifier_with_requested_class_count():
    model = build_resnet_model(
        num_classes=7,
        pretrained=False,
    )

    assert model.fc.out_features == 7


def test_resnet18_forward_pass():
    model = build_resnet_model(
        num_classes=5,
        architecture="resnet18",
        pretrained=False,
    )
    model.eval()

    with torch.no_grad():
        output = model(torch.randn(2, 3, 64, 64))

    assert output.shape == (2, 5)
    assert torch.isfinite(output).all()


def test_resnet50_forward_pass():
    model = build_resnet_model(
        num_classes=3,
        architecture="resnet50",
        pretrained=False,
    )
    model.eval()

    with torch.no_grad():
        output = model(torch.randn(1, 3, 64, 64))

    assert output.shape == (1, 3)
    assert torch.isfinite(output).all()


def test_model_returns_logits_not_probabilities(resnet18):
    resnet18.eval()

    with torch.no_grad():
        output = resnet18(torch.randn(2, 3, 64, 64))

    assert output.shape == (2, 5)
    assert not torch.allclose(
        output.sum(dim=1),
        torch.ones(2),
    )


@pytest.mark.parametrize("num_classes", [0, 1, -1])
def test_rejects_invalid_class_counts(num_classes):
    with pytest.raises(ValueError):
        build_resnet_model(
            num_classes=num_classes,
            pretrained=False,
        )


@pytest.mark.parametrize("architecture", ["resnet34", "vgg16", "", None])
def test_rejects_unsupported_architectures(architecture):
    with pytest.raises((ValueError, TypeError)):
        build_resnet_model(
            num_classes=3,
            architecture=architecture,
            pretrained=False,
        )


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_rejects_non_boolean_pretrained(value):
    with pytest.raises(TypeError):
        build_resnet_model(
            num_classes=3,
            pretrained=value,
        )


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_rejects_non_boolean_freeze_backbone(value):
    with pytest.raises(TypeError):
        build_resnet_model(
            num_classes=3,
            pretrained=False,
            freeze_backbone=value,
        )


def test_freeze_backbone_keeps_classifier_trainable():
    model = build_resnet_model(
        num_classes=4,
        pretrained=False,
        freeze_backbone=True,
    )

    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if not name.startswith("fc.")
    )
    assert all(
        parameter.requires_grad
        for parameter in model.fc.parameters()
    )


def test_unfreezes_selected_layer():
    model = build_resnet_model(
        num_classes=4,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=("layer4",),
    )

    assert any(
        parameter.requires_grad
        for parameter in model.layer4.parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in model.layer3.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.fc.parameters()
    )


def test_can_unfreeze_multiple_layers():
    model = build_resnet_model(
        num_classes=4,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=("layer3", "layer4"),
    )

    assert all(
        parameter.requires_grad
        for parameter in model.layer3.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in model.layer4.parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in model.layer2.parameters()
    )


def test_all_parameters_trainable_when_backbone_not_frozen(resnet18):
    assert all(
        parameter.requires_grad
        for parameter in resnet18.parameters()
    )


def test_rejects_unfreeze_layers_without_freezing():
    with pytest.raises(ValueError):
        build_resnet_model(
            num_classes=3,
            pretrained=False,
            freeze_backbone=False,
            unfreeze_layers=("layer4",),
        )


@pytest.mark.parametrize(
    "layers",
    [
        ("layer5",),
        ("fc",),
        ("layer1", "layer1"),
        ("unknown",),
        ("layer2", 4),
        "layer4",
        None,
    ],
)
def test_rejects_invalid_unfreeze_layers(layers):
    with pytest.raises(ValueError):
        build_resnet_model(
            num_classes=3,
            pretrained=False,
            freeze_backbone=True,
            unfreeze_layers=layers,
        )


def test_configure_trainable_layers_freezes_and_unfreezes(resnet18):
    returned = configure_trainable_layers(
        resnet18,
        ("layer4",),
    )

    assert returned is resnet18
    assert all(
        not parameter.requires_grad
        for parameter in resnet18.layer3.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in resnet18.layer4.parameters()
    )
    assert all(
        parameter.requires_grad
        for parameter in resnet18.fc.parameters()
    )


def test_configure_trainable_layers_rejects_non_module():
    with pytest.raises(TypeError):
        configure_trainable_layers("not a model", ("layer4",))


def test_configure_trainable_layers_requires_fc():
    with pytest.raises(ValueError):
        configure_trainable_layers(nn.Sequential(nn.Linear(4, 2)), ())


def test_parameter_count_is_positive(resnet18):
    assert count_parameters(resnet18) > 0


def test_trainable_parameter_count_does_not_exceed_total(resnet18):
    total = count_parameters(resnet18)
    trainable = count_parameters(resnet18, trainable_only=True)

    assert 0 < trainable <= total


def test_frozen_model_has_fewer_trainable_parameters():
    normal_model = build_resnet_model(
        num_classes=4,
        pretrained=False,
    )
    frozen_model = build_resnet_model(
        num_classes=4,
        pretrained=False,
        freeze_backbone=True,
    )

    assert count_parameters(
        frozen_model,
        trainable_only=True,
    ) < count_parameters(
        normal_model,
        trainable_only=True,
    )


def test_model_summary_contains_expected_metadata(resnet18):
    summary = get_transfer_model_summary(resnet18)

    assert summary["architecture"] == "resnet18"
    assert summary["num_classes"] == 5
    assert summary["pretrained"] is False
    assert summary["freeze_backbone"] is False
    assert summary["classifier_output_features"] == 5
    assert summary["total_parameters"] == count_parameters(resnet18)
    assert summary["trainable_parameters"] == count_parameters(
        resnet18,
        trainable_only=True,
    )


def test_frozen_model_summary_reports_frozen_parameters():
    model = build_resnet_model(
        num_classes=3,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_layers=("layer4",),
    )

    summary = get_transfer_model_summary(model)

    assert summary["frozen_parameters"] > 0
    assert summary["trainable_parameters"] > 0
    assert (
        summary["total_parameters"]
        == summary["frozen_parameters"]
        + summary["trainable_parameters"]
    )


def test_summary_rejects_model_without_metadata():
    model = nn.Linear(4, 2)

    with pytest.raises(ValueError):
        get_transfer_model_summary(model)


def test_summary_rejects_non_module():
    with pytest.raises(TypeError):
        get_transfer_model_summary("not a model")


def test_model_supports_backward_pass(resnet18):
    resnet18.train()

    images = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([0, 2])

    criterion = nn.CrossEntropyLoss()
    output = resnet18(images)
    loss = criterion(output, labels)

    loss.backward()

    assert loss.item() > 0
    assert resnet18.fc.weight.grad is not None
    assert torch.isfinite(resnet18.fc.weight.grad).all()


def test_frozen_backbone_does_not_receive_gradients():
    model = build_resnet_model(
        num_classes=3,
        pretrained=False,
        freeze_backbone=True,
    )
    model.train()

    images = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([0, 1])

    loss = nn.CrossEntropyLoss()(model(images), labels)
    loss.backward()

    assert model.conv1.weight.grad is None
    assert model.fc.weight.grad is not None
