
import pytest
import torch
from torch import nn

from crop_disease.models import (
    ConvBlock,
    LeafCNN,
    build_model,
    count_parameters,
    get_model_summary,
)


@pytest.fixture
def model():
    return build_model(
        num_classes=4,
        channels=(16, 32, 64),
        dropout=0.3,
    )


def test_build_model_returns_leaf_cnn():
    result = build_model(num_classes=4)

    assert isinstance(result, LeafCNN)


def test_model_has_correct_number_of_classes(model):
    assert model.num_classes == 4


def test_model_has_expected_default_input_channels():
    result = build_model(num_classes=4)

    assert result.input_channels == 3


def test_model_has_configurable_channels():
    result = build_model(
        num_classes=5,
        channels=(16, 32),
    )

    assert result.channels == (16, 32)


def test_model_accepts_custom_input_channels():
    result = build_model(
        num_classes=3,
        input_channels=1,
        channels=(8, 16),
    )

    assert result.input_channels == 1


def test_model_forward_pass_returns_correct_shape(model):
    images = torch.randn(4, 3, 224, 224)

    output = model(images)

    assert output.shape == (4, 4)


def test_model_forward_pass_supports_different_batch_sizes(model):
    for batch_size in (1, 2, 8):
        images = torch.randn(batch_size, 3, 64, 64)
        output = model(images)

        assert output.shape == (batch_size, 4)


def test_model_forward_pass_supports_different_image_sizes(model):
    for image_size in (64, 128, 224):
        images = torch.randn(2, 3, image_size, image_size)
        output = model(images)

        assert output.shape == (2, 4)


def test_model_output_contains_raw_logits(model):
    model.eval()
    images = torch.randn(2, 3, 64, 64)

    output = model(images)

    assert output.shape == (2, 4)
    assert torch.isfinite(output).all()


def test_model_accepts_single_channel_input():
    model = build_model(
        num_classes=3,
        input_channels=1,
        channels=(8, 16),
    )

    images = torch.randn(2, 1, 64, 64)
    output = model(images)

    assert output.shape == (2, 3)


def test_model_rejects_wrong_input_channel_count(model):
    images = torch.randn(2, 1, 64, 64)

    with pytest.raises(ValueError):
        model(images)


def test_model_rejects_wrong_input_dimensions(model):
    images = torch.randn(3, 64, 64)

    with pytest.raises(ValueError):
        model(images)


def test_model_rejects_empty_batch(model):
    images = torch.randn(0, 3, 64, 64)

    with pytest.raises(ValueError):
        model(images)


def test_model_rejects_too_small_images(model):
    images = torch.randn(2, 3, 4, 4)

    with pytest.raises(ValueError):
        model(images)


def test_model_rejects_non_tensor_input(model):
    with pytest.raises(TypeError):
        model([[1, 2, 3]])


@pytest.mark.parametrize("num_classes", [0, 1, -1])
def test_model_rejects_invalid_class_count(num_classes):
    with pytest.raises(ValueError):
        build_model(num_classes=num_classes)


def test_model_rejects_boolean_class_count():
    with pytest.raises(ValueError):
        build_model(num_classes=True)


@pytest.mark.parametrize("dropout", [-0.1, 1.0, 1.5])
def test_model_rejects_invalid_dropout(dropout):
    with pytest.raises(ValueError):
        build_model(num_classes=3, dropout=dropout)


def test_model_rejects_non_numeric_dropout():
    with pytest.raises(ValueError):
        build_model(num_classes=3, dropout="0.3")


@pytest.mark.parametrize(
    "channels",
    [
        (),
        (0, 16),
        (16, -1),
        (16, True),
        (16, 32.5),
    ],
)
def test_model_rejects_invalid_channel_configuration(channels):
    with pytest.raises(ValueError):
        build_model(num_classes=3, channels=channels)


def test_conv_block_returns_expected_shape():
    block = ConvBlock(3, 16)
    images = torch.randn(2, 3, 64, 64)

    output = block(images)

    assert output.shape == (2, 16, 64, 64)


def test_conv_block_rejects_invalid_channels():
    with pytest.raises(ValueError):
        ConvBlock(0, 16)


def test_model_supports_backward_pass(model):
    images = torch.randn(2, 3, 64, 64)
    targets = torch.tensor([0, 2])

    criterion = nn.CrossEntropyLoss()
    output = model(images)
    loss = criterion(output, targets)

    loss.backward()

    assert loss.item() > 0
    assert model.classifier[-1].weight.grad is not None


def test_model_parameters_are_trainable_by_default(model):
    parameters = list(model.parameters())

    assert parameters
    assert all(parameter.requires_grad for parameter in parameters)


def test_dropout_is_active_during_training():
    model = build_model(
        num_classes=3,
        channels=(8, 16),
        dropout=0.8,
    )
    model.train()

    images = torch.randn(4, 3, 64, 64)

    first = model(images)
    second = model(images)

    assert not torch.equal(first, second)


def test_dropout_is_disabled_during_evaluation():
    model = build_model(
        num_classes=3,
        channels=(8, 16),
        dropout=0.8,
    )
    model.eval()

    images = torch.randn(4, 3, 64, 64)

    first = model(images)
    second = model(images)

    assert torch.equal(first, second)


def test_count_parameters_returns_positive_integer(model):
    result = count_parameters(model)

    assert isinstance(result, int)
    assert result > 0


def test_trainable_parameter_count_matches_total_by_default(model):
    total = count_parameters(model)
    trainable = count_parameters(model, trainable_only=True)

    assert total == trainable


def test_count_parameters_rejects_non_model():
    with pytest.raises(TypeError):
        count_parameters("not a model")


def test_model_summary_contains_architecture_metadata(model):
    summary = get_model_summary(model)

    assert summary["num_classes"] == 4
    assert summary["input_channels"] == 3
    assert summary["channels"] == [16, 32, 64]
    assert summary["dropout"] == 0.3


def test_model_summary_parameter_counts_are_consistent(model):
    summary = get_model_summary(model)

    assert summary["total_parameters"] == count_parameters(model)
    assert summary["trainable_parameters"] == count_parameters(
        model,
        trainable_only=True,
    )


def test_model_summary_rejects_other_model_types():
    with pytest.raises(TypeError):
        get_model_summary(nn.Linear(4, 2))


def test_model_state_dict_can_be_saved_and_loaded(model, tmp_path):
    model.eval()
    images = torch.randn(2, 3, 64, 64)

    expected = model(images)

    checkpoint = tmp_path / "leaf_cnn.pth"
    torch.save(model.state_dict(), checkpoint)

    restored = build_model(
        num_classes=4,
        channels=(16, 32, 64),
        dropout=0.3,
    )
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    restored.eval()

    actual = restored(images)

    assert torch.allclose(expected, actual)
