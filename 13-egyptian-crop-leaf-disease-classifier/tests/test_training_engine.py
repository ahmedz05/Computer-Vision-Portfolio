
import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from crop_disease.training_engine import (
    TrainingConfig,
    select_device,
    train_model,
)


@pytest.fixture
def sample_data():
    torch.manual_seed(42)

    images = torch.randn(12, 1, 4, 4)
    labels = (images.mean(dim=(1, 2, 3)) > 0).long()

    dataset = TensorDataset(images, labels)

    return {
        "train": DataLoader(dataset, batch_size=4, shuffle=True),
        "validation": DataLoader(dataset, batch_size=4),
        "test": DataLoader(dataset, batch_size=4),
    }


@pytest.fixture
def sample_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(16, 2),
    )


@pytest.fixture
def class_mapping():
    return {
        "healthy": 0,
        "diseased": 1,
    }


def test_default_training_config():
    config = TrainingConfig()

    assert config.epochs == 20
    assert config.learning_rate == 1e-3
    assert config.patience == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"epochs": -1},
        {"epochs": True},
        {"patience": 0},
        {"patience": -1},
        {"patience": True},
        {"learning_rate": 0},
        {"learning_rate": -0.1},
        {"learning_rate": float("inf")},
        {"weight_decay": -1},
        {"min_delta": -1},
        {"gradient_clip_norm": 0},
    ],
)
def test_invalid_training_config(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_select_device_defaults_to_available_device():
    device = select_device()

    expected = "cuda" if torch.cuda.is_available() else "cpu"

    assert device.type == expected


def test_select_cpu_device():
    assert select_device("cpu").type == "cpu"


def test_reject_unsupported_device():
    with pytest.raises(ValueError):
        select_device("mps")


def test_reject_unavailable_cuda():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            select_device("cuda")


def test_successful_training(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    config = TrainingConfig(
        epochs=3,
        learning_rate=0.01,
        patience=None,
    )

    result = train_model(
        model=sample_model,
        dataloaders=sample_data,
        class_to_idx=class_mapping,
        output_dir=tmp_path,
        config=config,
        device="cpu",
    )

    assert len(result["history"]) == 3
    assert result["best_epoch"] in range(1, 4)
    assert result["device"].type == "cpu"
    assert result["best_validation_loss"] >= 0
    assert result["checkpoint_path"].is_file()
    assert result["history_path"].is_file()


def test_training_history_contains_expected_metrics(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=2, patience=None),
        device="cpu",
    )

    for epoch in result["history"]:
        assert {
            "epoch",
            "train_loss",
            "train_accuracy",
            "validation_loss",
            "validation_accuracy",
            "learning_rate",
        }.issubset(epoch)

        assert 0 <= epoch["train_accuracy"] <= 1
        assert 0 <= epoch["validation_accuracy"] <= 1


def test_checkpoint_contains_expected_metadata(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=2, patience=None),
        device="cpu",
    )

    checkpoint = torch.load(
        result["checkpoint_path"],
        map_location="cpu",
        weights_only=True,
    )

    assert "model_state_dict" in checkpoint
    assert checkpoint["class_to_idx"] == class_mapping
    assert checkpoint["epoch"] == result["best_epoch"]
    assert checkpoint["best_validation_loss"] == result[
        "best_validation_loss"
    ]


def test_history_json_is_valid(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=2, patience=None),
        device="cpu",
    )

    with result["history_path"].open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["epochs_completed"] == 2
    assert report["class_to_idx"] == class_mapping
    assert report["checkpoint"] == "best_model.pt"


def test_training_restores_best_model(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=3, patience=None),
        device="cpu",
    )

    checkpoint = torch.load(
        result["checkpoint_path"],
        map_location="cpu",
        weights_only=True,
    )

    for name, parameter in result["model"].state_dict().items():
        assert torch.equal(
            parameter.cpu(),
            checkpoint["model_state_dict"][name],
        )


def test_early_stopping(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    config = TrainingConfig(
        epochs=10,
        patience=1,
        min_delta=1e9,
    )

    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        config,
        device="cpu",
    )

    assert result["stopped_early"] is True
    assert result["history"][-1]["epoch"] == 2


def test_patience_none_disables_early_stopping(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=3, patience=None),
        device="cpu",
    )

    assert result["stopped_early"] is False
    assert len(result["history"]) == 3


def test_custom_optimizer_is_supported(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    optimizer = torch.optim.SGD(
        sample_model.parameters(),
        lr=0.01,
    )

    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=1),
        device="cpu",
        optimizer=optimizer,
    )

    assert len(result["history"]) == 1


def test_custom_scheduler_is_supported(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    optimizer = torch.optim.Adam(
        sample_model.parameters(),
        lr=0.01,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=1,
    )

    result = train_model(
        sample_model,
        sample_data,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=2, patience=None),
        device="cpu",
        optimizer=optimizer,
        scheduler=scheduler,
    )

    assert len(result["history"]) == 2


def test_invalid_model():
    with pytest.raises(TypeError):
        train_model(
            model="not a model",
            dataloaders={},
            class_to_idx={"a": 0, "b": 1},
            output_dir="unused",
        )


def test_missing_training_loader(
    sample_model,
    class_mapping,
    tmp_path,
):
    with pytest.raises(ValueError):
        train_model(
            sample_model,
            {},
            class_mapping,
            tmp_path,
        )


def test_empty_training_loader(
    sample_model,
    class_mapping,
    tmp_path,
):
    empty_dataset = TensorDataset(
        torch.empty(0, 1, 4, 4),
        torch.empty(0, dtype=torch.long),
    )

    loaders = {
        "train": DataLoader(empty_dataset, batch_size=4),
        "validation": DataLoader(empty_dataset, batch_size=4),
    }

    with pytest.raises(ValueError):
        train_model(
            sample_model,
            loaders,
            class_mapping,
            tmp_path,
        )


@pytest.mark.parametrize(
    "mapping",
    [
        {},
        {"healthy": 0},
        {"healthy": 0, "diseased": 2},
        {"healthy": 0, "diseased": True},
        {"": 0, "diseased": 1},
    ],
)
def test_invalid_class_mapping(
    sample_model,
    sample_data,
    mapping,
    tmp_path,
):
    with pytest.raises(ValueError):
        train_model(
            sample_model,
            sample_data,
            mapping,
            tmp_path,
        )


def test_model_without_trainable_parameters(
    sample_data,
    class_mapping,
    tmp_path,
):
    model = nn.Linear(16, 2)

    for parameter in model.parameters():
        parameter.requires_grad = False

    with pytest.raises(ValueError):
        train_model(
            model,
            sample_data,
            class_mapping,
            tmp_path,
        )


def test_training_does_not_require_test_loader(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    loaders = {
        "train": sample_data["train"],
        "validation": sample_data["validation"],
    }

    result = train_model(
        sample_model,
        loaders,
        class_mapping,
        tmp_path,
        TrainingConfig(epochs=1),
        device="cpu",
    )

    assert len(result["history"]) == 1
