import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from medical_screening.training_engine import (
    select_device,
    set_seed,
    run_epoch,
    save_checkpoint,
    train_model,
)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 8 * 8, 2),
        )

    def forward(self, x):
        return self.network(x)


def create_loader():
    images = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 0, 1])

    return DataLoader(
        TensorDataset(images, labels),
        batch_size=2,
    )


def test_select_device_auto():
    device = select_device("auto")

    assert device.type in {"cpu", "cuda"}


def test_select_cpu():
    assert select_device("cpu").type == "cpu"


def test_invalid_device():
    with pytest.raises((RuntimeError, ValueError)):
        select_device("invalid-device")


def test_set_seed():
    set_seed(123)
    first = torch.rand(3)

    set_seed(123)
    second = torch.rand(3)

    assert torch.equal(first, second)


def test_negative_seed_rejected():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_run_training_epoch():
    model = TinyClassifier()
    loader = create_loader()
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()

    result = run_epoch(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        optimizer=optimizer,
    )

    assert result["samples"] == 4
    assert result["loss"] >= 0
    assert 0 <= result["accuracy"] <= 1


def test_run_validation_epoch():
    model = TinyClassifier()
    loader = create_loader()

    result = run_epoch(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    assert result["samples"] == 4
    assert result["loss"] >= 0


def test_empty_epoch_rejected():
    model = TinyClassifier()
    loader = DataLoader(
        TensorDataset(
            torch.empty(0, 3, 8, 8),
            torch.empty(0, dtype=torch.long),
        )
    )

    with pytest.raises(ValueError):
        run_epoch(
            model,
            loader,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )


def test_save_checkpoint(tmp_path):
    model = TinyClassifier()
    path = tmp_path / "models" / "best.pt"

    save_checkpoint(
        model,
        path,
        epoch=2,
        best_val_loss=0.5,
        class_names=["healthy", "affected"],
    )

    assert path.exists()

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 2
    assert checkpoint["class_names"] == ["healthy", "affected"]


def test_train_model(tmp_path):
    model = TinyClassifier()
    loader = create_loader()

    result = train_model(
        model=model,
        train_loader=loader,
        val_loader=loader,
        epochs=2,
        patience=2,
        device="cpu",
        checkpoint_path=tmp_path / "best.pt",
        class_names=["healthy", "affected"],
    )

    assert result["epochs_completed"] == 2
    assert result["best_epoch"] > 0
    assert (tmp_path / "best.pt").exists()
    assert len(result["history"]["train_loss"]) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"learning_rate": 0},
        {"weight_decay": -1},
        {"patience": 0},
    ],
)
def test_invalid_training_arguments(tmp_path, kwargs):
    model = TinyClassifier()
    loader = create_loader()

    with pytest.raises(ValueError):
        train_model(
            model,
            loader,
            loader,
            checkpoint_path=tmp_path / "best.pt",
            **kwargs,
        )


def test_invalid_class_weights(tmp_path):
    model = TinyClassifier()
    loader = create_loader()

    with pytest.raises(ValueError):
        train_model(
            model,
            loader,
            loader,
            epochs=1,
            class_weights=[1, 0],
            checkpoint_path=tmp_path / "best.pt",
        )