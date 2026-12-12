import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from deepfake_detector.evaluation import calculate_metrics
from deepfake_detector.training import run_epoch, select_device


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.fc = torch.nn.Linear(3 * 4 * 4, 2)

    def forward(self, x):
        return self.fc(self.flatten(x))


def test_calculate_metrics_known_values():
    metrics = calculate_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["precision_fake"] == pytest.approx(2 / 3)
    assert metrics["recall_fake"] == 1.0


def test_metrics_reject_empty_inputs():
    with pytest.raises(ValueError):
        calculate_metrics([], [])


def test_metrics_reject_invalid_labels():
    with pytest.raises(ValueError):
        calculate_metrics([2], [0])


def test_run_epoch_training_and_validation():
    x = torch.randn(4, 3, 4, 4)
    y = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    train_result = run_epoch(model, loader, criterion, torch.device("cpu"), optimizer)
    val_result = run_epoch(model, loader, criterion, torch.device("cpu"))
    assert 0 <= train_result["accuracy"] <= 1
    assert val_result["loss"] >= 0


def test_run_epoch_rejects_empty_loader():
    loader = DataLoader(TensorDataset(torch.empty(0, 3), torch.empty(0, dtype=torch.long)))
    with pytest.raises(ValueError):
        run_epoch(TinyModel(), loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))


def test_select_device_auto():
    assert select_device("auto").type in {"cpu", "cuda"}


def test_select_device_rejects_unavailable_cuda():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            select_device("cuda")
