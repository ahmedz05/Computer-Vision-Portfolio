import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from medical_screening.evaluation import (
    calculate_metrics,
    evaluate_model,
    save_metrics,
    plot_confusion_matrix,
)


def test_calculate_metrics():
    result = calculate_metrics(
        [0, 1, 2, 0],
        [0, 1, 1, 0],
        ["A", "B", "C"],
    )

    assert result["accuracy"] == 0.75
    assert result["confusion_matrix"] == [
        [2, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
    ]
    assert "macro_f1" in result
    assert "weighted_f1" in result
    assert "C" in result["per_class"]


def test_metrics_reject_empty_labels():
    with pytest.raises(ValueError):
        calculate_metrics([], [], ["A", "B"])


def test_metrics_reject_different_lengths():
    with pytest.raises(ValueError):
        calculate_metrics([0, 1], [0], ["A", "B"])


def test_metrics_reject_invalid_class_index():
    with pytest.raises(ValueError):
        calculate_metrics([0, 3], [0, 1], ["A", "B"])


def test_metrics_reject_empty_classes():
    with pytest.raises(ValueError):
        calculate_metrics([0], [0], [])


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 8 * 8, 2),
        )

    def forward(self, x):
        return self.network(x)


def test_evaluate_model():
    images = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=2,
    )

    result = evaluate_model(
        TinyClassifier(),
        loader,
        ["healthy", "affected"],
    )

    assert len(result["true_labels"]) == 4
    assert len(result["predicted_labels"]) == 4
    assert len(result["probabilities"]) == 4
    assert 0 <= result["accuracy"] <= 1


def test_evaluate_rejects_empty_class_names():
    with pytest.raises(ValueError):
        evaluate_model(TinyClassifier(), [], [])


def test_save_metrics(tmp_path):
    metrics = {
        "accuracy": 0.9,
        "macro_f1": 0.85,
    }

    path = save_metrics(metrics, tmp_path / "metrics.json")

    assert path.exists()
    assert '"accuracy": 0.9' in path.read_text(encoding="utf-8")


def test_plot_confusion_matrix(tmp_path):
    metrics = calculate_metrics(
        [0, 1, 0, 1],
        [0, 1, 1, 1],
        ["healthy", "affected"],
    )

    output = tmp_path / "confusion.png"

    figure = plot_confusion_matrix(
        metrics,
        ["healthy", "affected"],
        output,
    )

    assert output.exists()
    assert output.stat().st_size > 0

    import matplotlib.pyplot as plt
    plt.close(figure)


def test_plot_rejects_wrong_matrix_shape():
    with pytest.raises(ValueError):
        plot_confusion_matrix(
            {"confusion_matrix": [[1, 0]]},
            ["A", "B"],
        )