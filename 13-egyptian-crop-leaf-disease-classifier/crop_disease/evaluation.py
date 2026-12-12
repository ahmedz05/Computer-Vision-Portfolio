
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader

from crop_disease.training_engine import select_device


def _validate_class_mapping(class_to_idx):
    if not isinstance(class_to_idx, dict) or len(class_to_idx) < 2:
        raise ValueError("At least two classes are required")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in class_to_idx
    ):
        raise ValueError("Class names must be non-empty strings")

    indices = list(class_to_idx.values())

    if any(
        isinstance(index, bool) or not isinstance(index, int)
        for index in indices
    ):
        raise ValueError("Class indices must be integers")

    if sorted(indices) != list(range(len(class_to_idx))):
        raise ValueError("Class indices must be contiguous from zero")


def _validate_loader(loader):
    if not isinstance(loader, DataLoader):
        raise ValueError("test_loader must be a DataLoader")

    if len(loader) == 0:
        raise ValueError("test_loader cannot be empty")


def _save_confusion_matrix(
    matrix,
    class_names,
    output_path,
):
    figure_size = max(7, len(class_names) * 1.1)

    fig, ax = plt.subplots(
        figsize=(figure_size, figure_size * 0.8)
    )

    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Crop Disease Classification - Confusion Matrix",
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix[row, column])

            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    class_to_idx: dict[str, int],
    device: str | torch.device = "auto",
    output_dir: str | Path | None = None,
) -> dict:
    """
    Evaluate a trained classifier on a held-out test dataset.

    The model is evaluated without gradient calculation or weight updates.
    Its original training/evaluation mode is restored afterwards.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    _validate_class_mapping(class_to_idx)
    _validate_loader(test_loader)

    selected_device = select_device(device)
    class_names = [
        name
        for name, _ in sorted(
            class_to_idx.items(),
            key=lambda item: item[1],
        )
    ]

    number_of_classes = len(class_names)
    valid_labels = list(range(number_of_classes))

    model = model.to(selected_device)

    original_training_mode = model.training
    model.eval()

    all_targets = []
    all_predictions = []

    try:
        with torch.inference_mode():
            for images, targets in test_loader:
                images = images.to(selected_device)
                targets = targets.to(selected_device)

                if targets.ndim != 1:
                    raise ValueError("Labels must be a one-dimensional tensor")

                if targets.dtype not in (
                    torch.uint8,
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                ):
                    raise ValueError("Labels must contain integer class indices")

                targets = targets.long()

                if torch.any(targets < 0) or torch.any(
                    targets >= number_of_classes
                ):
                    raise ValueError("Test labels contain unknown class indices")

                logits = model(images)

                if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                    raise ValueError("Model must return a 2D logits tensor")

                if logits.shape[0] != targets.shape[0]:
                    raise ValueError("Logits and labels have different batch sizes")

                if logits.shape[1] != number_of_classes:
                    raise ValueError(
                        "Model output classes do not match class_to_idx"
                    )

                if not torch.isfinite(logits).all():
                    raise ValueError("Model produced non-finite logits")

                predictions = logits.argmax(dim=1)

                all_targets.extend(targets.cpu().tolist())
                all_predictions.extend(predictions.cpu().tolist())

    finally:
        model.train(original_training_mode)

    if not all_targets:
        raise ValueError("Test loader produced no samples")

    matrix = confusion_matrix(
        all_targets,
        all_predictions,
        labels=valid_labels,
    )

    accuracy = accuracy_score(all_targets, all_predictions)

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            all_targets,
            all_predictions,
            labels=valid_labels,
            average="macro",
            zero_division=0,
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            all_targets,
            all_predictions,
            labels=valid_labels,
            average="weighted",
            zero_division=0,
        )
    )

    report = classification_report(
        all_targets,
        all_predictions,
        labels=valid_labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = {
        class_name: {
            "precision": report[class_name]["precision"],
            "recall": report[class_name]["recall"],
            "f1_score": report[class_name]["f1-score"],
            "support": int(report[class_name]["support"]),
        }
        for class_name in class_names
    }

    results = {
        "samples_evaluated": len(all_targets),
        "number_of_classes": number_of_classes,
        "class_names": class_names,
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": matrix.tolist(),
        "per_class_metrics": per_class_metrics,
        "classification_report": report,
        "targets": all_targets,
        "predictions": all_predictions,
        "device": str(selected_device),
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        report_path = output_dir / "evaluation.json"
        matrix_path = output_dir / "confusion_matrix.png"

        _save_confusion_matrix(
            matrix,
            class_names,
            matrix_path,
        )

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(results, file, indent=4)

        results["report_path"] = report_path
        results["confusion_matrix_path"] = matrix_path

    return results
