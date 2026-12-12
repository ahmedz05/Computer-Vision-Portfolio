from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def calculate_metrics(
    true_labels: list[int] | np.ndarray,
    predicted_labels: list[int] | np.ndarray,
    class_names: list[str],
) -> dict:
    true_labels = np.asarray(true_labels, dtype=int)
    predicted_labels = np.asarray(predicted_labels, dtype=int)

    if true_labels.ndim != 1 or predicted_labels.ndim != 1:
        raise ValueError("Labels must be one-dimensional.")

    if len(true_labels) == 0:
        raise ValueError("Labels cannot be empty.")

    if len(true_labels) != len(predicted_labels):
        raise ValueError("True and predicted labels must have equal lengths.")

    if not class_names:
        raise ValueError("class_names cannot be empty.")

    if np.any(true_labels < 0) or np.any(true_labels >= len(class_names)):
        raise ValueError("True labels contain an invalid class index.")

    if np.any(predicted_labels < 0) or np.any(predicted_labels >= len(class_names)):
        raise ValueError("Predicted labels contain an invalid class index.")

    labels = list(range(len(class_names)))

    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        zero_division=0,
    )

    weighted = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    macro = precision_recall_fscore_support(
        true_labels,
        predicted_labels,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            class_name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, class_name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(
            true_labels,
            predicted_labels,
            labels=labels,
        ).tolist(),
        "classification_report": classification_report(
            true_labels,
            predicted_labels,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    }


def evaluate_model(
    model: torch.nn.Module,
    loader,
    class_names: list[str],
    device: str | torch.device = "cpu",
) -> dict:
    if not class_names:
        raise ValueError("class_names cannot be empty.")

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    true_labels = []
    predicted_labels = []
    probabilities = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)

            logits = model(images)
            batch_probabilities = torch.softmax(logits, dim=1)

            if batch_probabilities.shape[1] != len(class_names):
                raise ValueError(
                    "Model output count does not match class_names."
                )

            predictions = batch_probabilities.argmax(dim=1)

            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.cpu().tolist())
            probabilities.extend(batch_probabilities.cpu().tolist())

    metrics = calculate_metrics(
        true_labels,
        predicted_labels,
        class_names,
    )

    metrics["probabilities"] = probabilities
    metrics["true_labels"] = true_labels
    metrics["predicted_labels"] = predicted_labels

    return metrics


def save_metrics(
    metrics: dict,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    return output_path


def plot_confusion_matrix(
    metrics: dict,
    class_names: list[str],
    output_path: str | Path | None = None,
) -> plt.Figure:
    matrix = np.asarray(metrics["confusion_matrix"])

    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("Confusion matrix dimensions do not match classes.")

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")

    figure.colorbar(image, ax=axis)

    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix",
    )

    plt.setp(
        axis.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    threshold = matrix.max() / 2 if matrix.size else 0

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150, bbox_inches="tight")

    return figure