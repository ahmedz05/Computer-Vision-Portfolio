import json
from pathlib import Path

import torch


def calculate_metrics(true_labels: list[int], predicted_labels: list[int]) -> dict:
    if len(true_labels) != len(predicted_labels) or not true_labels:
        raise ValueError("true_labels and predicted_labels must have equal non-zero length")
    if any(label not in (0, 1) for label in true_labels + predicted_labels):
        raise ValueError("Labels must be 0 (real) or 1 (fake)")
    tp = sum(t == 1 and p == 1 for t, p in zip(true_labels, predicted_labels))
    tn = sum(t == 0 and p == 0 for t, p in zip(true_labels, predicted_labels))
    fp = sum(t == 0 and p == 1 for t, p in zip(true_labels, predicted_labels))
    fn = sum(t == 1 and p == 0 for t, p in zip(true_labels, predicted_labels))
    accuracy = (tp + tn) / len(true_labels)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision_fake": precision, "recall_fake": recall,
            "f1_fake": f1, "confusion_matrix": [[tn, fp], [fn, tp]],
            "support": {"real": tn + fp, "fake": tp + fn}}


def evaluate_model(model, loader, device: torch.device, output_path: str | Path | None = None) -> dict:
    model.eval()
    truths, predictions = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            truths.extend(labels.tolist())
    metrics = calculate_metrics(truths, predictions)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
