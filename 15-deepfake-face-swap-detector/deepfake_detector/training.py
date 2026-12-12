from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .models import build_model


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def run_epoch(model, loader: DataLoader, criterion, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += batch_size
    if total_samples == 0:
        raise ValueError("DataLoader produced no samples")
    return {"loss": total_loss / total_samples, "accuracy": total_correct / total_samples}


def train_model(train_loader, val_loader, epochs: int, learning_rate: float,
                output_path: str | Path, device: str = "auto", pretrained: bool = False):
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    selected_device = select_device(device)
    model = build_model(pretrained=pretrained).to(selected_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    best_accuracy = -1.0
    history = []
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, selected_device, optimizer)
        val_metrics = run_epoch(model, val_loader, criterion, selected_device)
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "mobilenet_v3_small",
                "class_to_idx": {"real": 0, "fake": 1},
                "image_size": 224,
                "epoch": epoch,
                "validation_accuracy": best_accuracy,
            }, output_path)
    return model, history
