from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def select_device(device: str | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    selected = torch.device(device)

    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return selected


def set_seed(seed: int = 42) -> None:
    if seed < 0:
        raise ValueError("seed cannot be negative.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad if training else torch.no_grad

    with context():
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
            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * batch_size
            total_correct += (
                predictions == labels
            ).sum().item()
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot run an epoch with an empty loader.")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "samples": total_samples,
    }


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    epoch: int,
    best_val_loss: float,
    class_names: list[str] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
    }

    torch.save(checkpoint, path)
    return path


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    device: str | None = None,
    class_weights: list[float] | torch.Tensor | None = None,
    checkpoint_path: str | Path = "models/best_model.pt",
    class_names: list[str] | None = None,
    seed: int = 42,
) -> dict:
    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative.")

    if patience <= 0:
        raise ValueError("patience must be positive.")

    set_seed(seed)
    selected_device = select_device(device)
    model = model.to(selected_device)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("The model has no trainable parameters.")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(1, patience // 2),
    )

    if class_weights is not None:
        class_weights = torch.as_tensor(
            class_weights,
            dtype=torch.float32,
            device=selected_device,
        )

        if class_weights.ndim != 1:
            raise ValueError("class_weights must be one-dimensional.")

        if not torch.isfinite(class_weights).all():
            raise ValueError("class_weights must be finite.")

        if torch.any(class_weights <= 0):
            raise ValueError("class_weights must be positive.")

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            selected_device,
            optimizer=optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            selected_device,
        )

        scheduler.step(val_metrics["loss"])

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["learning_rate"].append(current_lr)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0

            best_state = copy.deepcopy(model.state_dict())

            save_checkpoint(
                model=model,
                path=checkpoint_path,
                epoch=epoch,
                best_val_loss=best_val_loss,
                class_names=class_names,
            )
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "epochs_completed": len(history["train_loss"]),
        "device": str(selected_device),
        "checkpoint_path": str(checkpoint_path),
    }