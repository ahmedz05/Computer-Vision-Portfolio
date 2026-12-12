
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader


@dataclass
class TrainingConfig:
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int | None = 5
    min_delta: float = 1e-4
    gradient_clip_norm: float | None = 1.0

    def __post_init__(self):
        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or self.epochs < 1
        ):
            raise ValueError("epochs must be a positive integer")

        if (
            isinstance(self.patience, bool)
            or (
                self.patience is not None
                and (
                    not isinstance(self.patience, int)
                    or self.patience < 1
                )
            )
        ):
            raise ValueError("patience must be a positive integer or None")

        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")

        if (
            isinstance(self.weight_decay, bool)
            or not isinstance(self.weight_decay, (int, float))
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError("weight_decay must be finite and non-negative")

        if (
            isinstance(self.min_delta, bool)
            or not isinstance(self.min_delta, (int, float))
            or not math.isfinite(self.min_delta)
            or self.min_delta < 0
        ):
            raise ValueError("min_delta must be finite and non-negative")

        if self.gradient_clip_norm is not None:
            if (
                isinstance(self.gradient_clip_norm, bool)
                or not isinstance(self.gradient_clip_norm, (int, float))
                or not math.isfinite(self.gradient_clip_norm)
                or self.gradient_clip_norm <= 0
            ):
                raise ValueError(
                    "gradient_clip_norm must be finite and positive or None"
                )


def select_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        selected = device
    elif device == "auto":
        selected = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        try:
            selected = torch.device(device)
        except (TypeError, RuntimeError):
            raise ValueError(f"Unsupported device: {device}") from None

    if selected.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {selected.type}")

    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    return selected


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


def _validate_loaders(dataloaders):
    if not isinstance(dataloaders, dict):
        raise ValueError("dataloaders must be a dictionary")

    for name in ("train", "validation"):
        loader = dataloaders.get(name)

        if loader is None or not isinstance(loader, DataLoader):
            raise ValueError(f"Missing or invalid {name} dataloader")

        if len(loader) == 0:
            raise ValueError(f"{name} dataloader is empty")


def _run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    gradient_clip_norm=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).long()

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
                raise ValueError("Model must return 2D logits")

            if logits.shape[0] != labels.shape[0]:
                raise ValueError("Output and label batch sizes do not match")

            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise ValueError("Model produced a non-finite loss")

            if training:
                loss.backward()

                if gradient_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        gradient_clip_norm,
                    )

                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += batch_size

    if total == 0:
        raise ValueError("Dataloader produced no samples")

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
    }


def _atomic_save(checkpoint, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def train_model(
    model,
    dataloaders,
    class_to_idx,
    output_dir,
    config=None,
    device="auto",
    optimizer=None,
    scheduler=None,
    criterion=None,
):
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")

    config = config or TrainingConfig()

    _validate_class_mapping(class_to_idx)
    _validate_loaders(dataloaders)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise ValueError("Model has no trainable parameters")

    selected_device = select_device(device)
    model = model.to(selected_device)

    if optimizer is None:
        optimizer = AdamW(
            trainable_parameters,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

    if scheduler is None:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2,
        )

    criterion = criterion or nn.CrossEntropyLoss()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "best_model.pt"
    history_path = output_dir / "history.json"

    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_epoch(
            model,
            dataloaders["train"],
            criterion,
            selected_device,
            optimizer=optimizer,
            gradient_clip_norm=config.gradient_clip_norm,
        )

        validation_metrics = _run_epoch(
            model,
            dataloaders["validation"],
            criterion,
            selected_device,
        )

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "learning_rate": current_lr,
        })

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(validation_metrics["loss"])
        else:
            scheduler.step()

        current_loss = validation_metrics["loss"]

        if current_loss < best_loss - config.min_delta:
            best_loss = current_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

            checkpoint = {
                "model_state_dict": best_state,
                "class_to_idx": class_to_idx,
                "epoch": best_epoch,
                "best_validation_loss": best_loss,
                "config": asdict(config),
            }

            _atomic_save(checkpoint, checkpoint_path)

        else:
            epochs_without_improvement += 1

        if (
            config.patience is not None
            and epochs_without_improvement >= config.patience
        ):
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    report = {
        "epochs_completed": len(history),
        "class_to_idx": class_to_idx,
        "checkpoint": checkpoint_path.name,
        "history": history,
    }

    with history_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "stopped_early": stopped_early,
        "device": selected_device,
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
    }
