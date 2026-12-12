
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from crop_ocr.dataset import collate_batch
from crop_ocr.models import ArabicCRNN


def select_device(device="auto"):
    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    if device not in {"cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu, or cuda.")

    return torch.device(device)


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0

    for images, targets, target_lengths, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)

            log_probs = logits.log_softmax(dim=2).permute(1, 0, 2)

            batch_size = images.shape[0]
            time_steps = logits.shape[1]

            input_lengths = torch.full(
                size=(batch_size,),
                fill_value=time_steps,
                dtype=torch.long,
                device=device,
            )

            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
            )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )
                optimizer.step()

        if not torch.isfinite(loss):
            raise RuntimeError("Training produced a non-finite loss.")

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def train_model(
    train_loader,
    val_loader,
    char_to_idx,
    output_dir,
    epochs=20,
    learning_rate=0.001,
    device="auto",
    patience=5,
):
    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    if patience <= 0:
        raise ValueError("patience must be positive.")

    if not char_to_idx:
        raise ValueError("Character vocabulary cannot be empty.")

    expected_indices = set(range(1, len(char_to_idx) + 1))

    if set(char_to_idx.values()) != expected_indices:
        raise ValueError("Vocabulary indices must be consecutive from 1.")

    device = select_device(device)

    model = ArabicCRNN(
        num_classes=len(char_to_idx) + 1,
    ).to(device)

    criterion = nn.CTCLoss(
        blank=0,
        zero_infinity=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=2,
        factor=0.5,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
        )

        scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {val_loss:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "char_to_idx": char_to_idx,
                "image_height": train_loader.dataset.image_height,
                "image_width": train_loader.dataset.image_width,
                "hidden_size": 128,
                "best_epoch": best_epoch,
                "best_validation_loss": best_loss,
            }

            temporary_path = output_dir / "best_model.tmp"
            checkpoint_path = output_dir / "best_model.pt"

            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)

        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print("Early stopping triggered.")
            break

    history_path = output_dir / "training_history.json"

    history_path.write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "device": str(device),
        "checkpoint_path": str(output_dir / "best_model.pt"),
    }
