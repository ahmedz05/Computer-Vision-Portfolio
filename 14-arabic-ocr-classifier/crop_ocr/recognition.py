
from pathlib import Path

import torch

from crop_ocr.dataset import decode_indices
from crop_ocr.models import ArabicCRNN
from crop_ocr.preprocessing import preprocess_image
from crop_ocr.training import select_device


def greedy_decode(logits, idx_to_char):
    """Decode one sequence of [time, classes] logits."""

    if logits.ndim != 2:
        raise ValueError("Expected logits with shape [time, classes].")

    predicted = logits.argmax(dim=-1).tolist()

    return decode_indices(
        predicted,
        idx_to_char,
        blank_index=0,
    )


def load_recognizer(checkpoint_path, device="auto"):
    device = select_device(device)

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    required = {
        "model_state_dict",
        "char_to_idx",
        "image_height",
        "image_width",
        "hidden_size",
    }

    if not required.issubset(checkpoint):
        raise ValueError("Checkpoint is missing required metadata.")

    char_to_idx = checkpoint["char_to_idx"]

    expected = set(range(1, len(char_to_idx) + 1))

    if set(char_to_idx.values()) != expected:
        raise ValueError("Checkpoint vocabulary is invalid.")

    model = ArabicCRNN(
        num_classes=len(char_to_idx) + 1,
        hidden_size=checkpoint["hidden_size"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    idx_to_char = {
        index: character
        for character, index in char_to_idx.items()
    }

    return {
        "model": model,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "image_height": checkpoint["image_height"],
        "image_width": checkpoint["image_width"],
        "device": device,
    }


@torch.inference_mode()
def predict_image(image_path, recognizer):
    image = preprocess_image(
        image_path,
        image_height=recognizer["image_height"],
        image_width=recognizer["image_width"],
    ).unsqueeze(0)

    image = image.to(recognizer["device"])

    logits = recognizer["model"](image)[0]

    probabilities = logits.softmax(dim=-1)

    text = greedy_decode(
        logits,
        recognizer["idx_to_char"],
    )

    confidence = float(
        probabilities.max(dim=-1).values.mean().item()
    )

    return {
        "image": str(image_path),
        "text": text,
        "mean_timestep_confidence": confidence,
        "note": (
            "Experimental OCR output; verify the transcription manually."
        ),
    }


def predict_batch(image_paths, recognizer):
    return [
        predict_image(path, recognizer)
        for path in image_paths
    ]
