from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .models import build_model
from .preprocessing import preprocess_image, preprocess_pil_image
from .training import select_device


def load_detector(checkpoint_path: str | Path, device: str = "auto"):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    selected_device = select_device(device)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=selected_device,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing model_state_dict.")

    expected_architecture = "mobilenet_v3_small"
    if (
        "architecture" in checkpoint
        and checkpoint["architecture"] != expected_architecture
    ):
        raise ValueError(
            f"Unsupported checkpoint architecture: {checkpoint['architecture']}"
        )

    expected_classes = {"real": 0, "fake": 1}
    if (
        "class_to_idx" in checkpoint
        and checkpoint["class_to_idx"] != expected_classes
    ):
        raise ValueError("Checkpoint class mapping must be real=0, fake=1.")

    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(selected_device).eval()
    return model, selected_device, checkpoint


def predict_tensor(model, tensor: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(device))
        probabilities = torch.softmax(logits, dim=1)[0].cpu()
    fake_probability = float(probabilities[1].item())
    return {
        "prediction": "fake" if fake_probability >= 0.5 else "real",
        "real_probability": float(probabilities[0].item()),
        "fake_probability": fake_probability,
    }


def predict_image(model, image_path: str | Path, device: torch.device) -> dict:
    return predict_tensor(model, preprocess_image(image_path), device)


def predict_video(model, video_path: str | Path, device: torch.device,
                  frame_interval: int = 15, max_frames: int = 100) -> dict:
    """Sample frames and average their fake probabilities for a video-level score."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if frame_interval <= 0 or max_frames <= 0:
        raise ValueError("frame_interval and max_frames must be positive")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    frame_probabilities = []
    frame_index = 0
    try:
        while len(frame_probabilities) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_interval == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                tensor = preprocess_pil_image(Image.fromarray(rgb))
                result = predict_tensor(model, tensor, device)
                frame_probabilities.append(result["fake_probability"])
            frame_index += 1
    finally:
        capture.release()
    if not frame_probabilities:
        raise ValueError(f"No readable frames found in video: {video_path}")
    average_fake = float(np.mean(frame_probabilities))
    return {
        "prediction": "fake" if average_fake >= 0.5 else "real",
        "real_probability": 1.0 - average_fake,
        "fake_probability": average_fake,
        "frames_analyzed": len(frame_probabilities),
        "frame_fake_probabilities": frame_probabilities,
    }
