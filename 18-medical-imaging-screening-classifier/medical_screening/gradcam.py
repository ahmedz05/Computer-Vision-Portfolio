from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


class GradCAM:
    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
    ):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self._hook = target_layer.register_forward_hook(
            self._save_activations
        )

    def _save_activations(self, module, inputs, output):
        self.activations = output

        if output.requires_grad:
            output.register_hook(self._save_gradients)

    def _save_gradients(self, gradient):
        self.gradients = gradient

    def generate(
        self,
        image: torch.Tensor,
        class_index: int | None = None,
    ) -> tuple[np.ndarray, int]:
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Grad-CAM expects a single batched image.")

        if image.shape[1] != 3:
            raise ValueError("Grad-CAM expects a 3-channel image.")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        logits = self.model(image)

        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError("Model must return one classification row.")

        predicted_class = int(logits.argmax(dim=1).item())

        if class_index is None:
            class_index = predicted_class

        if not 0 <= class_index < logits.shape[1]:
            raise ValueError("class_index is outside the model output range.")

        logits[0, class_index].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM could not capture feature gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        heatmap = (weights * self.activations).sum(dim=1, keepdim=True)
        heatmap = F.relu(heatmap)

        heatmap = F.interpolate(
            heatmap,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        heatmap = heatmap[0, 0].detach().cpu().numpy()

        maximum = float(heatmap.max())

        if maximum > 0:
            heatmap = heatmap / maximum

        return heatmap.astype(np.float32), predicted_class

    def close(self):
        self._hook.remove()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def overlay_gradcam(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an HxWx3 array.")

    if heatmap.ndim != 2:
        raise ValueError("heatmap must be two-dimensional.")

    if heatmap.shape != image.shape[:2]:
        raise ValueError("heatmap dimensions must match the image.")

    if not np.isfinite(heatmap).all():
        raise ValueError("heatmap must contain finite values.")

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")

    heatmap = np.clip(heatmap, 0, 1)

    color_map = plt.get_cmap("jet")
    colored = color_map(heatmap)[..., :3]
    colored = (colored * 255).astype(np.uint8)

    result = (
        (1 - alpha) * image.astype(np.float32)
        + alpha * colored.astype(np.float32)
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def save_gradcam(
    image: np.ndarray,
    heatmap: np.ndarray,
    output_path: str | Path,
    alpha: float = 0.4,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    overlay = overlay_gradcam(image, heatmap, alpha=alpha)
    plt.imsave(output_path, overlay)

    return output_path