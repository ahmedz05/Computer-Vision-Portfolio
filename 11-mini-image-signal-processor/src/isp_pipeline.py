
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


BAYER_CONVERSIONS = {
    "RGGB": cv2.COLOR_BayerRG2BGR,
    "BGGR": cv2.COLOR_BayerBG2BGR,
    "GRBG": cv2.COLOR_BayerGR2BGR,
    "GBRG": cv2.COLOR_BayerGB2BGR,
}


def validate_color_image(image: np.ndarray) -> None:
    """Validate a non-empty 8-bit, three-channel BGR image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Image is empty.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have exactly 3 BGR channels.")

    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values.")


def validate_bayer_image(raw: np.ndarray) -> None:
    """Validate a single-channel 8-bit Bayer mosaic."""
    if not isinstance(raw, np.ndarray):
        raise TypeError("RAW image must be a NumPy array.")

    if raw.size == 0:
        raise ValueError("RAW image is empty.")

    if raw.ndim != 2:
        raise ValueError("Bayer RAW image must be single-channel.")

    if raw.dtype != np.uint8:
        raise ValueError("Bayer RAW image must use uint8 values.")

    if raw.shape[0] < 2 or raw.shape[1] < 2:
        raise ValueError("Bayer RAW image must be at least 2x2 pixels.")


def demosaic(
    raw: np.ndarray,
    pattern: str = "RGGB",
) -> np.ndarray:
    """Convert a single-channel Bayer mosaic into a BGR image."""
    validate_bayer_image(raw)

    pattern = pattern.upper()

    if pattern not in BAYER_CONVERSIONS:
        raise ValueError(
            "Unsupported Bayer pattern. Use RGGB, BGGR, GRBG, or GBRG."
        )

    result = cv2.cvtColor(
        raw,
        BAYER_CONVERSIONS[pattern],
    )

    validate_color_image(result)
    return result


def white_balance(
    image: np.ndarray,
    gains: Sequence[float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """
    Apply per-channel BGR gains.

    gains are ordered as (blue, green, red).
    """
    validate_color_image(image)

    if not isinstance(gains, (list, tuple, np.ndarray)):
        raise TypeError("Gains must be a sequence.")

    values = np.asarray(gains, dtype=np.float32)

    if values.shape != (3,):
        raise ValueError("Exactly three BGR gains are required.")

    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("White balance gains must be finite and positive.")

    balanced = image.astype(np.float32) * values.reshape(1, 1, 3)

    return np.clip(balanced, 0, 255).astype(np.uint8)


def denoise_image(
    image: np.ndarray,
    strength: float = 5.0,
    color_strength: float | None = None,
    template_window: int = 7,
    search_window: int = 21,
) -> np.ndarray:
    """Reduce color image noise using non-local means denoising."""
    validate_color_image(image)

    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Denoising strength must be finite and non-negative.")

    if color_strength is None:
        color_strength = strength

    if not np.isfinite(color_strength) or color_strength < 0:
        raise ValueError(
            "Color strength must be finite and non-negative."
        )

    for name, value in (
        ("template_window", template_window),
        ("search_window", search_window),
    ):
        if not isinstance(value, int) or value <= 0 or value % 2 == 0:
            raise ValueError(f"{name} must be a positive odd integer.")

    if search_window < template_window:
        raise ValueError(
            "search_window must be greater than or equal to template_window."
        )

    if strength == 0 and color_strength == 0:
        return image.copy()

    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        float(strength),
        float(color_strength),
        template_window,
        search_window,
    )


def color_correct(
    image: np.ndarray,
    matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> np.ndarray:
    """
    Apply a 3x3 color correction matrix to BGR pixel vectors.

    The default matrix is the identity matrix, which leaves colors
    unchanged. Custom matrices allow experimental color calibration.
    """
    validate_color_image(image)

    if matrix is None:
        matrix = np.eye(3, dtype=np.float32)

    transform = np.asarray(matrix, dtype=np.float32)

    if transform.shape != (3, 3):
        raise ValueError("Color correction matrix must be 3x3.")

    if not np.isfinite(transform).all():
        raise ValueError(
            "Color correction matrix must contain finite values."
        )

    corrected = cv2.transform(
        image.astype(np.float32),
        transform,
    )

    return np.clip(corrected, 0, 255).astype(np.uint8)


def gamma_correction(
    image: np.ndarray,
    gamma: float = 2.2,
) -> np.ndarray:
    """Apply gamma correction using a precomputed lookup table."""
    validate_color_image(image)

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be finite and positive.")

    lookup = np.array(
        [
            np.clip(
                ((value / 255.0) ** (1.0 / gamma)) * 255.0,
                0,
                255,
            )
            for value in range(256)
        ],
        dtype=np.uint8,
    )

    return cv2.LUT(image, lookup)


def sharpen_image(
    image: np.ndarray,
    amount: float = 1.0,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply unsharp masking to enhance image details."""
    validate_color_image(image)

    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Sharpening amount must be finite and non-negative.")

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sharpening sigma must be finite and positive.")

    if amount == 0:
        return image.copy()

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        float(sigma),
    )

    sharpened = cv2.addWeighted(
        image,
        1.0 + float(amount),
        blurred,
        -float(amount),
        0,
    )

    return sharpened


def run_isp_pipeline(
    image: np.ndarray,
    *,
    bayer_pattern: str | None = None,
    white_balance_gains: Sequence[float] = (1.0, 1.0, 1.0),
    denoise_strength: float = 5.0,
    color_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
    gamma: float = 2.2,
    sharpen_amount: float = 1.0,
    sharpen_sigma: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Run the complete ISP pipeline.

    If bayer_pattern is supplied, image is treated as a Bayer RAW
    mosaic. Otherwise, image must already be a BGR color image.

    Returns each intermediate stage and the final processed image.
    """
    if bayer_pattern is not None:
        current = demosaic(image, bayer_pattern)
        stages: dict[str, np.ndarray] = {
            "demosaiced": current.copy()
        }
    else:
        validate_color_image(image)
        current = image.copy()
        stages = {
            "input": current.copy()
        }

    current = white_balance(
        current,
        white_balance_gains,
    )
    stages["white_balanced"] = current.copy()

    current = denoise_image(
        current,
        strength=denoise_strength,
    )
    stages["denoised"] = current.copy()

    current = color_correct(
        current,
        matrix=color_matrix,
    )
    stages["color_corrected"] = current.copy()

    current = gamma_correction(
        current,
        gamma=gamma,
    )
    stages["gamma_corrected"] = current.copy()

    current = sharpen_image(
        current,
        amount=sharpen_amount,
        sigma=sharpen_sigma,
    )
    stages["final"] = current.copy()

    return stages


def process_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    bayer_pattern: str | None = None,
    white_balance_gains: Sequence[float] = (1.0, 1.0, 1.0),
    denoise_strength: float = 5.0,
    color_matrix: Sequence[Sequence[float]] | np.ndarray | None = None,
    gamma: float = 2.2,
    sharpen_amount: float = 1.0,
    sharpen_sigma: float = 1.0,
) -> dict[str, Any]:
    """Load, process, and save an image and all ISP intermediate stages."""
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {input_path}")

    if bayer_pattern is None:
        image = cv2.imread(
            str(input_path),
            cv2.IMREAD_COLOR,
        )
    else:
        image = cv2.imread(
            str(input_path),
            cv2.IMREAD_GRAYSCALE,
        )

    if image is None:
        raise ValueError(f"Could not decode input image: {input_path}")

    stages = run_isp_pipeline(
        image,
        bayer_pattern=bayer_pattern,
        white_balance_gains=white_balance_gains,
        denoise_strength=denoise_strength,
        color_matrix=color_matrix,
        gamma=gamma,
        sharpen_amount=sharpen_amount,
        sharpen_sigma=sharpen_sigma,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_files: dict[str, str] = {}

    for name, stage_image in stages.items():
        output_path = output_dir / f"{name}.png"

        if not cv2.imwrite(str(output_path), stage_image):
            raise OSError(f"Could not save image: {output_path}")

        output_files[name] = str(output_path)

    report = {
        "input": str(input_path),
        "bayer_pattern": bayer_pattern,
        "processing_stages": list(stages.keys()),
        "parameters": {
            "white_balance_gains_bgr": [
                float(value) for value in white_balance_gains
            ],
            "denoise_strength": float(denoise_strength),
            "gamma": float(gamma),
            "sharpen_amount": float(sharpen_amount),
            "sharpen_sigma": float(sharpen_sigma),
            "color_matrix": (
                np.asarray(color_matrix, dtype=float).tolist()
                if color_matrix is not None
                else np.eye(3).tolist()
            ),
        },
        "image_dimensions": {
            "width": int(stages["final"].shape[1]),
            "height": int(stages["final"].shape[0]),
            "channels": int(stages["final"].shape[2]),
        },
        "outputs": output_files,
    }

    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    return report
