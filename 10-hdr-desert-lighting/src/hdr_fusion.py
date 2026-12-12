
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np


def validate_image(image: np.ndarray) -> None:
    """Validate a non-empty 8-bit BGR color image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Image is empty.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be a 3-channel BGR color image.")

    if image.dtype != np.uint8:
        raise ValueError("Input images must use uint8 pixel values.")


def validate_exposure_sequence(
    images: Sequence[np.ndarray],
    minimum_images: int = 2,
) -> tuple[int, int]:
    """Validate a sequence of compatible BGR exposure images."""
    if not isinstance(images, (list, tuple)):
        raise TypeError("Images must be supplied as a list or tuple.")

    if len(images) < minimum_images:
        raise ValueError(
            f"At least {minimum_images} exposure images are required."
        )

    for image in images:
        validate_image(image)

    first_shape = images[0].shape

    for image in images[1:]:
        if image.shape != first_shape:
            raise ValueError(
                "All exposure images must have identical dimensions "
                "and channel counts."
            )

    return images[0].shape[1], images[0].shape[0]


def validate_exposure_times(
    exposure_times: Sequence[float],
    image_count: int,
) -> np.ndarray:
    """Validate exposure durations in seconds."""
    if not isinstance(exposure_times, (list, tuple, np.ndarray)):
        raise TypeError("Exposure times must be a sequence.")

    times = np.asarray(exposure_times, dtype=np.float32)

    if times.ndim != 1 or len(times) != image_count:
        raise ValueError(
            "There must be exactly one exposure time per image."
        )

    if not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError("Exposure times must be finite and positive.")

    if len(np.unique(times)) != len(times):
        raise ValueError("Exposure times must be distinct.")

    return times



def align_exposures(
    images: Sequence[np.ndarray],
    max_bits: int = 6,
) -> list[np.ndarray]:
    """
    Align an exposure sequence using OpenCV's MTB algorithm.

    MTB handles exposure differences but cannot correct large scene
    changes, moving subjects, or severe parallax.
    """
    validate_exposure_sequence(images)

    if not isinstance(max_bits, int) or not 1 <= max_bits <= 8:
        raise ValueError("max_bits must be an integer between 1 and 8.")

    aligner = cv2.createAlignMTB(max_bits)

    # OpenCV 5.1 requires an explicit destination list.
    aligned = [np.empty_like(image) for image in images]

    aligner.process(list(images), aligned)

    if len(aligned) != len(images):
        raise RuntimeError(
            "Exposure alignment returned an invalid image count."
        )

    for image in aligned:
        validate_image(image)

    return aligned



def exposure_fusion(
    images: Sequence[np.ndarray],
    contrast_weight: float = 1.0,
    saturation_weight: float = 1.0,
    exposure_weight: float = 1.0,
    align: bool = True,
) -> np.ndarray:
    """
    Fuse a bracket of exposures using OpenCV's MergeMertens algorithm.

    Returns an 8-bit BGR image.
    """
    validate_exposure_sequence(images)

    weights = (
        contrast_weight,
        saturation_weight,
        exposure_weight,
    )

    if any(
        not np.isfinite(value) or value < 0
        for value in weights
    ):
        raise ValueError(
            "Fusion weights must be finite and non-negative."
        )

    if not any(value > 0 for value in weights):
        raise ValueError(
            "At least one fusion weight must be positive."
        )

    working_images = (
        align_exposures(images)
        if align
        else list(images)
    )

    # Use positional parameters for OpenCV 5 compatibility.
    merger = cv2.createMergeMertens(
        float(contrast_weight),
        float(saturation_weight),
        float(exposure_weight),
    )

    fused = merger.process(working_images)

    if not np.isfinite(fused).all():
        raise RuntimeError(
            "Exposure fusion produced invalid pixel values."
        )

    return np.clip(
        fused * 255.0,
        0,
        255,
    ).astype(np.uint8)


def create_hdr_radiance_map(
    images: Sequence[np.ndarray],
    exposure_times: Sequence[float],
    align: bool = True,
) -> np.ndarray:
    """
    Construct a floating-point HDR radiance map using Debevec merging.

    Exposure durations must correspond to the supplied image order.
    """
    validate_exposure_sequence(images)
    times = validate_exposure_times(exposure_times, len(images))

    working_images = (
        align_exposures(images)
        if align
        else list(images)
    )

    merger = cv2.createMergeDebevec()
    hdr = merger.process(working_images, times)

    if hdr.ndim != 3 or hdr.shape[2] != 3:
        raise RuntimeError(
            "HDR merge returned an unexpected image shape."
        )

    if not np.isfinite(hdr).all():
        raise RuntimeError(
            "HDR merge produced non-finite values."
        )

    return hdr.astype(np.float32)


def tone_map_hdr(
    hdr: np.ndarray,
    gamma: float = 2.2,
    saturation: float = 1.0,
) -> np.ndarray:
    """
    Convert a floating-point HDR radiance map into an 8-bit BGR image.

    Gamma correction is handled by OpenCV. Saturation is adjusted
    separately in HSV because createTonemap only accepts gamma.
    """
    if not isinstance(hdr, np.ndarray):
        raise TypeError("HDR image must be a NumPy array.")

    if hdr.ndim != 3 or hdr.shape[2] != 3 or hdr.size == 0:
        raise ValueError(
            "HDR image must be a non-empty 3-channel image."
        )

    if not np.issubdtype(hdr.dtype, np.floating):
        raise TypeError(
            "HDR radiance map must use a floating-point dtype."
        )

    if not np.isfinite(hdr).all():
        raise ValueError(
            "HDR radiance map contains non-finite values."
        )

    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError(
            "gamma must be finite and positive."
        )

    if saturation <= 0 or not np.isfinite(saturation):
        raise ValueError(
            "saturation must be finite and positive."
        )

    # OpenCV createTonemap accepts gamma only.
    tonemapper = cv2.createTonemap(float(gamma))
    mapped = tonemapper.process(hdr)

    if not np.isfinite(mapped).all():
        raise RuntimeError(
            "Tone mapping produced non-finite values."
        )

    output = np.clip(
        mapped * 255.0,
        0,
        255,
    ).astype(np.uint8)

    # Apply saturation separately in HSV.
    if saturation != 1.0:
        hsv = cv2.cvtColor(output, cv2.COLOR_BGR2HSV)
        hsv = hsv.astype(np.float32)

        hsv[:, :, 1] *= float(saturation)
        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1],
            0,
            255,
        )

        output = cv2.cvtColor(
            hsv.astype(np.uint8),
            cv2.COLOR_HSV2BGR,
        )

    return output


def create_exposure_preview(
    images: Sequence[np.ndarray],
    labels: Sequence[str] | None = None,
) -> np.ndarray:
    """Create a labeled horizontal preview of the exposure sequence."""
    width, height = validate_exposure_sequence(images)

    if labels is None:
        labels = [
            f"Exposure {index + 1}"
            for index in range(len(images))
        ]

    if len(labels) != len(images):
        raise ValueError(
            "There must be one label per exposure image."
        )

    panels = []

    for image, label in zip(images, labels):
        panel = image.copy()

        cv2.rectangle(
            panel,
            (0, 0),
            (width, 34),
            (0, 0, 0),
            thickness=cv2.FILLED,
        )

        cv2.putText(
            panel,
            str(label),
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        panels.append(panel)

    return cv2.hconcat(panels)


def analyze_exposures(
    images: Sequence[np.ndarray],
    exposure_times: Sequence[float] | None = None,
    align: bool = True,
) -> dict[str, Any]:
    """Run exposure fusion and optionally HDR radiance reconstruction."""
    validate_exposure_sequence(images)

    aligned = (
        align_exposures(images)
        if align
        else list(images)
    )

    fused = exposure_fusion(
        aligned,
        align=False,
    )

    result: dict[str, Any] = {
        "aligned_images": aligned,
        "fused": fused,
        "preview": create_exposure_preview(aligned),
    }

    if exposure_times is not None:
        hdr = create_hdr_radiance_map(
            aligned,
            exposure_times,
            align=False,
        )

        result["hdr_radiance"] = hdr
        result["tone_mapped"] = tone_map_hdr(hdr)

    return result


def process_files(
    input_paths: Sequence[str | Path],
    output_dir: str | Path,
    exposure_times: Sequence[float] | None = None,
    align: bool = True,
) -> dict[str, Any]:
    """Load an exposure bracket, process it, and save the results."""
    if not isinstance(input_paths, (list, tuple)) or len(input_paths) < 2:
        raise ValueError(
            "At least two input image paths are required."
        )

    images = []

    for path in input_paths:
        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR,
        )

        if image is None:
            raise FileNotFoundError(
                f"Could not read image: {path}"
            )

        images.append(image)

    result = analyze_exposures(
        images,
        exposure_times=exposure_times,
        align=align,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_files: dict[str, str] = {}

    for index, image in enumerate(result["aligned_images"]):
        path = output_dir / f"aligned_{index + 1:02d}.png"

        if not cv2.imwrite(str(path), image):
            raise OSError(
                f"Could not save aligned image: {path}"
            )

        output_files[f"aligned_{index + 1}"] = str(path)

    image_outputs = {
        "fused": result["fused"],
        "preview": result["preview"],
    }

    if "tone_mapped" in result:
        image_outputs["tone_mapped"] = result["tone_mapped"]

    for name, image in image_outputs.items():
        path = output_dir / f"{name}.png"

        if not cv2.imwrite(str(path), image):
            raise OSError(
                f"Could not save output image: {path}"
            )

        output_files[name] = str(path)

    if "hdr_radiance" in result:
        hdr_path = output_dir / "hdr_radiance.hdr"

        if not cv2.imwrite(
            str(hdr_path),
            result["hdr_radiance"],
        ):
            raise OSError(
                f"Could not save HDR radiance map: {hdr_path}"
            )

        output_files["hdr_radiance"] = str(hdr_path)

    report = {
        "input_images": [str(path) for path in input_paths],
        "image_count": len(images),
        "alignment_enabled": align,
        "exposure_times_seconds": (
            [float(value) for value in exposure_times]
            if exposure_times is not None
            else None
        ),
        "processing_methods": [
            "MTB alignment" if align else "No alignment",
            "Mertens exposure fusion",
        ],
        "hdr_radiance_generated": "hdr_radiance" in result,
        "outputs": output_files,
    }

    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    return report
