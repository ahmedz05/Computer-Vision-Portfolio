from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def extract_feature(image: np.ndarray) -> np.ndarray:
    """Extract a compact HOG + HSV-colour descriptor from a fruit image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("A non-empty image array is required.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")

    resized = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Use scikit-image's HOG implementation rather than OpenCV's optional
    # HOGDescriptor, which is not exposed by every OpenCV wheel/build.
    from skimage.feature import hog

    shape_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    shape_norm = float(np.linalg.norm(shape_features))
    if shape_norm:
        shape_features /= shape_norm

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    colour_features = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]
    ).reshape(-1).astype(np.float32)
    colour_features /= max(float(colour_features.sum()), 1.0)
    colour_features = np.sqrt(colour_features)

    combined = np.concatenate((shape_features, colour_features))
    norm = float(np.linalg.norm(combined))
    if norm:
        combined /= norm
    return combined


def _class_images(split_dir: Path) -> dict[str, list[Path]]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split not found: {split_dir}")

    classes = {}
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        images = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            classes[class_dir.name] = images
    if not classes:
        raise ValueError(f"No class image folders found in {split_dir}")
    return classes


def sample_dataset(
    split_dir: str | Path,
    max_images_per_class: int = 20,
    seed: int = 42,
) -> list[tuple[str, Path]]:
    """Deterministically sample up to N images from every class; 0 means all."""
    if max_images_per_class < 0:
        raise ValueError("max_images_per_class cannot be negative.")

    rng = random.Random(seed)
    samples = []
    for label, paths in _class_images(Path(split_dir)).items():
        selected = list(paths)
        rng.shuffle(selected)
        if max_images_per_class:
            selected = selected[:max_images_per_class]
        samples.extend((label, path) for path in selected)
    return samples


def build_prototypes(
    samples: list[tuple[str, Path]],
) -> tuple[list[str], np.ndarray, dict[str, int]]:
    """Build one normalized mean descriptor (prototype) per fruit class."""
    grouped: dict[str, list[np.ndarray]] = {}
    counts: dict[str, int] = {}
    for label, path in samples:
        image = cv2.imread(str(path))
        if image is None:
            continue
        grouped.setdefault(label, []).append(extract_feature(image))
        counts[label] = counts.get(label, 0) + 1

    labels = sorted(grouped)
    if len(labels) < 2:
        raise ValueError("At least two classes with readable images are required.")

    prototypes = []
    for label in labels:
        prototype = np.mean(grouped[label], axis=0)
        norm = float(np.linalg.norm(prototype))
        if norm:
            prototype /= norm
        prototypes.append(prototype)

    return labels, np.vstack(prototypes).astype(np.float32), counts


def evaluate_prototypes(
    labels: list[str],
    prototypes: np.ndarray,
    samples: list[tuple[str, Path]],
) -> dict:
    """Evaluate class prototypes with cosine similarity and return class metrics."""
    # Dataset split folder names can differ only by capitalization (for example,
    # "BlackBerry 4" vs "Blackberry 4"). Match labels case-insensitively while
    # retaining the training/prototype spelling in the report.
    label_to_index = {label.casefold(): index for index, label in enumerate(labels)}
    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    skipped = 0

    for actual_label, path in samples:
        actual_key = actual_label.casefold()
        if actual_key not in label_to_index:
            skipped += 1
            continue
        image = cv2.imread(str(path))
        if image is None:
            skipped += 1
            continue
        feature = extract_feature(image)
        predicted_index = int(np.argmax(prototypes @ feature))
        actual_index = label_to_index[actual_key]
        confusion[actual_index, predicted_index] += 1

    total = int(confusion.sum())
    if total == 0:
        raise ValueError("No test images could be evaluated.")

    per_class = []
    f1_values = []
    for index, label in enumerate(labels):
        tp = int(confusion[index, index])
        support = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if support:
            f1_values.append(f1)
        per_class.append({
            "class": label,
            "support": support,
            "correct": tp,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        })

    correct = int(np.trace(confusion))
    return {
        "evaluated_images": total,
        "skipped_images": skipped,
        "accuracy": correct / total,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "per_class": per_class,
    }
