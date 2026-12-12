
from pathlib import Path

import cv2
import numpy as np


def validate_image(image):
    """Validate a non-empty uint8 BGR image."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array")

    if image.size == 0:
        raise ValueError("Image cannot be empty")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")

    if image.dtype != np.uint8:
        raise ValueError("Image must use uint8 pixel values")

    return image


def detect_coin_candidates(
    image,
    min_area=500,
    max_area=None,
    min_circularity=0.75,
):
    """
    Detect approximately circular, separated objects.

    This initial classical-vision detector assumes coins contrast
    with a relatively uniform background.
    """
    validate_image(image)

    if min_area <= 0:
        raise ValueError("min_area must be positive")

    if max_area is not None and max_area <= min_area:
        raise ValueError("max_area must be greater than min_area")

    if not 0 < min_circularity <= 1:
        raise ValueError("min_circularity must be between 0 and 1")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3),
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        if max_area is not None and area > max_area:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)

        if circularity < min_circularity:
            continue

        (x, y), radius = cv2.minEnclosingCircle(contour)

        if radius <= 0:
            continue

        candidates.append({
            "x": int(round(x)),
            "y": int(round(y)),
            "radius_px": float(radius),
            "diameter_px": float(radius * 2),
            "area_px": float(area),
            "circularity": float(circularity),
        })

    candidates.sort(key=lambda item: (item["y"], item["x"]))

    return candidates


def validate_profiles(denomination_profiles):
    """Validate denomination-to-diameter calibration profiles."""
    if not isinstance(denomination_profiles, dict) or not denomination_profiles:
        raise ValueError("At least one denomination profile is required")

    for name, profile in denomination_profiles.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Denomination names must be non-empty strings")

        if not isinstance(profile, dict):
            raise ValueError("Each denomination profile must be a dictionary")

        diameter = profile.get("diameter_mm")
        value = profile.get("value_egp")

        if not isinstance(diameter, (int, float)) or diameter <= 0:
            raise ValueError(f"Invalid diameter for {name}")

        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"Invalid EGP value for {name}")


def classify_coin(
    diameter_px,
    pixels_per_mm,
    denomination_profiles,
    tolerance_mm=2.0,
):
    """Classify a coin by its calibrated physical diameter."""
    if not isinstance(diameter_px, (int, float)) or diameter_px <= 0:
        raise ValueError("diameter_px must be positive")

    if not isinstance(pixels_per_mm, (int, float)) or pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive")

    if not isinstance(tolerance_mm, (int, float)) or tolerance_mm < 0:
        raise ValueError("tolerance_mm cannot be negative")

    validate_profiles(denomination_profiles)

    diameter_mm = diameter_px / pixels_per_mm

    matches = []

    for name, profile in denomination_profiles.items():
        difference = abs(diameter_mm - profile["diameter_mm"])

        if difference <= tolerance_mm:
            matches.append((difference, name))

    if not matches:
        return None

    matches.sort(key=lambda item: item[0])

    return matches[0][1]


def analyze_coins(
    image,
    pixels_per_mm,
    denomination_profiles,
    min_area=500,
    max_area=None,
    min_circularity=0.75,
    tolerance_mm=2.0,
):
    """Detect, classify, count, and total the coins in an image."""
    validate_image(image)

    if not isinstance(pixels_per_mm, (int, float)) or pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive")

    validate_profiles(denomination_profiles)

    candidates = detect_coin_candidates(
        image,
        min_area=min_area,
        max_area=max_area,
        min_circularity=min_circularity,
    )

    coins = []
    counts = {name: 0 for name in denomination_profiles}
    counts["Unknown"] = 0
    total_egp = 0.0

    for candidate in candidates:
        denomination = classify_coin(
            candidate["diameter_px"],
            pixels_per_mm,
            denomination_profiles,
            tolerance_mm,
        )

        if denomination is None:
            counts["Unknown"] += 1
            value = 0.0
        else:
            counts[denomination] += 1
            value = float(
                denomination_profiles[denomination]["value_egp"]
            )
            total_egp += value

        coins.append({
            **candidate,
            "diameter_mm": candidate["diameter_px"] / pixels_per_mm,
            "denomination": denomination or "Unknown",
            "value_egp": value,
        })

    return {
        "coins": coins,
        "counts": counts,
        "total_coins": len(coins),
        "recognized_coins": len(coins) - counts["Unknown"],
        "unknown_coins": counts["Unknown"],
        "total_egp": round(total_egp, 2),
    }


def annotate_coins(image, analysis):
    """Draw detected circles, labels, and the calculated total."""
    validate_image(image)

    if not isinstance(analysis, dict) or "coins" not in analysis:
        raise ValueError("Invalid analysis result")

    annotated = image.copy()

    for coin in analysis["coins"]:
        center = (coin["x"], coin["y"])
        radius = max(1, int(round(coin["radius_px"])))

        color = (
            (0, 180, 0)
            if coin["denomination"] != "Unknown"
            else (0, 0, 255)
        )

        cv2.circle(annotated, center, radius, color, 2)

        label = coin["denomination"]

        cv2.putText(
            annotated,
            label,
            (coin["x"] - radius, coin["y"] - radius - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    summary = (
        f"Coins: {analysis['total_coins']}  "
        f"Total: {analysis['total_egp']:.2f} EGP"
    )

    cv2.putText(
        annotated,
        summary,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )

    return annotated


def process_file(
    image_path,
    output_path,
    pixels_per_mm,
    denomination_profiles,
    **detection_options,
):
    """Run coin analysis on an image file and save its annotation."""
    image_path = Path(image_path)
    output_path = Path(output_path)

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    analysis = analyze_coins(
        image,
        pixels_per_mm,
        denomination_profiles,
        **detection_options,
    )

    annotated = annotate_coins(image, analysis)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), annotated):
        raise OSError(f"Could not save annotated image: {output_path}")

    analysis["output_path"] = output_path

    return analysis
