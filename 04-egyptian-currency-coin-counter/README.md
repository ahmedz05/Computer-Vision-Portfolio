
# Project 04 — Egyptian Currency Coin Counter & Sorter

A classical computer vision application for detecting circular coins, estimating their physical diameters, classifying denominations, counting coins, and calculating their total monetary value.

## Features

- Image validation and preprocessing.
- Otsu thresholding and morphological noise removal.
- Contour-based circular object detection.
- Circularity filtering.
- Coin diameter estimation.
- Configurable physical-size calibration.
- Denomination classification using reference profiles.
- Coin counting and EGP total calculation.
- Unknown coin tracking.
- Annotated output image generation.

## Processing Pipeline

1. Load and validate the input photograph.
2. Convert the image to grayscale.
3. Apply Gaussian smoothing.
4. Separate foreground objects using Otsu thresholding.
5. Remove small noise using morphological operations.
6. Extract external contours.
7. Filter contours by area and circularity.
8. Estimate coin centers and diameters.
9. Convert pixel measurements into physical measurements using calibration.
10. Match measured diameters against denomination profiles.
11. Calculate denomination counts and total value.
12. Annotate and save the output image.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Calibration

The detector requires a known image scale, expressed as pixels per millimeter.

Denomination profiles are configurable:

```python
profiles = {
    "Example coin": {
        "diameter_mm": 20.0,
        "value_egp": 1.0,
    }
}
```

The profile above is illustrative, not an asserted measurement of an Egyptian coin.

For meaningful currency classification, measure the actual denominations and configure their reference diameters and values.

## Usage

Run from the project directory:

```powershell
python -c "from src.coin_counter import process_file; profiles = {'Example coin': {'diameter_mm': 20.0, 'value_egp': 1.0}}; result = process_file('assets/coins.jpg', 'outputs/annotated.jpg', 5.0, profiles); print(result)"
```

Replace the example profile and calibration with measured values for the actual image.

## Running Tests

From the portfolio repository root:

```powershell
python -m pytest -v
```

## Limitations

- The initial detector assumes coins are separated and contrast with a relatively uniform background.
- Touching or overlapping coins may be merged into one contour.
- Strong shadows, reflections, perspective distortion, and irregular backgrounds can affect detection.
- Diameter-based classification depends on accurate pixel-to-millimeter calibration.
- Diameter alone cannot distinguish denominations that have similar physical sizes.
- Real Egyptian currency photographs are required for meaningful real-world evaluation.

## Project Status

Classical detection, configurable denomination classification, counting, and automated synthetic-image tests are implemented.

Real-world calibration and evaluation with Egyptian currency samples remain pending.
