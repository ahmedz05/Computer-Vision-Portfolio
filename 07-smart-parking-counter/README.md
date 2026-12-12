
# Project 07 — Smart Parking Occupancy Counter

A computer-vision application that estimates parking-space occupancy by comparing a live parking-lot image with a reference image captured when the parking spaces are empty.

## Features

- Configurable parking-space polygon regions.
- Empty-reference image comparison.
- Pixel-level difference analysis.
- Configurable pixel and occupancy thresholds.
- Individual parking-space classification.
- Occupied and available space counts.
- Overall occupancy-rate calculation.
- Annotated parking-lot visualization.
- JSON occupancy report.
- Automated synthetic-image tests.

## Technologies

- Python
- OpenCV
- NumPy
- Pytest

## Project Structure

```text
07-smart-parking-counter/
├── README.md
├── assets/
├── outputs/
├── src/
│   ├── __init__.py
│   └── parking_counter.py
└── tests/
    ├── conftest.py
    └── test_parking_counter.py
```

## How It Works

1. Load the current parking-lot image.
2. Load a reference image showing the same parking lot with empty spaces.
3. Define each parking space using polygon coordinates.
4. Convert both images to grayscale.
5. Calculate the absolute pixel difference inside each parking-space polygon.
6. Ignore differences below a configurable pixel threshold.
7. Calculate the proportion of changed pixels.
8. Classify each space as occupied or empty.
9. Calculate overall parking occupancy statistics.
10. Generate an annotated image and JSON report.

## Usage

Change into the project directory before running the Python example:

```powershell
cd .\07-smart-parking-counter
```

Then run the Python example below from that directory:

```python
import cv2

from src.parking_counter import analyze_parking, annotate_parking

current = cv2.imread("assets/current.jpg")
empty_reference = cv2.imread("assets/empty_reference.jpg")

spaces = [
    {
        "id": "A1",
        "polygon": [[20, 40], [150, 40], [150, 250], [20, 250]],
    },
    {
        "id": "A2",
        "polygon": [[180, 40], [310, 40], [310, 250], [180, 250]],
    },
]

results = analyze_parking(
    current,
    empty_reference,
    spaces,
    pixel_threshold=25,
    occupancy_threshold=0.12,
)

annotated = annotate_parking(current, results)

cv2.imwrite("outputs/parking_analysis.jpg", annotated)

print("Total spaces:", results["total_spaces"])
print("Occupied:", results["occupied_spaces"])
print("Available:", results["available_spaces"])
print("Occupancy rate:", results["occupancy_rate"])
```

## Parking-Space Configuration

Each space is represented by an ID and a polygon:

```python
{
    "id": "A1",
    "polygon": [
        [20, 40],
        [150, 40],
        [150, 250],
        [20, 250],
    ],
}
```

Coordinates must fall inside the input image.

## Classification Parameters

| Parameter | Purpose |
|---|---|
| `pixel_threshold` | Minimum grayscale difference for a pixel to count as changed |
| `occupancy_threshold` | Minimum changed-pixel ratio required to classify a space as occupied |

Both parameters can be adjusted to suit the camera and parking environment.

## Outputs

- `*_parking.jpg` — annotated parking-lot image.
- `*_occupancy.json` — individual space classifications and overall statistics.

## Limitations

- Requires a reference image of the same parking lot with empty spaces.
- Current and reference images must have matching dimensions and reasonably consistent alignment.
- Lighting, shadows, weather, camera movement, and reflections can affect difference scores.
- Parking-space polygons are configured manually.
- The current implementation does not detect parking-space boundaries automatically.
- This is a reference-based occupancy estimator, not a trained vehicle detector.
- Real-world accuracy must be evaluated using actual parking-lot images.

## Testing

Run the complete repository test suite:

```powershell
python -m pytest -v
```

Run Project 07 tests only:

```powershell
python -m pytest 07-smart-parking-counter/tests -v
```
