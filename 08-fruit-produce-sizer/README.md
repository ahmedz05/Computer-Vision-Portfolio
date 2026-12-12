
# Project 08 — Photogrammetric Fruit & Produce Sizer

A computer vision application that estimates the physical dimensions of fruit and produce from calibrated images.

## Overview

The system uses a rectangular calibration plane with known physical dimensions. It corrects perspective distortion, segments produce against a light background, extracts the fruit contour, and converts pixel measurements into millimetres.

## Features

- Four-point perspective correction.
- Physical scale calibration using a known-size reference plane.
- Image thresholding and morphological noise removal.
- External contour detection.
- Fruit length and width estimation.
- Projected area, perimeter, and equivalent diameter measurements.
- Annotated output images.
- JSON measurement reports.
- Automated unit tests using synthetic images.

## Processing pipeline

1. Load the input image.
2. Supply the four corners of the rectangular calibration plane.
3. Rectify the plane using a perspective transform.
4. Convert image coordinates into metric measurements using the known board dimensions.
5. Segment darker produce against a light background.
6. Extract the largest valid foreground contour.
7. Calculate physical dimensions and shape measurements.
8. Save the annotated image and JSON report.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Project structure

```text
08-fruit-produce-sizer/
├── README.md
├── assets/
├── outputs/
├── src/
│   ├── __init__.py
│   └── fruit_sizer.py
└── tests/
    ├── conftest.py
    └── test_fruit_sizer.py
```

## Usage

The calibration corners must be supplied in image coordinates. They represent the four outer corners of the known rectangular measurement plane.

```python
import cv2
import numpy as np

from src.fruit_sizer import analyze_fruit

image = cv2.imread("assets/fruit_sample.jpg")

corners = np.array(
    [
        [120, 80],
        [720, 100],
        [700, 500],
        [100, 480],
    ],
    dtype=np.float32,
)

result = analyze_fruit(
    image=image,
    calibration_corners=corners,
    board_width_mm=500,
    board_height_mm=350,
    threshold=200,
    min_area=500,
    pixels_per_mm=3,
)

print(result["measurements"])

cv2.imwrite(
    "outputs/fruit_measurement.jpg",
    result["annotated_image"],
)
```

## Measurement outputs

| Measurement | Unit | Description |
|---|---|---|
| Length | mm | Longest side of the minimum-area rotated rectangle |
| Width | mm | Shortest side of the minimum-area rotated rectangle |
| Area | mm² | Projected contour area |
| Perimeter | mm | Projected contour perimeter |
| Equivalent diameter | mm | Diameter of a circle with the same projected area |

## Assumptions and limitations

- The calibration plane must be flat and rectangular.
- Its physical dimensions must be known accurately.
- The four calibration corners must be identified correctly.
- The camera must capture the fruit resting on the calibrated plane.
- The initial segmentation approach assumes darker fruit against a light, relatively uniform background.
- The largest detected foreground contour is treated as the produce item.
- The output measures the visible two-dimensional projection, not the fruit's full three-dimensional volume.
- Occlusion, overlapping produce, reflective surfaces, shadows, and similar-colored backgrounds can reduce accuracy.
- Results should be validated against physical measurements before being used for grading or commercial decisions.

## Testing

Run the project tests:

```powershell
python -m pytest "08-fruit-produce-sizer\tests" -v
```

Run the complete portfolio test suite:

```powershell
python -m pytest -v
```

## Future improvements

- Automatic calibration-marker detection.
- Color-based and adaptive segmentation.
- Multiple fruit detection and measurement.
- Camera calibration and lens-distortion correction.
- Multi-view measurement for estimating volume.
- Produce grading based on size and shape.


## PFuji-Size 3D point-cloud benchmark

The project now includes an acquisition and schema-inventory workflow for [PFuji-Size](https://zenodo.org/records/4723302), which provides 615 in-field Fuji apples plus 25 laboratory apples with segmented 3D point clouds and measured diameter ground truth. The workflow downloads only the 229 MB apple point-cloud archive and the 45.6 KB ground-truth file; it deliberately skips the 27.2 GB raw-photo archive.

**Licence:** CC BY-NC-SA 4.0. Use is restricted to research/education and non-commercial purposes; attribution and share-alike terms apply. This is an external 3D sizing benchmark and does not directly validate the existing calibrated 2D image pipeline or Egyptian produce measurements.

The first workflow verifies the published MD5 checksums and inspects the point-cloud file format and ground-truth schema. A follow-on evaluator will preserve specimen/tree grouping and compare robust 3D diameter estimates against the measured ground truth.
