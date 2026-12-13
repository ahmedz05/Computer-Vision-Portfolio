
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

## Real-data recognition benchmark — Fruits-360

The project includes a separate classical-vision recognition benchmark using the Fruits-360 directory layout (`Training/<class>/` and `Test/<class>/`). It extracts a combined Histogram of Oriented Gradients (HOG) and HSV colour-histogram descriptor, builds one mean feature prototype per class from the training split, and predicts test labels using cosine similarity.

Run from this project directory:

```powershell
python -m src.train_fruits360 --dataset-root data/fruits360 --max-train-per-class 20 --max-test-per-class 10 --seed 42 --output outputs/fruits360_evaluation.json
```

The default run samples up to 20 training and 10 test images per class, using a fixed seed for reproducibility. Use `--max-train-per-class 0` or `--max-test-per-class 0` to use every image in the corresponding split. The JSON report contains overall accuracy, macro F1, per-class metrics, sample counts, and limitations.

This is a lightweight feature-prototype baseline, not a deep neural network. The training and test folders remain separate. Results must be reported from the generated run rather than assumed in advance.

### Recorded baseline result

A reproducible sample run with seed 42, up to 20 training images per class, and up to 10 test images per class produced:

| Metric | Result |
|---|---:|
| Training images used | 5,560 |
| Classes represented | 278 |
| Test images sampled | 2,780 |
| Test images evaluated | 2,770 |
| Unreadable/skipped test images | 10 |
| Accuracy | 86.7509% |
| Macro F1 | 86.2236% |

The ten skipped test images were not included in the metric denominator. This is an initial sampled benchmark, not a full-dataset result. The recorded report is generated locally at `outputs/fruits360_evaluation.json`; generated outputs and the dataset are not assumed to be committed to the repository.

A larger follow-up run using seed 42, up to 50 training images per class, and up to 25 test images per class produced:

| Metric | Initial sample | Extended sample |
|---|---:|---:|
| Training images used | 5,560 | 13,900 |
| Test images evaluated | 2,770 | 6,925 |
| Skipped test images | 10 | 25 |
| Accuracy | 86.7509% | 88.5632% |
| Macro F1 | 86.2236% | 87.8465% |

The extended sample improved accuracy by 1.81 percentage points and macro F1 by 1.62 percentage points. These are sampled benchmark results using the same feature-prototype method and seed; they are not a full-dataset evaluation or evidence of calibrated physical sizing. Its local report is `outputs/fruits360_extended_evaluation.json`.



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
