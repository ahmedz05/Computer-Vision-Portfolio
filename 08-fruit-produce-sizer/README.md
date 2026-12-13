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
- scikit-image (HOG feature extraction for the Fruits-360 benchmark)

## Project structure

```text
08-fruit-produce-sizer/
├── README.md
├── assets/
├── outputs/
├── src/
│   ├── __init__.py
│   ├── fruit_sizer.py
│   ├── fruits360_classifier.py
│   └── train_fruits360.py
└── tests/
    ├── conftest.py
    ├── test_fruit_sizer.py
    └── test_fruits360_classifier.py
```

## Usage — calibrated physical sizing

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

For a larger benchmark, increase the per-class sample limits. For example:

```powershell
python -m src.train_fruits360 `
    --dataset-root data/fruits360 `
    --max-train-per-class 100 `
    --max-test-per-class 50 `
    --seed 42 `
    --output outputs/fruits360_large_evaluation.json
```

Use `--max-train-per-class 0` or `--max-test-per-class 0` to use every image in the corresponding split. The JSON report contains overall accuracy, macro F1, per-class metrics, sample counts, and limitations.

This is a lightweight feature-prototype baseline, not a deep neural network. The training and test folders remain separate. Results below are sampled benchmark runs with the same seed (42) and increasing per-class sample limits.

### Recorded benchmark results

| Metric | Initial sample* | Extended sample* | Large sample* | Corrected large sample |
|---|---:|---:|---:|---:|
| Training images used | 5,560 | 13,900 | 27,800 | 27,800 |
| Classes represented | 278 | 278 | 278 | 278 |
| Test images sampled | 2,780 | 6,950 | 13,893 | 13,893 |
| Test images evaluated | 2,770 | 6,925 | 13,843 | **13,893** |
| Skipped test images | 10 | 25 | 50 | **0** |
| Accuracy | 86.7509% | 88.5632% | 89.0631% | **89.1024%** |
| Macro F1 | 86.2236% | 87.8465% | 88.4426% | **88.4842%** |

The corrected large run uses case-insensitive matching between training and test class labels. This fixes a capitalization mismatch for the `BlackBerry 4` / `Blackberry 4` folder pair, ensuring all sampled images are evaluated. The corrected result is the current large-benchmark reference: 89.1024% accuracy and 88.4842% macro F1 across all 13,893 sampled test images, with zero skipped images.

\* The initial, extended, and original large runs were produced before the label-matching fix and excluded 10, 25, and 50 sampled images respectively. They are retained as historical results, not directly comparable fully evaluated benchmarks. The initial and extended runs have not yet been rerun with the corrected evaluator.

The corrected generated report is stored locally at `outputs/fruits360_large_corrected_evaluation.json`. Earlier reports are `outputs/fruits360_evaluation.json`, `outputs/fruits360_extended_evaluation.json`, and `outputs/fruits360_large_evaluation.json`. Generated reports and the dataset are not assumed to be committed to the repository.

The dataset and generated reports are not assumed to be committed to the repository. These results measure recognition performance on Fruits-360; they do not establish physical sizing accuracy.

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
- Fruits-360 contains classification images, not physical size labels or a metric calibration reference. Its benchmark therefore validates recognition only, not the sizing pipeline.
- Occlusion, overlapping produce, reflective surfaces, shadows, and similar-colored backgrounds can reduce accuracy.
- Results should be validated against physical measurements before being used for grading or commercial decisions.

## Testing

Run the project tests:

```powershell
python -m pytest "08-fruit-produce-sizer\\tests" -v
```

Run the complete portfolio test suite:

```powershell
python -m pytest -v
```

## Future improvements

- Analyze per-class errors and the most frequently confused fruit classes.
- Compare the HOG + HSV prototype baseline with a stronger classifier.
- Automatic calibration-marker detection.
- Color-based and adaptive segmentation.
- Multiple fruit detection and measurement.
- Camera calibration and lens-distortion correction.
- Multi-view measurement for estimating volume.
- Produce grading based on size and shape.
