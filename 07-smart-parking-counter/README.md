# Project 07 — Smart Parking Occupancy Counter

A computer-vision application for estimating parking-space occupancy. It supports both a configurable empty-reference comparison pipeline and parsing/evaluation against the real PKLot dataset's per-space XML ground truth.

## Features

- Configurable parking-space polygon regions.
- Empty-reference image comparison.
- Pixel-level difference analysis and configurable thresholds.
- Individual occupied/empty classifications and lot-level statistics.
- Annotated parking-lot visualization and JSON reports.
- PKLot XML annotation parser (space polygons and occupancy labels).
- Ground-truth evaluation: accuracy, precision, recall, F1, and overall error rate.
- Automated synthetic and annotation-parser tests.

## Technologies

- Python
- OpenCV
- NumPy
- Pytest
- Python standard-library XML parser

## Project Structure

```text
07-smart-parking-counter/
├── README.md
├── src/
│   ├── __init__.py
│   ├── parking_counter.py
│   └── pklot_dataset.py
└── tests/
    ├── conftest.py
    ├── test_parking_counter.py
    └── test_pklot_dataset.py
```

## Existing reference-based workflow

The original workflow compares a current image with an empty reference image from the same fixed camera. Parking-space polygons can be configured manually or loaded from PKLot XML using the parser below.

## Parse PKLot annotations

The original PKLot archive provides a matching XML annotation for each image. Each XML contains a parking-lot identifier, space IDs, polygon contour points, and an `occupied` attribute (1 = occupied, 0 = vacant).

From the repository root, run the following after adjusting the example image path to a real file in your extracted dataset:

```powershell
cd .\07-smart-parking-counter
python -c "import cv2; from pathlib import Path; from src.pklot_dataset import parse_pklot_annotation; image=Path('data/PKLot/PKLot/UFPR04/Cloudy/2012-09-12/2012-09-12_06_05_16.jpg'); xml=image.with_suffix('.xml'); frame=cv2.imread(str(image)); print(parse_pklot_annotation(xml, frame.shape))"
```

The parser returns pixel-coordinate polygons and ground-truth occupancy labels. Unknown/missing occupancy labels are excluded from binary metric calculations.

## Evaluate predictions

```python
from src.pklot_dataset import evaluate_pklot_predictions

# Keys must be the same space IDs as the XML annotation.
predictions = {"1": "occupied", "2": "empty"}
metrics = evaluate_pklot_predictions(predictions, annotation)
print(metrics)
```

The evaluation reports accuracy, precision, recall, F1, and overall error rate `(FP + FN) / N`. Only IDs present in both predictions and labeled ground truth are scored; unmatched and unpredicted counts are reported separately.

## Important evaluation protocol

PKLot contains repeated images from fixed camera views, with captures grouped by date and weather. Do not randomly split individual frames: adjacent frames from the same day can be near-duplicates and leak scene conditions across splits. Use date-grouped or camera-and-date-grouped splits, and report the split protocol. PKLot is a Brazilian parking dataset, so it does not establish performance in Egyptian parking environments.

## Limitations

- The existing difference-based classifier requires a carefully aligned empty reference image from the same camera.
- Lighting, shadows, rain, camera movement, and reflections can affect difference scores.
- Parking-space polygons are not detected automatically.
- PKLot parser integration provides trusted geometry and labels; real model accuracy must be measured from predictions on held-out dates.
- This project is a parking occupancy estimator, not a vehicle identity or license-plate recognition system.

## Dataset

PKLot is provided by the Vision, Robotics and Imaging Laboratory at UFPR and is distributed under CC BY 4.0. Cite the original paper in publications:

Almeida et al., “PKLot — A robust dataset for parking lot classification,” *Expert Systems with Applications*, 42(11), 4937–4949, 2015.

Official dataset page: https://web.inf.ufpr.br/vri/databases/parking-lot-database/

## Testing

Run Project 07 tests:

```powershell
python -m pytest 07-smart-parking-counter/tests -v
```

Run the complete repository test suite:

```powershell
python -m pytest -v
```
