# Project 07 — Smart Parking Occupancy Counter

A computer-vision application for estimating parking-space occupancy. It includes a configurable empty-reference comparison pipeline, a parser for real PKLot XML annotations, and a reproducible baseline evaluation runner.

## Features

- Configurable parking-space polygon regions.
- Empty-reference image comparison using OpenCV.
- Individual occupied/empty classifications and lot-level statistics.
- Annotated parking-lot visualizations and JSON reports.
- PKLot XML parsing for real parking-space geometry and occupancy labels.
- Ground-truth metrics: accuracy, precision, recall, F1, and error rate.
- Date/camera-grouped PKLot baseline evaluation.

## Technologies

Python, OpenCV, NumPy, and Pytest.

## Project structure

```text
07-smart-parking-counter/
├── README.md
├── src/
│   ├── __init__.py
│   ├── evaluate_pklot.py
│   ├── parking_counter.py
│   └── pklot_dataset.py
└── tests/
    ├── conftest.py
    ├── test_parking_counter.py
    └── test_pklot_dataset.py
```

## Parse real PKLot annotations

The original PKLot archive pairs each parking-lot image with an XML file containing the parking-lot ID, space IDs, polygon contour points, and occupancy labels (1 = occupied, 0 = empty).

The dataset root used by the evaluation runner is the directory containing camera folders such as `PUCPR` and `UFPR04`. For the nested archive layout, this is commonly `data/PKLot/PKLot/PKLot`.

Run from this project directory:

```powershell
python -c "import cv2; from pathlib import Path; from src.pklot_dataset import parse_pklot_annotation; image=Path(r'data/PKLot/PKLot/PKLot/PUCPR/Cloudy/2012-09-12/2012-09-12_06_05_16.jpg'); frame=cv2.imread(str(image)); annotation=parse_pklot_annotation(image.with_suffix('.xml'), frame.shape); print({k:v for k,v in annotation.items() if k!='spaces'})"
```

Unknown/missing occupancy labels are excluded from binary metric calculations.

## Run the real-data baseline evaluation

The evaluation runner groups frames by camera and date, then selects a fully-empty annotated frame from each group as its reference. It compares each frame with that reference using the existing pixel-difference classifier and scores predictions against that frame's XML labels.

Run a manageable first sample from this project directory:

```powershell
python -m src.evaluate_pklot --dataset-root data/PKLot/PKLot/PKLot --max-images 200
```

The JSON report is saved to `outputs/pklot_evaluation.json`. Adjust the sample size and thresholds with `--max-images`, `--pixel-threshold`, and `--occupancy-threshold`.

**Interpretation:** this is an exploratory baseline, not a trained vehicle detector. Lighting, shadows, weather, and time-of-day changes can affect pixel differences. Report the evaluation protocol and do not treat the sample score as a final generalization result. For stronger evaluation, hold out entire dates (or camera/date groups) and tune thresholds only on training/validation dates.

## Evaluation protocol and limitations

- Never randomly split adjacent frames from the same date across train/test sets; near-duplicate frames can cause leakage.
- The empty-reference method requires a fixed, aligned camera view.
- Parking-space polygons come from PKLot annotations; automatic parking-space discovery is not implemented.
- PKLot is a Brazilian dataset and does not establish performance in Egyptian parking environments.
- This is a parking occupancy estimator, not a vehicle identity or license-plate recognition system.

## Dataset

PKLot is provided by the Vision, Robotics and Imaging Laboratory at UFPR and is distributed under CC BY 4.0. Cite the original paper in publications:

Almeida et al., “PKLot — A robust dataset for parking lot classification,” *Expert Systems with Applications*, 42(11), 4937–4949, 2015.

Official dataset page: https://web.inf.ufpr.br/vri/databases/parking-lot-database/

## Testing

From the repository root:

```powershell
python -m pytest 07-smart-parking-counter/tests -v
```

Run the complete repository suite:

```powershell
python -m pytest -v
```
