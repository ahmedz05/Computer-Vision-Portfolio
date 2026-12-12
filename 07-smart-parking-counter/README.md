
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

## Real Dataset Integration — PKLot

Project 07 includes a preparation script for the original PKLot parking-lot dataset. PKLot provides full parking-lot images with XML annotations containing parking-space polygons and occupied/vacant labels.

### 1. Obtain the dataset

Download PKLot from the [official UFPR dataset page](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) and extract it locally. The archive is approximately 4.6 GB. The dataset page identifies the license as CC BY 4.0; cite Almeida et al. (2015) when using it. Do not commit the archive or extracted images to Git.

The script expects the extracted directory containing the `PUCPR`, `UFPR04`, and `UFPR05` folders. Each lot should contain weather/date directories with matching JPG and XML files.

### 2. Prepare a manifest

From the repository root:

```powershell
python .\07-smart-parking-counter\scripts\prepare_pklot.py --dataset-root "D:\\datasets\\PKLot\\PKLot" --output-dir .\07-smart-parking-counter\data\pklot_manifest
```

The script:
- Parses each image's matching XML file.
- Validates every parking-space contour against the image dimensions.
- Records occupancy labels, camera/lot, weather, and capture date.
- Assigns complete capture dates to train/validation/test partitions within each parking lot to reduce temporal leakage.
- Writes `manifest.jsonl` and `DATASET_CARD.json` without copying or modifying the source dataset.

At least three distinct capture dates are required per parking-lot camera so that all three splits can be represented.

### 3. Run the preparation tests

```powershell
python -m pytest .\07-smart-parking-counter\tests\test_prepare_pklot.py -v
```

### Evaluation status

The preparation pipeline is code for indexing and validating real PKLot annotations. It does **not** train a model or claim real-data accuracy. The existing occupancy implementation compares a current image against an empty reference; a separate benchmark adapter is still required to evaluate that reference-based method fairly against PKLot labels. PKLot was captured at Brazilian university parking lots, so it does not establish performance on Cairo parking environments.

### 4. Evaluate the existing occupancy baseline

After preparing the manifest, run:

```powershell
python .\07-smart-parking-counter\scripts\evaluate_pklot.py --dataset-root "D:\\datasets\\PKLot\\PKLot" --manifest .\07-smart-parking-counter\data\pklot_manifest\manifest.jsonl --output .\07-smart-parking-counter\outputs\pklot_evaluation.json
```

The evaluator builds a composite empty reference for each parking-lot camera using only vacant parking-space crops from training dates. It then runs the existing pixel-difference classifier on held-out test dates and reports accuracy, occupied precision/recall/F1, empty specificity, and a confusion matrix overall and per lot.

This is a baseline evaluation, not a learned model. It is intentionally explicit about the composite-reference method because PKLot does not supply a single empty reference image aligned to every test frame.


### Automated PKLot real-data benchmark

The branch includes a streaming subset downloader at `scripts/download_pklot_subset.py`. It reads the official archive without saving the full compressed archive, extracts a bounded number of capture dates per parking lot, and keeps original JPG/XML pairs outside Git.

The GitHub Actions workflow `.github/workflows/pklot-real-data.yml` runs the downloader, creates date-grouped manifests, evaluates the existing empty-reference baseline on held-out dates, and uploads a dataset card plus aggregate metrics as a workflow artifact.

A completed workflow and inspected metrics are required before claiming a real-data result. PKLot is from Brazilian university parking lots and does not validate Cairo deployment performance.


### PKLot held-out-date benchmark

The branch includes a streaming PKLot subset downloader, XML annotation parser, date-grouped manifests, and a real-data evaluation workflow. Unknown occupancy annotations are retained as unknown and excluded from binary metrics; they are never treated as vacant.

The first default-threshold run evaluated 23,317 test space observations and scored 37.0% accuracy, 44.6% occupied-class F1, 100% occupied recall, and 15.6% empty-space specificity. This baseline overpredicts occupied spaces. The updated workflow tunes pixel and occupancy thresholds on validation dates only, then evaluates the untouched test dates with the selected thresholds.

PKLot is from Brazilian university parking lots. It is useful for validating the general occupancy pipeline, but it does not establish performance in Cairo or under local camera/weather conditions.
