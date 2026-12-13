# Project 12 — AR Museum & Campus Exhibit Guide

An image-based augmented-reality exhibit recognition prototype built with Python and OpenCV.

The system recognizes registered museum exhibits or campus landmarks from query images using local visual features and geometric verification. Recognized exhibits can be annotated with a projected boundary and exhibit information.

## Features

- ORB keypoint and descriptor extraction
- Binary descriptor matching using Hamming distance
- Lowe's ratio test for filtering ambiguous matches
- Homography estimation with RANSAC
- Inlier-based recognition confidence
- Rejection of weak or unverified matches
- Projected exhibit boundary overlays
- Exhibit metadata management
- Persistent exhibit catalog and reference images
- JSON recognition reports
- Controlled synthetic robustness evaluation
- Out-of-catalog negative controls for basic false-positive checks

## Architecture

1. Register reference images with exhibit metadata.
2. Extract and store ORB features.
3. Extract features from a query image.
4. Match query descriptors against registered exhibits.
5. Estimate a homography and verify matches using RANSAC.
6. Accept only matches meeting confidence thresholds.
7. Project the exhibit boundary onto the query image.
8. Save the annotated image and recognition report.

## Requirements

- Python 3.10+
- OpenCV
- NumPy
- pytest

Install dependencies from the portfolio root:

```powershell
pip install opencv-python numpy pytest
```

## Run tests

From the portfolio root:

```powershell
python -m pytest "12-ar-museum-campus-guide\\tests" -v
```

Run the complete portfolio test suite:

```powershell
python -m pytest -v
```

## Museum reference data

The project includes a locally acquired reference set of 12 Cleveland Museum of Art Open Access objects. The imported records are explicitly marked CC0 in the source manifest. The importer builds:

- `outputs/museum_exhibits.json` — exhibit metadata and image filenames.
- `outputs/exhibit_images/` — catalog reference images.
- `outputs/museum_import_report.json` — import and feature-extraction summary.

Import or rebuild the catalog from the portfolio root:

```powershell
python ".\\12-ar-museum-campus-guide\\src\\import_museum_references.py"
```

The reference catalog is not itself a recognition evaluation. Independent photographs of the same physical objects are still needed for real-world validation.

## Controlled synthetic robustness evaluation

Run from the portfolio root:

```powershell
python ".\\12-ar-museum-campus-guide\\src\\evaluate_museum_robustness.py"
```

The evaluator loads the saved 12-object catalog and creates four transformed query images per reference:

- 4-degree rotation
- Brightness and contrast adjustment
- Mild perspective warp
- Mild Gaussian blur

It also creates four deliberately non-exhibit negative controls (random noise, gradient, checkerboard, and blank image) to check whether the recognizer rejects simple out-of-catalog inputs.

Outputs are written to `outputs/museum_robustness/`:

- `museum_synthetic_robustness_report.json` — per-query results and aggregate metrics.
- `synthetic_queries/` — transformed positive queries.
- `negative_queries/` — negative-control images.

### Initial positive-query result

The first 48-query run, before adding the negative controls, achieved:

| Metric | Result |
|---|---:|
| Reference exhibits | 12 |
| Synthetic positive queries | 48 |
| Correct identifications | 48 |
| Wrong identifications | 0 |
| Missed recognitions | 0 |
| Positive-query accuracy | 100% |

Each of the four transformations achieved 12/12 correct identifications.

**Interpretation:** this is a controlled synthetic robustness result, not an estimate of accuracy on independent museum photographs. The transformed images originate from the same reference images used to register the catalog. The negative controls are simple synthetic patterns and do not represent the full range of real non-exhibit images. Run the updated evaluator to obtain the negative-control rejection results.

## Basic usage

```python
import cv2

from src.exhibit_database import ExhibitDatabase
from src.exhibit_recognition import process_query

database = ExhibitDatabase()

reference = cv2.imread("assets/exhibit_reference.jpg")
query = cv2.imread("assets/exhibit_query.jpg")

metadata = {
    "id": "exhibit-001",
    "name": "Ancient Egyptian Sculpture",
    "description": "A historical sculpture exhibit.",
    "location": "Museum Hall A",
}

database.add(reference, metadata)

annotated, report = process_query(
    query,
    [database.get("exhibit-001")],
)

print(report)
cv2.imwrite("outputs/recognized_exhibit.jpg", annotated)

database.save("outputs/exhibits.json")
```

## Limitations and next validation milestone

- This is an image-based AR prototype, not a complete mobile AR application.
- Recognition depends on sufficient visual texture and reasonably visible reference features.
- Major lighting, viewpoint, blur, occlusion, or appearance changes may reduce recognition accuracy.
- ORB matching is not a trained semantic object-recognition model.
- The system does not provide persistent 3D world tracking or real-time mobile camera integration.
- The synthetic transformations do not simulate all real camera, display-case, reflection, occlusion, or visitor-capture conditions.
- Recognition thresholds require evaluation using separately captured photographs of the same physical exhibits, ideally from different viewpoints, distances, and lighting conditions.
- A broader negative-image set is required to estimate false-positive behavior in realistic environments.

The next real-world validation milestone is to capture independent query photographs of the same 12 objects and evaluate them without changing the catalog references or recognition thresholds.
