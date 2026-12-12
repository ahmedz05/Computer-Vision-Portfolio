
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
- Batch-friendly file-processing functions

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
python -m pytest "12-ar-museum-campus-guide\tests" -v
```

Run the complete portfolio test suite:

```powershell
python -m pytest -v
```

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

## Limitations

- This is an image-based AR prototype, not a complete mobile AR application.
- Recognition depends on sufficient visual texture and reasonably visible reference features.
- Major lighting, viewpoint, blur, occlusion, or appearance changes may reduce recognition accuracy.
- ORB matching is not a trained semantic object-recognition model.
- The system does not provide persistent 3D world tracking or real-time mobile camera integration.
- Recognition thresholds require evaluation using real museum and campus images.

## Validation

Automated tests use controlled synthetic images and geometric fixtures. Real-world validation with photographs from different viewpoints and lighting conditions is a separate evaluation milestone.


## Met Open Access Egyptian exhibit benchmark

The branch includes a downloader for The Metropolitan Museum of Art's public Open Access API. It selects Egyptian Art department records marked `isPublicDomain=true`, downloads one primary reference photograph and an alternate official photograph of each object, and records the object's title, period, date, medium, and gallery when available. The Met's public-domain images and collection metadata are CC0.

Download a bounded multi-view subset and validate the catalog:

```powershell
python .\12-ar-museum-campus-guide\download_met_egyptian_exhibits.py --output .\12-ar-museum-campus-guide\data\met_egyptian --max-objects 40 --max-query-images 1
python .\12-ar-museum-campus-guide\prepare_exhibit_catalog.py --annotations .\12-ar-museum-campus-guide\data\met_egyptian\exhibits.csv --root .\12-ar-museum-campus-guide\data\met_egyptian --output .\outputs\met_catalog
```

Evaluate the existing ORB/Hamming/RANSAC recognizer on the additional image views:

```powershell
python .\12-ar-museum-campus-guide\evaluate_met_exhibits.py --manifest .\12-ar-museum-campus-guide\data\met_egyptian\manifest.jsonl --output .\outputs\met_retrieval_evaluation.json
```

The split is by object ID, so all images of one object stay together. The primary image is the registered reference; alternate official photos are queries. The report includes correct identification rate, wrong recognitions, non-recognitions, precision, recall, and geometric inlier ratios.

**Limitations:** these are official museum photographs, not visitor phone captures. The benchmark tests multi-view image retrieval, not mobile AR world tracking, pose stability, or robustness to arbitrary gallery lighting and occlusion. Raw images remain in the ignored local data folder and are not committed to Git.


### First Met multi-view run

The initial 40-object subset registered 40 primary reference images and evaluated six alternate-view test images. The existing ORB/Hamming/RANSAC recognizer returned zero recognized matches. This is a useful negative result: the current local-feature baseline does not transfer reliably to these official multi-view artifact photographs. A stronger retrieval representation is needed before claiming recognition performance.
