
# Project 06 — Sports Court Line Detector & Top-Down Tactical View

A classical computer-vision application that detects visible sports-court markings and generates a bird's-eye view of a court using perspective transformation.

## Features

- Image validation and preprocessing.
- Gaussian smoothing and Canny edge detection.
- Probabilistic Hough Transform for line-segment detection.
- Horizontal, vertical, and diagonal line classification.
- Court-line visualization over the original image.
- Four-point perspective transformation.
- Configurable top-down output dimensions.
- JSON analysis report.
- Automated tests using synthetic court images.

## Project Structure

```text
06-sports-court-perspective/
├── README.md
├── assets/
├── outputs/
├── src/
│   ├── __init__.py
│   └── court_detector.py
└── tests/
    ├── conftest.py
    └── test_court_detector.py
```

## Technologies

- Python
- OpenCV
- NumPy
- Pytest

## Pipeline

1. Load and validate the input image.
2. Convert the image to grayscale.
3. Apply Gaussian smoothing.
4. Detect edges using Canny.
5. Extract line segments using HoughLinesP.
6. Classify detected segments by orientation.
7. Draw detected markings on the source image.
8. Optionally rectify the court using four supplied corner coordinates.
9. Save annotated images and a JSON analysis report.

## Usage

Change into the project directory before running the Python example:

```powershell
cd .\06-sports-court-perspective
```

Then run the example below from that directory:

Example:

```python
import cv2
import numpy as np

from src.court_detector import analyze_court

image = cv2.imread("assets/court.jpg")

corners = np.array([
    [100, 80],
    [700, 100],
    [680, 500],
    [80, 480],
], dtype=np.float32)

results = analyze_court(
    image,
    court_corners=corners,
    top_down_size=(600, 900),
)

cv2.imwrite(
    "outputs/court_annotated.jpg",
    results["annotated_image"],
)

cv2.imwrite(
    "outputs/court_top_down.jpg",
    results["top_down_view"],
)

print("Detected line segments:", results["line_count"])
```

To detect markings without generating a top-down view, omit `court_corners`.

## Perspective Transformation

The top-down view uses four manually supplied image coordinates representing the court boundary.

The points can be supplied in any order. The implementation orders them into:

- Top-left
- Top-right
- Bottom-right
- Bottom-left

The perspective transform maps those points to a rectangular output.

## Output Files

- `*_annotated.jpg` — source image with detected line segments.
- `*_top_down.jpg` — rectified court view, when corner coordinates are supplied.
- `*_analysis.json` — line counts and detected line coordinates.

## Limitations

- Hough detection identifies prominent straight edges; it does not understand court semantics.
- Other straight objects, shadows, and image textures can produce false detections.
- Court corners are supplied manually. Automatic court-boundary recognition is not implemented.
- The perspective transform assumes the four supplied points correspond to the court boundary.
- The top-down output is a geometric rectification, not a calibrated measurement of real-world court dimensions.
- Performance on real sports footage must be evaluated separately from synthetic tests.

## Testing

Run the complete repository test suite:

```powershell
python -m pytest -v
```

Project-specific tests:

```powershell
python -m pytest 06-sports-court-perspective/tests -v
```


## Tennis Court Keypoints Dataset (external benchmark candidate)

The project now includes a range-based inventory tool for the public [Tennis Court Keypoints Dataset](https://huggingface.co/datasets/Gholamreza/tennis_court_keypoints_dataset): 8,841 images, 14 annotated court points per image, and 1280×720 resolution. The dataset mirror declares MIT, but its source README says the frames were extracted from YouTube tournament highlights; source-video rights may vary.

The ZIP is 7.25 GB, so the inventory workflow uses HTTP range requests to inspect file paths and small annotation files without downloading image pixels. After the schema is confirmed, a bounded validation subset can be extracted to compare the existing Hough line detector against court-line segments derived from the 14 keypoints.

**Split limitation:** the provider documents a 75/25 train/validation split but does not document grouping by source video. Treat the validation set as potentially frame-correlated. This can test line-localization behavior, not independent video generalization or a learned 14-keypoint detector.


### Video-disjoint subset and line-support evaluation

The follow-on adapter merges the provider's `data_train.json` and `data_val.json`, derives source video IDs from frame IDs, and creates new train/validation/test splits by video rather than trusting the provider's frame-level split. It extracts only five evenly spaced frames from each of 60 selected source videos using HTTP range reads from the pinned archive revision.

The existing Canny/Hough detector is evaluated against nine court-line segments derived from the 14 ordered keypoints. The report includes ground-truth line recall, predicted-line precision, and line-support F1. This is a classical line-support metric, not a learned keypoint detector score.

```powershell
python .\06-sports-court-perspective\prepare_tennis_subset.py --output .\06-sports-court-perspective\data\tennis_subset --max-videos 60 --frames-per-video 5
python .\06-sports-court-perspective\prepare_court_manifest.py --annotations .\06-sports-court-perspective\data\tennis_subset\annotations.csv --root .\06-sports-court-perspective\data\tennis_subset --output .\outputs\tennis_court_manifest
python .\06-sports-court-perspective\evaluate_tennis_court.py --manifest .\outputs\tennis_court_manifest\court_frames.jsonl --root .\06-sports-court-perspective\data\tennis_subset --split test --output .\outputs\tennis_court_evaluation.json
```


### First Hough baseline and tuning

The first video-disjoint test run evaluated 45 frames from nine held-out source videos. The default Hough detector achieved 97.1% ground-truth line recall but only 12.5% predicted-line precision (line-support F1 21.8%); it emitted roughly 1,700 line segments per frame, so false positives dominate. The workflow now sweeps Hough threshold, minimum line length, and maximum line gap on validation videos only, then evaluates the selected configuration on untouched test videos.
