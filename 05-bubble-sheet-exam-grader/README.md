
# Project 05 — Automated Bubble-Sheet Exam Grader

An Optical Mark Recognition (OMR) application that reads multiple-choice answer sheets, detects marked bubbles, compares responses against an answer key, and calculates examination scores.

## Features

- Configurable answer-sheet layouts.
- Normalized bubble-grid coordinates.
- Perspective correction using four reference corners.
- Grayscale conversion and Otsu thresholding.
- Bubble interior fill-ratio measurement.
- Automatic answer selection.
- Blank and multiple-mark detection.
- Answer-key validation.
- Automatic grading and percentage calculation.
- Annotated answer-sheet generation.

## Processing Pipeline

1. Load and validate the answer-sheet image.
2. Optionally correct perspective distortion using four sheet corners.
3. Convert the image to grayscale.
4. Apply Gaussian smoothing and binary thresholding.
5. Calculate expected bubble positions from the configured grid.
6. Measure dark-pixel ratios within each bubble interior.
7. Classify each question as answered, blank, or ambiguous.
8. Compare detected answers with the answer key.
9. Calculate correct, incorrect, blank, and ambiguous totals.
10. Annotate and save the graded sheet.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Configuring an Answer Sheet

The grid uses normalized coordinates between 0 and 1:

```python
grid = {
    "x": 0.20,
    "y": 0.15,
    "width": 0.60,
    "height": 0.70,
    "rows": 4,
    "columns": 4,
}
```

The answer key maps question numbers to choices:

```python
answer_key = {
    1: "A",
    2: "B",
    3: "C",
    4: "D",
}
```

The grid coordinates must be calibrated for the actual answer-sheet template.

## Running the Grader

From the project directory:

```powershell
python -c "from src.omr_grader import process_file; grid = {'x': 0.20, 'y': 0.15, 'width': 0.60, 'height': 0.70, 'rows': 4, 'columns': 4}; key = {1: 'A', 2: 'B', 3: 'C', 4: 'D'}; result = process_file('assets/answer_sheet.jpg', 'outputs/graded_sheet.jpg', key, grid); print(result)"
```

## Running Tests

From the portfolio repository root:

```powershell
python -m pytest -v
```

## Limitations

- The current implementation expects a known answer-sheet layout.
- Grid coordinates must be calibrated for each template.
- Severe perspective distortion requires accurate corner points.
- Erased marks, faint pencil marks, shadows, and low-quality scans can affect classification.
- The initial implementation does not automatically discover arbitrary bubble grids.
- Multiple marked answers are treated as ambiguous rather than automatically choosing one.

## Project Status

The configurable OMR pipeline, answer classification, grading logic, and synthetic-image tests are implemented.

Real answer-sheet scans and template calibration remain pending.


## Wild-OMR public benchmark acquisition

[Wild-OMR](https://zenodo.org/records/21710005) provides 769 released phone-camera captures of 30 anonymous, synthetically keyed answer sheets, including flat, dim, glare, tilted, and hand-held conditions. Images, annotations, metadata, and predictions are CC BY 4.0; code is MIT. The archive is about 1.9 GB.

The branch adds an acquisition workflow that downloads the archive and inventories image, CSV, JSON, and documentation files without committing the dataset. The inventory is used to map the provider's sheet IDs, answer keys, QR identifiers, capture conditions, and layout metadata to this project's configurable bubble grid.

The dataset is not yet considered evaluated. The existing grader requires calibrated grid coordinates and four sheet corners; per-question accuracy will only be reported after those fields are mapped and the pipeline is run on the provider's held-out captures.


### Wild-OMR acquisition findings

The public release was downloaded and inventoried successfully: 769 image captures, 30 anonymous answer sheets, 40 questions per sheet, five options per question, and accompanying `metadata.csv`, `answer_keys.json`, and `template_geometry.json`. The metadata includes device, capture condition, lighting, tilt, surface, and quality flags. The benchmark maps the released fiducials and explicit per-question bubble centers to the existing `measure_bubble` scorer; no guessed rectangular grid or fabricated answer key is used.


### Wild-OMR held-out evaluation

The acquisition workflow now runs a real benchmark on 10 held-out sheets (five validation, five test), stratified by the release's clean/erase/faint scenarios. All images from one sheet stay in the same split. The dataset authors' MIT-licensed code is used for sheet localization, dewarping, and rectification; Project 05's own Otsu + `measure_bubble` scoring then reads the exact published bubble coordinates. Its fill threshold is selected on validation sheets only and evaluated on untouched test sheets. The authors' complete reader is reported as a reference baseline.

This isolates Project 05's bubble-scoring stage from its own sheet-localization stage. The report includes question accuracy, exact-sheet accuracy, referral rate, erasure-decoy pick rate, and breakdowns by capture condition, lighting, device, and scenario. Raw images are not committed or uploaded as workflow artifacts.
