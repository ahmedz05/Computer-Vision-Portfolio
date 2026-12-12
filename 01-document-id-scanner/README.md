
# Automatic Document & ID Scanner

**Status:** Core implementation and automated tests are present. Validation with representative real-world images remains pending.

## Overview

An OpenCV-based document scanning system that detects document boundaries in photographs, corrects perspective distortion, and generates enhanced scan outputs.

## Pipeline

1. Image validation and resizing.
2. Grayscale conversion and Gaussian smoothing.
3. Canny edge detection.
4. Morphological edge processing.
5. Contour extraction and quadrilateral detection.
6. Four-point perspective transformation.
7. Bilateral noise reduction.
8. CLAHE contrast enhancement.
9. Adaptive thresholding.

## Outputs

- Perspective-corrected color scan.
- Enhanced black-and-white scan.
- Detected document corner coordinates.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Usage

The scanner implementation is available in `src/`.

Automated tests are available in `tests/`.

## Limitations

The current implementation uses classical contour-based detection. Complex backgrounds, overlapping objects, shadows, curved pages, and partially occluded documents may reduce detection reliability.

Real-world image validation is still required before claiming production-level accuracy.


## MIDV-500 real-image benchmark

The branch includes an acquisition adapter for [MIDV-500](https://arxiv.org/abs/1807.05786), a public dataset of 500 mobile-video clips across 50 document types with 15,000 annotated frames and four-corner ground truth. The paper states that source document images are public-domain or publicly licensed; attribution and source-specific rights still apply.

The automated workflow downloads 10 document-type archives, keeps all videos/frames from one document type in a single split, and evaluates the existing contour detector on a bounded number of held-out frames per video. It reports detection rate and corner reprojection error by capture condition.

Run the acquisition and evaluation locally:

```powershell
python .\01-document-id-scanner\download_midv_subset.py --output .\01-document-id-scanner\data\midv500
python .\01-document-id-scanner\prepare_midv_manifest.py --annotations .\01-document-id-scanner\data\midv500\annotations.csv --root .\01-document-id-scanner\data\midv500 --output .\outputs\midv_manifest
python .\01-document-id-scanner\evaluate_midv.py --manifest .\outputs\midv_manifest\test.jsonl --root .\01-document-id-scanner\data\midv500 --output .\outputs\midv_evaluation.json --max-frames-per-video 5
```

**Privacy scope:** the benchmark uses only document corner coordinates. It does not OCR, save, or report personal fields, face crops, or document numbers. Raw frames are not uploaded as workflow artifacts or committed to Git. The benchmark is not Egyptian-ID validation.
