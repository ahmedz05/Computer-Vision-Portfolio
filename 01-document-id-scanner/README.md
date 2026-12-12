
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
