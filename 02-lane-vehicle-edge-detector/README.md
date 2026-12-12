
# Ring-Road Lane & Vehicle-Edge Detector

**Status:** Core implementation and automated tests are present. Validation with representative real-world images remains pending.

## Overview

A classical computer vision pipeline for detecting road-lane markings and extracting geometric edge regions from road-scene images.

## Features

- Grayscale conversion and Gaussian smoothing.
- Canny edge detection.
- Polygon-based road region of interest.
- Probabilistic Hough line detection.
- Lane-line visualization.
- Geometric edge-region candidate extraction.
- Batch-ready file processing function.

## Pipeline

1. Load and validate road image.
2. Detect image edges using Canny.
3. Mask the road region.
4. Extract line segments using HoughLinesP.
5. Extract geometric edge-region candidates.
6. Draw detected lane segments.
7. Save visual analysis outputs.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Outputs

- `*_edges.png` — raw edge map.
- `*_road_roi.png` — road-region edge map.
- `*_lanes.png` — annotated road scene.

## Important limitations

This version detects line segments rather than understanding road semantics.

The geometric edge-region candidates are not confirmed vehicle detections. Reliable vehicle detection and classification would require additional methods, such as object detection or tracking.

Performance under night lighting, rain, worn markings, curved roads and heavy traffic requires real-world validation.
