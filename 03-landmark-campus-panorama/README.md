
# Project 03 — Landmark & Campus Panorama Stitcher

A classical computer vision application that combines overlapping photographs into a wider panoramic image.

The project demonstrates local feature detection, descriptor matching, geometric transformation estimation, perspective warping, and image blending.

## Features

- SIFT feature detection with ORB fallback.
- Local feature descriptor extraction.
- Brute-force feature matching.
- Lowe's ratio test for match filtering.
- RANSAC-based homography estimation.
- Perspective warping and panorama canvas calculation.
- Mask-based image blending.
- File-based image stitching and output generation.

## Processing Pipeline

1. Load and validate overlapping photographs.
2. Detect keypoints and calculate descriptors.
3. Match descriptors between the photographs.
4. Filter unreliable matches using Lowe's ratio test.
5. Estimate a homography using RANSAC.
6. Transform the second image into the first image's coordinate system.
7. Calculate the combined panorama canvas.
8. Warp both images and their validity masks.
9. Blend overlapping regions and save the panorama.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Running the Tests

From the repository root:

```powershell
python -m pytest -v
```

## Generating a Panorama

From the repository root:

```powershell
python -c "from 03_campus_panorama_stitcher import panorama"
```

For normal use, import the module from the project directory:

```python
from src.panorama import stitch_files

stitch_files(
    "assets/campus_left.jpg",
    "assets/campus_right.jpg",
    "outputs/campus_panorama.jpg",
)
```

Run the example from the project directory:

```powershell
cd 03-campus-panorama-stitcher
python -c "from src.panorama import stitch_files; stitch_files('assets/campus_left.jpg', 'assets/campus_right.jpg', 'outputs/campus_panorama.jpg')"
```

## Limitations

- The input photographs need sufficient overlapping visual content.
- Large viewpoint changes, moving objects, and substantial lighting differences can reduce matching accuracy.
- The current blending method uses mask-weighted averaging; it is not a full multi-band seam optimization system.
- Real campus and landmark photographs are required for meaningful real-world evaluation.

## Project Status

Implementation and automated synthetic-image tests are in progress. Real-world evaluation with campus photographs is a separate validation step.
