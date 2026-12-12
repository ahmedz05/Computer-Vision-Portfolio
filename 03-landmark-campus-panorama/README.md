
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

From the repository root, enter the project directory first:

```powershell
cd .\03-landmark-campus-panorama
```

Then import the module from that directory:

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
cd 03-landmark-campus-panorama
python -c "from src.panorama import stitch_files; stitch_files('assets/campus_left.jpg', 'assets/campus_right.jpg', 'outputs/campus_panorama.jpg')"
```

## Limitations

- The input photographs need sufficient overlapping visual content.
- Large viewpoint changes, moving objects, and substantial lighting differences can reduce matching accuracy.
- The current blending method uses mask-weighted averaging; it is not a full multi-band seam optimization system.
- Real campus and landmark photographs are required for meaningful real-world evaluation.

## Project Status

Implementation and automated synthetic-image tests are present. Real-world evaluation with campus photographs is a separate validation step.


## HPatches real-image homography benchmark

The branch includes an acquisition adapter for the [HPatches full image sequences](https://github.com/hpatches/hpatches-dataset), a 1.3 GB archive with 116 illumination/viewpoint scenes, six images per scene, and five ground-truth homographies per scene. The adapter selects a balanced subset of scenes, preserves all five pairs from each scene in one split, and creates the existing pair-manifest format.

Download a 50-scene subset, prepare scene-disjoint manifests, and evaluate the existing SIFT/ORB + RANSAC homography estimator:

```powershell
python .\03-landmark-campus-panorama\prepare_hpatches.py --output .\03-landmark-campus-panorama\data\hpatches --max-sequences 50
python .\03-landmark-campus-panorama\prepare_pairs.py --annotations .\03-landmark-campus-panorama\data\hpatches\pairs.csv --root .\03-landmark-campus-panorama\data\hpatches --output .\outputs\hpatches_manifest
python .\03-landmark-campus-panorama\evaluate_hpatches.py --manifest .\outputs\hpatches_manifest\test.jsonl --root .\03-landmark-campus-panorama\data\hpatches --output .\outputs\hpatches_evaluation.json
```

The evaluator compares the estimated target-to-reference homography with the inverse of the provider's reference-to-target ground truth and reports corner reprojection error, estimation success, and RANSAC inlier ratio.

**Limitations:** this evaluates matching and homography geometry, not seam quality or panorama aesthetics. HPatches scenes are planar-dominant and are not Egyptian campus imagery. The dataset repository is MIT-licensed, but the underlying photographs originate from multiple sources and retain their source-specific rights; downloaded images are not committed or redistributed.


### First HPatches run

The first 50-scene run prepared 250 pairs and evaluated 40 held-out pairs. All 40 produced a homography. A minimum 8-inlier / 0.35-inlier-ratio gate accepted 35 pairs. On accepted pairs, median corner reprojection error was 0.74 px, mean 32.86 px, and 74.3% were below 1% of the reference-image diagonal. Large outliers remain, so the result is not a claim of uniformly reliable stitching.
