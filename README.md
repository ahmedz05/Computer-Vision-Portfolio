# Computer Vision Portfolio

A portfolio of **18 computer vision projects** built with Python, OpenCV, NumPy, and PyTorch. The projects progress from classical image processing and geometric vision to machine learning, deep learning, and video analysis.

## Portfolio at a glance

- **18 project implementations** across three tiers.
- **748 automated tests passed** in the local baseline run on commit `08c284d`. Re-run the suite after pulling the audit-fix branch.
- Synthetic fixtures and unit tests verify software behavior; they do **not** establish real-world model accuracy.
- Real-data evaluation, calibration, and model-specific validation remain explicit follow-up work where noted.

## Projects

### Tier 1 — Classical Computer Vision

| # | Project | Main techniques |
|---|---|---|
| 01 | Automatic Document & ID Scanner | Contours, quadrilateral detection, perspective correction, CLAHE |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | Canny edges, ROI masking, Hough lines |
| 03 | Landmark & Campus Panorama Stitcher | SIFT/ORB, descriptor matching, RANSAC homography, blending |
| 04 | Egyptian Currency Coin Counter & Sorter | Thresholding, morphology, contour geometry, scale calibration |
| 05 | Automated Bubble-Sheet Exam Grader | Perspective correction, thresholding, bubble fill ratios, OMR |
| 06 | Sports Court Line Detector & Top-Down Tactical View | Hough lines, geometric analysis, perspective transformation |

### Tier 2 — Applied Computer Vision

| # | Project | Main techniques |
|---|---|---|
| 07 | Smart Parking Occupancy Counter | Reference-image differencing, polygon regions, occupancy heuristics |
| 08 | Photogrammetric Fruit & Produce Sizer | Perspective rectification, planar calibration, contour measurements |
| 09 | Pilgrim ID & Luggage-Tag Rectifier | Document boundary detection, perspective correction, OCR preprocessing |
| 10 | Multi-Exposure HDR Fusion for Harsh Desert Lighting | Exposure fusion, HDR merging, tone mapping |
| 11 | Build-Your-Own ISP Demo | Demosaicing, white balance, denoising, color correction, sharpening |
| 12 | AR Museum & Campus Exhibit Guide | ORB matching, homography, image overlays |

### Tier 3 — Machine Learning & Advanced Vision

| # | Project | Main techniques |
|---|---|---|
| 13 | Egyptian Crop Leaf-Disease Classifier | CNNs, ResNet transfer learning, image classification |
| 14 | Arabic OCR Character/Word Classifier | CRNN, bidirectional LSTM, CTC sequence decoding |
| 15 | Deepfake / Face-Swap Frame Detector | MobileNetV3, binary classification, sampled-frame aggregation |
| 16 | Cairo Junction Vehicle Counter & Classifier | YOLO-style ONNX inference, centroid tracking, line crossing |
| 17 | Hajj/Umrah Crowd Density Estimator | YOLO-style person detection, spatial grid analysis, heatmaps |
| 18 | Medical Imaging Screening Classifier | CNN, ResNet transfer learning, evaluation metrics, Grad-CAM |

## Repository structure

Each numbered directory contains the implementation, tests, and project-specific documentation. Projects with machine-learning dependencies or model-specific requirements include their own `requirements.txt`.

```text
Computer-Vision-Portfolio/
├── 01-document-id-scanner/
├── 02-lane-vehicle-edge-detector/
├── 03-landmark-campus-panorama/
├── 04-egyptian-currency-coin-counter/
├── 05-bubble-sheet-exam-grader/
├── 06-sports-court-perspective/
├── 07-smart-parking-counter/
├── 08-fruit-produce-sizer/
├── 09-pilgrim-id-luggage-rectifier/
├── 10-hdr-desert-lighting/
├── 11-mini-image-signal-processor/
├── 12-ar-museum-campus-guide/
├── 13-egyptian-crop-leaf-disease-classifier/
├── 14-arabic-ocr-classifier/
├── 15-deepfake-face-swap-detector/
├── 16-cairo-junction-vehicle-counter/
├── 17-hajj-umrah-crowd-density-estimator/
├── 18-medical-imaging-screening-classifier/
├── shared/
├── tests/
├── requirements.txt
├── requirements-full.txt
└── pytest.ini
```

## Setup

Use Python 3.12 or newer with a virtual environment. On Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-full.txt
```

The full requirements file includes the dependencies needed by the deep-learning projects. If you only want to work on a specific project, install the root requirements and that project's own requirements file instead.

## Run the tests

From the repository root:

```powershell
python -m pytest -v
```

Run an individual project's tests by passing its test directory, for example:

```powershell
python -m pytest .\18-medical-imaging-screening-classifier\tests -v
```

## Validation policy

- Synthetic tests are used to verify algorithms, edge cases, data handling, and software interfaces.
- Model accuracy is reported only after training and evaluation on a documented, appropriately separated dataset.
- Video projects require representative footage and, where applicable, manually annotated ground truth.
- Calibration-dependent projects require measured references and documented calibration procedures.
- Dataset provenance, licensing, preprocessing, split strategy, metrics, and limitations must be recorded.
- Large datasets and trained weights are not committed unless their licenses and repository constraints permit it.

## Real dataset sourcing

A project-by-project register of candidate public datasets, original capture requirements, access restrictions, and real-data acceptance criteria is maintained in [DATASET_SOURCES.md](DATASET_SOURCES.md). Dataset links are acquisition leads—not proof of download, permission, or completed validation. Raw datasets remain outside Git unless redistribution is explicitly permitted.

## Current status

**Core implementations:** 18 / 18.

**Automated tests:** 748 passed in the local baseline run on commit `08c284d` (3 warnings). Re-run after applying the audit-fix branch.

**Real-world validation:** Pending for projects that require external photographs, video, calibration targets, or trained model weights.

This is an educational and engineering portfolio. In particular, the medical-imaging and crowd-analysis projects are research prototypes, not clinical or operational safety systems.


## Phase 4 — Real-Data Validation

Track dataset acquisition, integration, evaluation, licensing gates, and verified status for all 18 projects in [PHASE_4_STATUS.md](PHASE_4_STATUS.md). The [dataset source register](DATASET_SOURCES.md) is an acquisition roadmap, not evidence that a dataset has been downloaded or evaluated.

Real-data capture requirements and ground-truth schemas for projects that need physical or permission-cleared acquisition are documented in [REAL_DATA_CAPTURE_PROTOCOLS.md](REAL_DATA_CAPTURE_PROTOCOLS.md).
