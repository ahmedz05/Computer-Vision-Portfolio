# Project 17 — Hajj / Umrah Crowd Density Estimator

A computer-vision research prototype for analyzing crowd distribution in Hajj and Umrah footage. It currently combines generic YOLOv8 COCO person detection with image-space spatial grids, heatmaps, heuristic congestion labels, and annotated video output.

## Current capabilities

- YOLOv8-style ONNX person detection.
- Per-frame detected-person counts.
- Configurable spatial density grid using detected foot points.
- Crowd heatmap generation.
- Heuristic congestion classification.
- Annotated video output and JSON summaries.
- HAJJv2 frame-count evaluation harness for comparing detected counts with manually verified Hajj video annotations.

## Installation

From the portfolio root:

```powershell
python -m pip install -r ".\17-hajj-umrah-crowd-density-estimator\requirements.txt"
```

## Video analysis

```powershell
python ".\17-hajj-umrah-crowd-density-estimator\analyze.py" `
  --video "path\to\crowd_video.mp4" `
  --model "path\to\yolov8n.onnx" `
  --output ".\17-hajj-umrah-crowd-density-estimator\outputs\crowd_analysis.mp4" `
  --rows 4 `
  --columns 4 `
  --cell-capacity 20
```

Add `--display` to preview the output. Press `q` to stop. Use `--no-heatmap` to disable heatmap overlays.

## Hajj-specific real-data evaluation

The project includes an evaluation adapter for the HAJJv2-CrowdCount frame-level annotations. See [DATASET_CARD.md](DATASET_CARD.md) for source links, provenance, restrictions, local folder layout, and evaluation protocol.

After obtaining the dataset from its provider and confirming its terms, arrange videos as `data/hajjv2/videos/<video_id>.mp4` and annotation CSVs as `data/hajjv2/annotations/train_counts.csv` and `test_counts.csv`. Expected CSV columns: `video_id,time_s,gt_count`.

Run the training partition first:

```powershell
python ".\17-hajj-umrah-crowd-density-estimator\evaluate_hajjv2.py" `
  --annotations ".\17-hajj-umrah-crowd-density-estimator\data\hajjv2\annotations\train_counts.csv" `
  --video-dir ".\17-hajj-umrah-crowd-density-estimator\data\hajjv2\videos" `
  --model ".\17-hajj-umrah-crowd-density-estimator\models\yolov8n.onnx" `
  --output ".\17-hajj-umrah-crowd-density-estimator\outputs\hajjv2_train.json"
```

Select settings using training data only, then evaluate once on the held-out test partition by changing the annotation path to `test_counts.csv` and the output to `hajjv2_test.json`.

## Interpretation and limitations

The detector uses the COCO person class and is not specifically trained for Hajj/Umrah imagery. Dense scenes, severe occlusion, perspective distortion, low resolution, and similar clothing can reduce recall and cause under-counting.

Grid values are image-space counts based on detected bounding-box foot points. They are not calibrated people-per-square-metre measurements. Congestion categories use a configurable heuristic based on the busiest grid cell; the default cell capacity is a starting parameter, not a universal safety threshold.

HAJJv2 count annotations can measure frame-level count error. They do not by themselves validate region-level density, flow analysis, anomaly detection, or operational safety performance. Camera calibration and additional region/flow annotations are needed for those claims.

The system does not identify individual pilgrims. Do not use it to make autonomous safety decisions. This is an educational research prototype, not an operational safety system.

## Tests

```powershell
python -m pytest ".\17-hajj-umrah-crowd-density-estimator\tests" -v
python -m pytest -v
```
