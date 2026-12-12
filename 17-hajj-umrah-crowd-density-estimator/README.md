
# Project 17 — Hajj / Umrah Crowd Density Estimator

A computer-vision system for estimating crowd distribution and visualizing potentially congested areas in images and video.

## Features

- YOLOv8-style ONNX person detection.
- Per-frame detected-person counts.
- Configurable spatial density grid.
- Crowd heatmap generation.
- Heuristic congestion classification.
- Annotated video output.
- JSON analysis reports.
- Modular detection, density, visualization, and video-processing components.

## Installation

From the portfolio root:

```powershell
python -m pip install -r ".\17-hajj-umrah-crowd-density-estimator\requirements.txt"
```

## Usage

Provide a compatible YOLOv8 COCO ONNX model:

```powershell
python ".\17-hajj-umrah-crowd-density-estimator\analyze.py" `
  --video "path\to\crowd_video.mp4" `
  --model "path\to\yolov8n.onnx" `
  --output ".\17-hajj-umrah-crowd-density-estimator\outputs\crowd_analysis.mp4" `
  --rows 4 `
  --columns 4 `
  --cell-capacity 20
```

Add `--display` to preview the output. Press `q` to stop.

Use `--no-heatmap` to disable heatmap overlays.

## Interpretation and limitations

The detector uses the COCO person class. The project requires compatible ONNX model weights, which are not bundled.

Grid counts are based on detected bounding-box foot points. The resulting map is a relative image-space distribution, not calibrated physical density.

Congestion categories use a configurable heuristic based on the busiest grid cell. The default cell capacity is a starting parameter, not a universal safety threshold.

Occlusion, camera angle, image resolution, and dense crowds can reduce detection accuracy. Validate on representative footage with manually labelled counts before using the system for operational decisions.

This project does not identify or track individual people.

## Tests

```powershell
python -m pytest ".\17-hajj-umrah-crowd-density-estimator\tests" -v
python -m pytest -v
```

## Point-annotation manifest preparation

For a JHU-CROWD++ annotation export normalized to CSV columns `image_path,width,height,split,point_x,point_y`, convert the point rows into one image-level JSONL record. Include a blank point pair for images with no annotated heads and preserve the provider's official split.

```powershell
python ".\\17-hajj-umrah-crowd-density-estimator\\prepare_point_manifests.py" --annotations "D:\\datasets\\jhu\\points.csv" --output ".\\17-hajj-umrah-crowd-density-estimator\\data\\crowd_manifests"
```

This is a normalized CSV adapter, not a parser for every provider archive. JHU-CROWD++ terms restrict use to academic and non-commercial purposes; review the current agreement before obtaining or using it. Source: https://www.crowd-counting.com/terms-of-use.html
