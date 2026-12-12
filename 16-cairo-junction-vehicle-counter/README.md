
# Project 16 — Cairo Junction Vehicle Counter & Classifier

A computer-vision pipeline for detecting, classifying, tracking, and counting vehicles in road-junction footage.

## Features

- YOLOv8-style ONNX vehicle detection.
- Vehicle classes: car, motorcycle, bus, truck.
- Centroid-based object tracking.
- Configurable horizontal and vertical counting lines.
- Direction-based traffic counts.
- Annotated video generation.
- JSON traffic reports.
- Modular detection, tracking, and counting components.

## Important limitations

This project requires a compatible pretrained ONNX model. Model weights are not included.

The detector expects a YOLOv8-style ONNX export with standard COCO class ordering.

The centroid tracker is a lightweight baseline. Dense traffic and heavy occlusion can cause identity switches or missed vehicles.

Counts are estimates and require validation against manually labelled junction footage.

## Installation

Run from the portfolio root:

```powershell
python -m pip install -r ".\16-cairo-junction-vehicle-counter\requirements.txt"
```

## Running

```powershell
python ".\16-cairo-junction-vehicle-counter\analyze.py" `
  --video "path\to\junction.mp4" `
  --model "path\to\yolov8n.onnx" `
  --output ".\16-cairo-junction-vehicle-counter\outputs\junction_annotated.mp4" `
  --line horizontal `
  --position 0.55 `
  --confidence 0.35
```

Add `--display` to preview the annotated video. Press `q` to stop.

## Model format

Use a YOLOv8 detection model exported to ONNX with a fixed 640 × 640 input and standard COCO class ordering.

The parser supports common raw YOLOv8 output layouts, not YOLOv5 objectness outputs or end-to-end NMS exports.

## Testing

```powershell
python -m pytest ".\16-cairo-junction-vehicle-counter\tests" -v
python -m pytest -v
```

## UA-DETRAC annotation preparation

The adapter reads the official train/test XML annotation directories and preserves their sequence-level split. It exports per-frame vehicle boxes, class labels, and track IDs to JSONL without copying raw images.

```powershell
python ".\\16-cairo-junction-vehicle-counter\\prepare_detrac.py" --dataset-root "D:\\datasets\\UA-DETRAC" --output ".\\16-cairo-junction-vehicle-counter\\data\\ua_detrac_manifests"
```

The dataset uses car, bus, van, and others categories. This conversion does not run the detector/tracker or establish Cairo performance. Source format reference: https://github.com/DerekGloudemans/UA-Detrac-utils
