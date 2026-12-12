# Dataset card — HAJJv2-CrowdCount

## Status

**Integration status: evaluation harness implemented; dataset access and model evaluation not yet completed.**

This card documents a Hajj-specific evaluation route. It does not claim that the videos have been downloaded, that redistribution is permitted, or that the model has been evaluated.

## Primary source

- Annotation repository: https://github.com/reem-8899/HAJJv2-CrowdCount
- Original dataset page: https://github.com/KAU-Smart-Crowd/HAJJv2_dataset
- Original video release linked by the annotation repository: https://github.com/KAU-Smart-Crowd/HAJJv2_dataset/releases/download/v1.0.0/HAJJv2.Dataset.rar
- Dataset research description: Alafif et al., “Hybrid Classifiers for Spatio-Temporal Abnormal Behavior Detection, Tracking, and Recognition in Massive Hajj Crowds,” *Electronics* 12(5), 1165 (2023), https://doi.org/10.3390/electronics12051165
- Annotation benchmark repository currently reports no resolved license or completed citation metadata. Obtain and review the original dataset terms and annotation repository license before use.

## Reported annotation benchmark profile

According to the annotation repository's README:

- 18 source videos: 9 training and 9 testing.
- 383 annotated frames: 216 training and 167 testing.
- Sampling rate: 1 frame per second.
- Ground-truth count range: 56–1,800 people.
- Ground truth is a manually verified total count for each sampled frame.
- Scenes include Hajj surveillance views with perspective distortion and heavy occlusion.

These are source-reported statistics, not independently verified measurements by this project.

## Intended evaluation

Use the official video-level train/test annotation CSV files without moving frames or videos between splits. Run the detector against the annotated timestamps and report:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Mean signed error (bias).
- Fraction of frames within 10% of the annotated count.
- Per-video metrics to expose camera/scene variation.

Do not randomly split adjacent frames. Do not tune thresholds against the held-out test annotations. Any model or confidence-threshold selection must use the training partition only; report the test result once after selection.

## Expected local layout

Obtain the source files from their provider and arrange them locally (do not commit videos or extracted frames):

```text
17-hajj-umrah-crowd-density-estimator/
└── data/
    └── hajjv2/
        ├── videos/
        │   ├── <video_id>.mp4
        │   └── ...
        └── annotations/
            ├── train_counts.csv
            └── test_counts.csv
```

The evaluator expects each annotation's `video_id` to match a video filename without the `.mp4` suffix and the CSV columns `video_id,time_s,gt_count`. Check the provider's actual filenames and CSV schema before running; adapt a local copy or mapping file if they differ.

## Run

From the repository root, after obtaining the source files and a compatible COCO YOLOv8 ONNX model:

```powershell
python ".\17-hajj-umrah-crowd-density-estimator\evaluate_hajjv2.py" `
  --annotations ".\17-hajj-umrah-crowd-density-estimator\data\hajjv2\annotations\test_counts.csv" `
  --video-dir ".\17-hajj-umrah-crowd-density-estimator\data\hajjv2\videos" `
  --model ".\17-hajj-umrah-crowd-density-estimator\models\yolov8n.onnx" `
  --output ".\17-hajj-umrah-crowd-density-estimator\outputs\hajjv2_test.json"
```

Run the same command with `train_counts.csv` first for development and threshold selection. Never use the test CSV to tune the detector.

## Important interpretation limits

- The current YOLO detector is a generic COCO person detector; severe occlusion and dense pilgrim scenes can cause substantial under-counting.
- This benchmark measures frame-level count error. It does not by itself validate local cell-level density, people-per-square-metre, crowd-flow prediction, anomaly detection, or operational safety alerts.
- Image-grid counts and congestion thresholds remain heuristic until a camera-specific perspective/ground-plane calibration and suitable region-level ground truth are available.
- Dataset source terms and annotation license must be checked before use, publication, or redistribution.
- This is an educational research prototype, not a safety-critical monitoring system.
