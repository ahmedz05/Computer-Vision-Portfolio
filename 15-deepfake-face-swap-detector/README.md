# Project 15 — Deepfake / Face-Swap Frame Detector

A PyTorch computer-vision project for binary real/fake image classification and sampled-frame video analysis. The model uses MobileNetV3-Small and reports class probabilities. Video predictions aggregate sampled frame-level fake probabilities.

## Scope and limitations

- This is a research/portfolio baseline, not a forensic authenticity guarantee.
- It does not prove that a video is real or fake; compression, unseen generators, lighting, and dataset bias can affect results.
- It does not currently perform face detection/alignment. It classifies the supplied frame as a whole.
- Use source-video-separated train/validation/test sets. Never place frames from the same source video in different splits; doing so causes severe data leakage.
- Do not report accuracy until a real, licensed dataset has been trained and evaluated.

## Setup (Windows PowerShell)

```powershell
cd D:\Projects\Computer-Vision-Portfolio
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\15-deepfake-face-swap-detector\requirements.txt
```

## Dataset layout

Prepare extracted frames or still images in this structure:

```text
15-deepfake-face-swap-detector/data/deepfake_frames/
  real/
    source_video_001/
      frame_000001.jpg
      frame_000002.jpg
    source_video_002/
      frame_000001.jpg
  fake/
    source_video_101/
      frame_000001.jpg
    source_video_102/
      frame_000001.jpg
```

Each immediate subdirectory under `real/` or `fake/` must represent a source-video ID. If a manipulated clip is derived from an original real video, use the **same source-video ID folder name** under both classes. The preparation script merges matching IDs across labels and assigns the combined group to exactly one split. It rejects flat class directories. Each class needs at least three distinct source-video IDs. If provider metadata identifies related clips under different names, normalize them to the same source ID before running the splitter.

```powershell
python .\15-deepfake-face-swap-detector\prepare_dataset.py --dataset .\15-deepfake-face-swap-detector\data\deepfake_frames --output .\15-deepfake-face-swap-detector\data\manifests
```

The CSV format is `image_path,label,source_video_id`, with labels `real` or `fake`. The training loader reads the required `image_path,label` columns and safely ignores the additional source-video audit column. The preparation step also writes `DATASET_SPLIT_CARD.json` with the video IDs and per-split counts.

## Train

```powershell
python .\15-deepfake-face-swap-detector\train.py --train-csv .\15-deepfake-face-swap-detector\data\manifests\train.csv --val-csv .\15-deepfake-face-swap-detector\data\manifests\val.csv --epochs 10 --batch-size 16 --output .\15-deepfake-face-swap-detector\models\deepfake_mobilenetv3.pth
```

Add `--pretrained` to initialize MobileNetV3-Small from ImageNet weights; this may download weights if they are not cached. CPU is supported. `--device auto` selects CUDA when available and otherwise CPU.

## Evaluate

```powershell
python .\15-deepfake-face-swap-detector\evaluate.py --test-csv .\15-deepfake-face-swap-detector\data\manifests\test.csv --checkpoint .\15-deepfake-face-swap-detector\models\deepfake_mobilenetv3.pth
```

Outputs accuracy, fake-class precision/recall/F1 and a 2x2 confusion matrix.

## Predict an image or video

```powershell
python .\15-deepfake-face-swap-detector\predict.py .\path\to\image.jpg --checkpoint .\15-deepfake-face-swap-detector\models\deepfake_mobilenetv3.pth
python .\15-deepfake-face-swap-detector\predict.py .\path\to\video.mp4 --checkpoint .\15-deepfake-face-swap-detector\models\deepfake_mobilenetv3.pth --frame-interval 15 --max-frames 100
```

## Extract frames manually

```powershell
python .\15-deepfake-face-swap-detector\extract_frames.py .\path\to\video.mp4 --output .\15-deepfake-face-swap-detector\data\frames\video_001 --interval 15
```

## Tests

From the repository root:

```powershell
python -m pytest .\15-deepfake-face-swap-detector\tests -v
python -m pytest -v
```

## Suggested dataset sources

Before use, check each dataset's current terms, permitted use, and redistribution restrictions. Keep source datasets out of Git unless their licenses explicitly allow it. Prefer benchmark datasets with source-video identities and official split protocols (for example FaceForensics++ or Celeb-DF); avoid random frame-level splitting.
