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
    real_001.jpg
  fake/
    fake_001.jpg
```

Each class needs at least three images for the simple split helper. For video datasets, split videos by source first, then extract frames into the appropriate class/split folders. The helper below is image-level only and is not safe for splitting frames from the same videos.

```powershell
python .\15-deepfake-face-swap-detector\prepare_dataset.py --dataset .\15-deepfake-face-swap-detector\data\deepfake_frames --output .\15-deepfake-face-swap-detector\data\manifests
```

The CSV format is `image_path,label`, with labels `real` or `fake`. Paths may be absolute or relative to `--dataset-root`.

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
