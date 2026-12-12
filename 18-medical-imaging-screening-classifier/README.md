# Project 18 — Medical Imaging Screening Classifier

An educational PyTorch project for experimenting with multi-class medical-image classification. It includes a custom CNN baseline, ResNet transfer learning, dataset validation, training, evaluation, batch prediction, and Grad-CAM visualizations.

> **Important:** This is a research and learning prototype, not a medical device. It is not clinically validated and must not be used to diagnose, rule out, or make treatment decisions about any condition.

## Features

- Class-folder dataset scanning and image-integrity checks.
- Train, validation, and test split handling.
- Custom CNN and ResNet-18 / ResNet-50 architectures.
- Optional ImageNet-pretrained ResNet weights.
- Training with class weighting, learning-rate scheduling, and early stopping.
- Accuracy, macro/weighted precision, recall and F1, per-class metrics, and confusion matrix.
- Single-image and directory prediction.
- Grad-CAM heatmap generation utilities.
- Automated tests using generated sample images and synthetic tensors.

## Project structure

```text
18-medical-imaging-screening-classifier/
├── medical_screening/
│   ├── dataset_manager.py
│   ├── data_pipeline.py
│   ├── models.py
│   ├── transfer_learning.py
│   ├── training_engine.py
│   ├── evaluation.py
│   ├── prediction.py
│   └── gradcam.py
├── tests/
├── models/
├── outputs/
├── train.py
├── evaluate.py
├── predict.py
└── requirements.txt
```

## Installation

From the portfolio root:

```powershell
python -m pip install -r .\18-medical-imaging-screening-classifier\requirements.txt
```

## Dataset format

Run commands from the Project 18 directory. Arrange the dataset into three pre-separated splits. Each split must contain the same class subdirectories:

```text
data/
└── medical_images/
    ├── train/
    │   ├── class_a/
    │   └── class_b/
    ├── val/
    │   ├── class_a/
    │   └── class_b/
    └── test/
        ├── class_a/
        └── class_b/
```

The class directory names become the model's class labels. Use de-identified images and confirm the dataset license and permitted use before training.

**Split by patient or study, not randomly by individual image.** Images from the same patient, examination, or acquisition session must not leak across training, validation, and test sets. Keep the test set untouched until final evaluation.

## Training

From the project directory:

```powershell
cd .\18-medical-imaging-screening-classifier
python train.py --data .\data\medical_images --architecture cnn --epochs 20 --batch-size 16 --device auto
```

For ResNet transfer learning:

```powershell
python train.py --data .\data\medical_images --architecture resnet --backbone resnet18 --pretrained --epochs 20 --device auto
```

The training script writes the dataset manifest and class list under `outputs/`, and saves the best checkpoint to `models/best_model.pt` by default.

## Evaluation

Evaluate the held-out test split using the same architecture and backbone used for training:

```powershell
python evaluate.py --data .\data\medical_images --checkpoint .\models\best_model.pt --architecture cnn --device auto
```

For a ResNet-18 checkpoint, add `--architecture resnet --backbone resnet18`.

The evaluation report includes:

- Accuracy.
- Macro and weighted precision, recall, and F1.
- Per-class precision, recall, F1, and support.
- Confusion matrix.
- Per-sample predicted probabilities and labels.

Outputs are written to `outputs/evaluation_metrics.json` and `outputs/confusion_matrix.png`.

## Prediction

The training script writes `outputs/classes.json`. Use it to preserve the class order at inference:

```powershell
python predict.py --input .\data\sample.png --checkpoint .\models\best_model.pt --classes .\outputs\classes.json --architecture cnn --output .\outputs\predictions.json
```

For a directory, pass the directory path to `--input`.

## Real benchmark data: PneumoniaMNIST

Project 18 now includes a preparation script for the official MedMNIST PneumoniaMNIST benchmark. It downloads the benchmark through the MedMNIST API and exports its supplied train/validation/test splits into the class-folder layout expected by this project.

Install the project dependencies:

```powershell
python -m pip install -r .\18-medical-imaging-screening-classifier\requirements.txt
```

From the portfolio root, prepare the data:

```powershell
python .\18-medical-imaging-screening-classifier\prepare_medmnist.py --dataset pneumoniamnist --output .\18-medical-imaging-screening-classifier\data\medical_images
```

Then train and evaluate from the Project 18 directory:

```powershell
cd .\18-medical-imaging-screening-classifier
python train.py --data .\data\medical_images --architecture resnet --backbone resnet18 --pretrained --epochs 10 --batch-size 16 --device auto
python evaluate.py --data .\data\medical_images --checkpoint .\models\best_model.pt --architecture resnet --backbone resnet18 --device auto
```

The preparation script writes DATASET_CARD.json containing the class mapping, split counts, source, and limitations. It refuses to overwrite an existing output directory unless --force is supplied.

**Important limitations:** PneumoniaMNIST is a small educational benchmark derived from 5,856 pediatric chest X-ray images. The 224-pixel variant is still preprocessed/resized data, not original-resolution scans. The benchmark's official splits are preserved, but this does not establish independent clinical validation, patient-level generalization beyond the published benchmark, or suitability for diagnosis. Review the [MedMNIST terms and dataset details](https://medmnist.com/) and the original source terms before use or redistribution. Cite the MedMNIST v2 paper when reporting results.

## Grad-CAM

The `medical_screening.gradcam.GradCAM` utility can generate a class-specific activation heatmap from a selected convolutional layer. Select the target layer appropriate to the chosen architecture. A heatmap is a visualization of model sensitivity, not proof that the model has identified medically meaningful evidence.

## Tests

From the portfolio root:

```powershell
python -m pytest .\18-medical-imaging-screening-classifier\tests -v
```

Or run the full portfolio suite:

```powershell
python -m pytest -v
```

The tests validate software behavior with synthetic data. They do not measure clinical performance.

## Limitations and responsible use

- No real clinical performance is claimed by this repository.
- Dataset shift, class imbalance, acquisition differences, label noise, and demographic representation can materially affect results.
- Random image-level splitting can cause patient-level data leakage; use patient/study-level separation.
- Sensitivity, specificity, predictive values, calibration, confidence intervals, and external validation should be assessed before any research conclusion.
- Horizontal flips, rotations, and other augmentations must be reviewed for clinical appropriateness for the target imaging modality and labels.
- Grad-CAM visualizations are not explanations of causality and should not be interpreted as clinical evidence.
- Do not upload identifiable patient data or datasets without appropriate authorization.

## Current status

The software pipeline, model alternatives, evaluation utilities, Grad-CAM helper, and automated tests are implemented. Training and evaluation on a documented, appropriately split, licensed medical-imaging dataset remain outstanding.
