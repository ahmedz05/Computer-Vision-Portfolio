# Medical Imaging Classification — Experiment Report

## Dataset
- Dataset: PneumoniaMNIST
- Source: MedMNIST
- Total images: 5,856
- Classes: Normal, Pneumonia
- Training images: 4,708
- Validation images: 524
- Test images: 624

## Test Results

| Metric | Score |
|---|---:|
| Accuracy | 88.46% |
| Macro Precision | 88.58% |
| Macro Recall | 86.58% |
| Macro F1 | 87.39% |
| Weighted F1 | 88.31% |

## Per-Class Results

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Normal | 88.94% | 79.06% | 83.71% |
| Pneumonia | 88.22% | 94.10% | 91.07% |

## Confusion Matrix

| Actual / Predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | 185 | 49 |
| Pneumonia | 23 | 367 |

## Analysis
The model achieved 88.46% accuracy on the held-out test split.
Pneumonia recall was higher than normal recall, indicating differences
in classification performance between the two classes.

The model incorrectly classified 49 normal images as pneumonia
and missed 23 pneumonia images.

## Limitations
- PneumoniaMNIST is a relatively small educational benchmark.
- Images are resized versions of the original dataset images.
- Results do not establish clinical diagnostic performance.
- Results should not be interpreted as evidence of suitability
  for medical screening or patient care.
- Further testing on independent datasets is required.

## Generated Artifacts
- outputs/evaluation_metrics.json
- outputs/confusion_matrix.png
- models/best_model.pt
