
# Egyptian Crop Leaf-Disease Classifier

A deep-learning computer vision project for identifying crop leaf diseases from images using custom convolutional neural networks and transfer learning.

The project provides a complete machine-learning pipeline covering dataset validation, image preprocessing, model development, training, evaluation, and image-level inference.

> **Project status:** Core implementation and automated tests completed. Real-world dataset training and agricultural validation remain outstanding.

---

## 1. Project Overview

Crop diseases can significantly affect agricultural productivity. Early identification of visible disease symptoms can help support crop monitoring and agricultural decision-making.

This project explores an automated image-classification approach using deep learning to classify crop leaf images into predefined health and disease categories.

The system is designed as a modular computer vision pipeline rather than a standalone classification script.

### Main objectives

- Build a reproducible image-classification pipeline.
- Implement a custom CNN architecture.
- Apply transfer learning using ResNet architectures.
- Train and save models with checkpointing and early stopping.
- Evaluate model performance using standard classification metrics.
- Predict disease categories from individual images or image directories.
- Generate structured evaluation and prediction reports.

---

## 2. Technical Architecture

### Dataset Management
- Class-folder dataset organization.
- Image validation and corrupt-file detection.
- Duplicate-path checks.
- Stratified train, validation, and test splitting.
- Reproducible dataset manifests.

### Image Processing
- Image resizing.
- Tensor conversion.
- ImageNet normalization.
- Training-time augmentation.
- Deterministic validation and test transformations.

### Deep Learning Models

**Custom CNN**
- Convolutional feature extraction.
- Batch normalization.
- ReLU activation.
- Max pooling.
- Adaptive average pooling.
- Dropout.
- Fully connected classification layer.

**Transfer Learning**
- ResNet-18.
- ResNet-50.
- Optional pretrained ImageNet weights.
- Backbone freezing and selective fine-tuning.

### Training
- PyTorch training engine.
- AdamW optimizer.
- Learning-rate scheduling.
- Gradient clipping.
- Validation-loss monitoring.
- Early stopping.
- Best-model checkpointing.
- Training history export.

### Evaluation
- Accuracy.
- Macro precision, recall, and F1-score.
- Weighted precision, recall, and F1-score.
- Per-class classification metrics.
- Confusion matrix.
- Classification report.
- JSON evaluation report.
- Confusion-matrix visualization.

### Prediction
- Single-image inference.
- Batch image prediction.
- Top-k predictions.
- Confidence scores.
- JSON prediction reports.
- CPU and CUDA device selection.

---

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| PyTorch | Deep learning |
| TorchVision | CNN and ResNet architectures |
| NumPy | Numerical operations |
| Pillow | Image loading |
| Scikit-learn | Classification metrics |
| Matplotlib | Evaluation visualizations |
| Pytest | Automated testing |

---

## 4. Project Structure

```text
13-egyptian-crop-leaf-disease-classifier/
│
├── crop_disease/
│   ├── __init__.py
│   ├── dataset_manager.py
│   ├── data_pipeline.py
│   ├── models.py
│   ├── transfer_learning.py
│   ├── training_engine.py
│   ├── evaluation.py
│   └── prediction.py
│
├── tests/
│   ├── conftest.py
│   ├── test_dataset_manager.py
│   ├── test_data_pipeline.py
│   ├── test_models.py
│   ├── test_transfer_learning.py
│   ├── test_training_engine.py
│   ├── test_evaluation.py
│   └── test_prediction.py
│
├── predict.py
├── requirements.txt
└── README.md
```

---

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/ahmedz05/Computer-Vision-Portfolio.git
cd Computer-Vision-Portfolio
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r 13-egyptian-crop-leaf-disease-classifier/requirements.txt
```

---

## 6. Dataset Organization

The dataset manager expects a class-folder structure.

Example:

```text
assets/
└── dataset/
    ├── Tomato___healthy/
    │   ├── image_001.jpg
    │   └── image_002.jpg
    │
    ├── Tomato___Early_blight/
    │   ├── image_001.jpg
    │   └── image_002.jpg
    │
    └── Tomato___Late_blight/
        ├── image_001.jpg
        └── image_002.jpg
```

Each class directory represents one classification category.

The example class names illustrate the expected organization. They do not indicate that a real dataset has already been collected.

### Dataset requirements

A suitable dataset should:
- Have documented class labels.
- Contain genuine crop leaf images.
- Include sufficient samples per class.
- Have a documented source and license.
- Avoid duplicate or near-duplicate images across data splits.

Egyptian or locally relevant agricultural imagery is preferred for eventual regional validation.

---

## 7. Prediction

The prediction interface accepts an image or directory of images.

Example:

```powershell
python predict.py `
    --checkpoint outputs/best_model.pt `
    --input assets/test_leaf.jpg `
    --architecture resnet18 `
    --device cpu `
    --top-k 3
```

Supported architectures:
- `cnn`
- `resnet18`
- `resnet50`

Directory prediction:

```powershell
python predict.py `
    --checkpoint outputs/best_model.pt `
    --input assets/test_images `
    --architecture resnet18
```

Predictions are exported to:

```text
outputs/predictions.json
```

The checkpoint architecture must match the architecture used during training.

---

## 8. Evaluation Metrics

The evaluation module reports:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify actual class samples |
| F1-score | Balance between precision and recall |
| Confusion Matrix | Distribution of correct and incorrect classifications |

Macro metrics treat each class equally, while weighted metrics account for class support.

---

## 9. Source-Group-Aware Dataset Splits

For annotations exported from PlantVillage, PlantDoc, or a documented local collection, prepare a CSV with `image_path,label,group_id`. The `group_id` must identify the independent source unit (for example, plant, field/capture session, or original image before augmentation); do not invent IDs from filenames unless the dataset documentation supports that mapping.

```powershell
python 13-egyptian-crop-leaf-disease-classifier/prepare_group_splits.py `
    --annotations data/leaf_annotations.csv `
    --output data/leaf_group_splits
```

The script keeps each group in one split, checks that every class appears in train/validation/test, and writes a `SPLIT_CARD.json`. It does not download datasets or establish their licensing.

## 10. Testing

Run the Project 13 test suite:

```powershell
python -m pytest 13-egyptian-crop-leaf-disease-classifier/tests -v
```

Run the complete portfolio test suite from the repository root:

```powershell
python -m pytest -v
```

The current implementation has passed 578 automated tests across the portfolio.

These tests validate software behavior using unit tests and synthetic fixtures. They do not establish real-world disease-classification accuracy.

---

## 11. Current Limitations

- Real agricultural dataset integration is pending.
- Model training on genuine crop images has not yet been validated.
- No real-world accuracy benchmark is currently claimed.
- Classification results depend on dataset quality and coverage.
- The model cannot establish a confirmed agricultural diagnosis.
- Regional generalization to Egyptian farming conditions requires dedicated validation.

---

## 12. Future Development

- Integrate a documented crop-disease dataset.
- Add Egyptian crop-specific image collections.
- Train and benchmark CNN and ResNet models.
- Compare model performance across disease categories.
- Add explainability using Grad-CAM.
- Explore model calibration and uncertainty estimation.
- Optimize inference for deployment.
- Develop an interface for agricultural image analysis.

---

## 13. Author

**Ahmed Zahran**

Computer Engineering Student | Software Developer

GitHub: https://github.com/ahmedz05

---

## Disclaimer

This project is an experimental computer vision and machine-learning system. Its predictions are not a substitute for professional agricultural inspection or diagnosis.
```


## PlantDoc field-condition benchmark

A reproducible acquisition and evaluation path is included for the public [PlantDoc field-condition dataset](https://huggingface.co/datasets/geraldmc/plantdoc-full).

The pinned mirror contains 2,578 images across 28 classes. The acquisition script preserves the provider's test partition and creates a stratified validation partition only from provider training images.

Install the optional acquisition dependency:

```powershell
python -m pip install datasets
```

Download and prepare the dataset:

```powershell
python .\13-egyptian-crop-leaf-disease-classifier\prepare_plantdoc.py --output .\13-egyptian-crop-leaf-disease-classifier\data\plantdoc
```

Train the existing Project 13 CNN and evaluate on the preserved provider test partition:

```powershell
python .\13-egyptian-crop-leaf-disease-classifier\run_plantdoc_benchmark.py --manifest .\13-egyptian-crop-leaf-disease-classifier\data\plantdoc\manifest.json --output .\outputs\plantdoc --epochs 3 --batch-size 32 --image-size 128 --device cpu
```

The benchmark report, confusion matrix, and training history are saved under `outputs/plantdoc`. Raw images remain in the ignored `data/plantdoc` folder and are not committed to Git.

**Rights and domain limitations:** the curated mirror declares CC BY 4.0, but PlantDoc images were web-scraped and the mirror's declaration does not independently resolve image-level copyright for every sample. Do not redistribute the downloaded images. PlantDoc is a field-condition benchmark, not an Egyptian dataset; it cannot establish Egyptian crop or local disease performance.


### First PlantDoc run

The initial 3-epoch CPU baseline scored 9.7% accuracy and 5.4% macro-F1 on the preserved provider test split. This is not a useful final classifier. A longer rerun now uses 15 epochs, 224px inputs, class-weighted cross-entropy, and early stopping. One upstream class has only two training images and no provider test examples; that limitation is recorded in the dataset card.
