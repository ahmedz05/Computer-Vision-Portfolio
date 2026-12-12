
# Arabic OCR Character & Word Classifier

A deep-learning computer vision project for recognizing Arabic handwritten words from image inputs.

The system uses a Convolutional Recurrent Neural Network (CRNN) with Connectionist Temporal Classification (CTC) decoding to recognize sequences of Arabic characters without requiring explicit character-by-character segmentation.

## Overview

Arabic handwriting presents unique OCR challenges because letters can connect, change shape according to their position, and contain dots and diacritics.

Rather than treating every character as an independent image, this project learns to recognize complete word-image sequences.

## Architecture

The recognition pipeline consists of:

1. Grayscale image preprocessing and normalization.
2. CNN-based visual feature extraction.
3. Right-to-left feature sequence processing.
4. Bidirectional LSTM sequence modeling.
5. CTC-based character sequence decoding.
6. Arabic text reconstruction.

### Model components

- Convolutional layers
- Batch normalization
- ReLU activation
- Max pooling
- Bidirectional LSTM
- Fully connected classification layer
- CTC loss
- Greedy CTC decoding

## Technology

- Python
- PyTorch
- Pillow
- NumPy
- Pytest

## Project Structure

```text
14-arabic-ocr-classifier/
├── assets/dataset/
├── crop_ocr/
├── models/
├── outputs/
├── notebooks/
├── tests/
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
└── README.md
```

## Installation

From the portfolio repository root:

```powershell
python -m pip install -r .\14-arabic-ocr-classifier\requirements.txt
```

## Dataset Format

The dataset uses CSV annotation files with two columns:

```csv
image_path,text
images/sample_001.png,مرحبا
images/sample_002.png,السلام
```

Image paths are relative to the dataset directory.

Expected structure:

```text
assets/
└── dataset/
    ├── images/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

Use genuine, correctly transcribed Arabic handwriting images. Keep writers or source documents separated between training, validation, and testing wherever possible to reduce data leakage.

The dataset must have documented provenance, usage permissions, and licensing.

## Training

From the portfolio repository root:

```powershell
python .\14-arabic-ocr-classifier\train.py `
    --data-dir assets/dataset `
    --epochs 20 `
    --batch-size 16 `
    --device auto
```

The training process saves:

- `outputs/best_model.pt`
- `outputs/training_history.json`

## Prediction

Single image:

```powershell
python .\14-arabic-ocr-classifier\predict.py `
    --input assets/dataset/images/sample_001.png `
    --checkpoint outputs/best_model.pt `
    --device auto
```

Directory:

```powershell
python .\14-arabic-ocr-classifier\predict.py `
    --input assets/dataset/images `
    --checkpoint outputs/best_model.pt
```

Prediction results are saved to `outputs/predictions.json`.

## Evaluation

Run evaluation from the portfolio root:

```powershell
python .\14-arabic-ocr-classifier\evaluate.py `
    --data-dir assets/dataset `
    --checkpoint outputs/best_model.pt `
    --batch-size 16 `
    --device auto
```

The evaluation module reports:

- Character Error Rate (CER)
- Word Error Rate (WER)
- Exact transcription match accuracy

Lower CER and WER indicate better recognition performance.

The test dataset must remain separate from the training process.

## Testing

Run Project 14 tests:

```powershell
python -m pytest .\14-arabic-ocr-classifier\tests -v
```

Run the complete portfolio suite:

```powershell
python -m pytest -v
```

Synthetic test images validate implementation behavior, not real OCR accuracy.

## Limitations

- Model quality depends on dataset size and transcription accuracy.
- Unseen characters cannot be recognized.
- Diacritics require sufficient representation in training data.
- The current decoder uses greedy CTC decoding.
- Complex layouts, tables, and multi-line document structure are outside the current scope.
- Real-world recognition performance has not been established until training and testing on a genuine dataset.

## Future Development

- Arabic handwriting dataset integration.
- Language-model-assisted decoding.
- Beam search decoding.
- Diacritic recognition.
- Multi-line document recognition.
- Writer-independent evaluation.
- Explainability and error analysis.
- Deployment interface.

## Author

Ahmed Zahran
Computer Engineering Student | Software Developer

GitHub: https://github.com/ahmedz05

## Disclaimer

This is an experimental OCR system. Recognition results should be reviewed, especially for official, legal, or educational documents.

## Writer-independent dataset preparation

For genuine handwriting corpora such as KHATT, keep every writer entirely within one split. Do not randomly split individual word crops: the model can otherwise see the same writer's handwriting in both training and test data.

The repository includes a splitter for a source annotation CSV containing `image_path,text,writer_id`:

```powershell
python .\\14-arabic-ocr-classifier\\scripts\\prepare_writer_splits.py --annotations .\\14-arabic-ocr-classifier\\data\\khatt_annotations.csv --output .\\14-arabic-ocr-classifier\\data\\writer_splits --seed 42
```

The output contains `train.csv`, `val.csv`, `test.csv`, and `SPLIT_CARD.json`. The training dataset loader consumes `image_path,text`; the extra `writer_id` column is retained in the CSV for auditability and ignored by the loader.

This utility does not download KHATT, infer writer identities, or convert provider-specific annotation formats. Only use writer IDs supplied by the dataset provider. Check the provider's current access agreement and use terms before obtaining or using the corpus.

Run its tests:

```powershell
python -m pytest .\\14-arabic-ocr-classifier\\tests\\test_prepare_writer_splits.py -v
```


## SAQR Egyptian Arabic handwriting benchmark

The project includes an acquisition adapter for [SAQR](https://huggingface.co/datasets/mahmoudsalah01/SAQR), a 2,263-pair Egyptian Arabic printed/handwritten line dataset released under CC BY 4.0. The source revision is pinned in `prepare_saqr.py`.

The adapter preserves the provider's writer-independent train/validation/test partitions and verifies that pseudonymous writer IDs do not cross splits. It exports only handwritten line images and transcriptions. Demographic category labels and writer IDs are not written to disk or used for prediction.

Install the acquisition dependency and prepare the dataset:

```powershell
python -m pip install datasets
python .\14-arabic-ocr-classifier\prepare_saqr.py --output .\14-arabic-ocr-classifier\data\saqr
```

Train the existing CRNN and evaluate on the untouched writer-independent test partition:

```powershell
python .\14-arabic-ocr-classifier\train.py --data-dir data/saqr --epochs 5 --batch-size 8 --image-height 64 --image-width 1280 --device cpu
python .\14-arabic-ocr-classifier\evaluate.py --data-dir data/saqr --checkpoint outputs/best_model.pt --batch-size 8 --device cpu --output outputs/saqr_evaluation.json
```

The workflow uploads only the dataset card, training history, and aggregate CER/WER report. It does not upload the handwriting images or checkpoint. The dataset includes student handwriting; do not attempt re-identification or use it for demographic inference.
