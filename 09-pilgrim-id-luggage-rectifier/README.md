
# Project 09 — Pilgrim ID & Luggage-Tag Rectifier

A computer vision system for detecting, rectifying, and enhancing photographed identification cards and luggage tags, producing clean image outputs suitable for downstream OCR.

## Features

- Automatic quadrilateral document-boundary detection.
- Manual four-corner calibration fallback.
- Perspective transformation and geometric rectification.
- Bilateral denoising and CLAHE contrast enhancement.
- Adaptive thresholding for text-oriented preprocessing.
- Annotated boundary detection.
- JSON processing reports.
- Automated synthetic-image tests.

## Processing pipeline

1. Load the photographed ID or luggage tag.
2. Detect its four-corner boundary, or provide corners manually.
3. Order the corners consistently.
4. Apply perspective correction.
5. Enhance contrast and reduce noise.
6. Generate grayscale and binary OCR-preparation images.
7. Save the rectified images and processing report.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Project structure

```text
09-pilgrim-id-luggage-rectifier/
├── README.md
├── assets/
├── outputs/
├── src/
│   ├── __init__.py
│   └── tag_rectifier.py
└── tests/
    ├── conftest.py
    └── test_tag_rectifier.py
```

## Usage

```python
import cv2

from src.tag_rectifier import analyze_document

image = cv2.imread("assets/sample_id.jpg")

result = analyze_document(image)

cv2.imwrite("outputs/rectified.png", result["rectified"])
cv2.imwrite("outputs/enhanced.png", result["enhanced"])
cv2.imwrite("outputs/ocr_binary.png", result["ocr_binary"])
cv2.imwrite("outputs/annotated.png", result["annotated"])
```

If automatic detection fails, provide four corners manually:

```python
import numpy as np

corners = np.array(
    [
        [120, 80],
        [480, 80],
        [480, 320],
        [120, 320],
    ],
    dtype=np.float32,
)

result = analyze_document(image, corners=corners)
```

## Output files

| Output | Purpose |
|---|---|
| `rectified.png` | Perspective-corrected document |
| `enhanced.png` | Denoised, contrast-enhanced document |
| `ocr_grayscale.png` | Enhanced grayscale input for OCR |
| `ocr_binary.png` | Adaptive-threshold image for OCR |
| `annotated.png` | Original image with detected boundary |
| `report.json` | Processing metadata and detected corners |

## Limitations

- Automatic detection depends on a visible document boundary and adequate contrast.
- Manual corner input is available when automatic detection fails.
- Overlapping objects, severe glare, motion blur, and folded tags can reduce accuracy.
- OCR recognition itself is not included; this project prepares images for a separate OCR engine.
- No personal identification information is extracted or stored by the processing pipeline.

## Testing

Run project tests:

```powershell
python -m pytest "09-pilgrim-id-luggage-rectifier\tests" -v
```

Run the full portfolio test suite:

```powershell
python -m pytest -v
```

## Future improvements

- Automatic orientation correction.
- QR and barcode detection.
- OCR integration with Arabic and English language support.
- Detection of multiple cards and luggage tags in one image.
- Document-quality scoring and blur detection.
- Detection of text regions and structured field extraction.
