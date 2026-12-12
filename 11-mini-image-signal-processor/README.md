
# Project 11 — Build-Your-Own ISP Demo

A configurable software Image Signal Processor (ISP) demonstrating the major stages involved in converting Bayer sensor data or an existing color image into a processed image.

## Features

- Bayer RAW demosaicing with four common Bayer patterns.
- Per-channel white balance.
- Non-local means color denoising.
- Configurable 3x3 color correction matrix.
- Gamma correction using a lookup table.
- Unsharp masking for image sharpening.
- Intermediate image outputs for every processing stage.
- JSON processing report.
- Automated tests for individual stages and pipeline integration.

## Processing Pipeline

1. Input image or Bayer RAW mosaic.
2. Demosaicing (when Bayer input is provided).
3. White balance.
4. Denoising.
5. Color correction.
6. Gamma correction.
7. Sharpening.
8. Final image and processing report.

## Project Structure

```text
11-build-your-own-isp/
├── assets/
├── outputs/
├── src/
│   ├── __init__.py
│   └── isp_pipeline.py
├── tests/
│   ├── conftest.py
│   └── test_isp_pipeline.py
└── README.md
```

## Requirements

Install the portfolio dependencies from the repository root:

```powershell
pip install -r requirements.txt
```

## Running Tests

From the portfolio root:

```powershell
python -m pytest "11-build-your-own-isp\tests" -v
```

## Processing an Image

From the portfolio root:

```python
from src.isp_pipeline import process_file

report = process_file(
    "11-build-your-own-isp/assets/input.png",
    "11-build-your-own-isp/outputs",
    white_balance_gains=(1.1, 1.0, 0.9),
    denoise_strength=5,
    gamma=2.2,
    sharpen_amount=1.0,
)

print(report)
```

For a Bayer mosaic stored as a grayscale image:

```python
report = process_file(
    "11-build-your-own-isp/assets/bayer_input.png",
    "11-build-your-own-isp/outputs",
    bayer_pattern="RGGB",
)
```

Supported Bayer patterns:

- RGGB
- BGGR
- GRBG
- GBRG

## Output Files

The pipeline saves:

- `input.png` or `demosaiced.png`
- `white_balanced.png`
- `denoised.png`
- `color_corrected.png`
- `gamma_corrected.png`
- `final.png`
- `report.json`

## Technical Notes and Limitations

- Bayer demosaicing operates on 8-bit single-channel mosaics; it does not implement a complete RAW camera file decoder.
- The white balance stage applies configurable channel gains.
- The color correction stage applies a configurable 3x3 matrix.
- The denoising stage uses OpenCV non-local means.
- Gamma correction uses a lookup table.
- Sharpening uses unsharp masking.
- The default color matrix is the identity matrix. Real camera calibration requires measured reference data.
- This project demonstrates a software ISP pipeline, not a complete hardware camera ISP.
