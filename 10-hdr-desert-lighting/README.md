
# Project 10 — Multi-Exposure HDR Fusion for Harsh Desert Lighting

A computer vision image-processing system that combines multiple exposures of the same scene to improve visible detail in challenging lighting conditions.

The project implements two complementary approaches:

1. **Exposure fusion:** Combines image details using contrast, saturation, and well-exposedness weights.
2. **Radiance-map HDR:** Reconstructs a floating-point HDR image using exposure durations and Debevec's method, then tone-maps it for display.

## Features

- Multi-exposure image validation.
- Exposure alignment using OpenCV MTB.
- Mertens exposure fusion.
- Debevec HDR radiance-map reconstruction.
- HDR tone mapping.
- Exposure-sequence preview generation.
- PNG and HDR output files.
- JSON processing reports.
- Automated synthetic-image tests.

## Processing pipeline

1. Load a bracket of images captured at different exposure settings.
2. Validate dimensions and image formats.
3. Align the exposure sequence.
4. Generate an exposure-fused image using Mertens fusion.
5. Optionally reconstruct an HDR radiance map using exposure durations.
6. Tone-map the HDR image.
7. Save aligned exposures, previews, fused output, radiance map, and report.

## Technologies

- Python
- OpenCV
- NumPy
- pytest

## Project structure

```text
10-desert-hdr-fusion/
├── README.md
├── assets/
├── outputs/
├── src/
│   ├── __init__.py
│   └── hdr_fusion.py
└── tests/
    ├── conftest.py
    └── test_hdr_fusion.py
```

## Usage

### Exposure fusion

```python
import cv2

from src.hdr_fusion import exposure_fusion

images = [
    cv2.imread("assets/underexposed.jpg"),
    cv2.imread("assets/normal.jpg"),
    cv2.imread("assets/overexposed.jpg"),
]

fused = exposure_fusion(images)

cv2.imwrite("outputs/fused.png", fused)
```

### HDR radiance-map reconstruction

```python
import cv2

from src.hdr_fusion import (
    create_hdr_radiance_map,
    tone_map_hdr,
)

images = [
    cv2.imread("assets/underexposed.jpg"),
    cv2.imread("assets/normal.jpg"),
    cv2.imread("assets/overexposed.jpg"),
]

# Exposure durations in seconds, in the same order as the images.
exposure_times = [1 / 1000, 1 / 250, 1 / 60]

hdr = create_hdr_radiance_map(
    images,
    exposure_times,
)

display_image = tone_map_hdr(hdr)

cv2.imwrite("outputs/tone_mapped.png", display_image)
cv2.imwrite("outputs/radiance_map.hdr", hdr)
```

### Process files

```python
from src.hdr_fusion import process_files

report = process_files(
    [
        "assets/underexposed.jpg",
        "assets/normal.jpg",
        "assets/overexposed.jpg",
    ],
    "outputs",
    exposure_times=[1 / 1000, 1 / 250, 1 / 60],
)

print(report)
```

## Output files

| Output | Description |
|---|---|
| `aligned_01.png`, etc. | Aligned exposure images |
| `preview.png` | Side-by-side exposure preview |
| `fused.png` | Mertens exposure-fusion output |
| `hdr_radiance.hdr` | Floating-point HDR radiance map |
| `tone_mapped.png` | Displayable tone-mapped HDR image |
| `report.json` | Processing configuration and output metadata |

The radiance map is generated only when exposure durations are supplied.

## Limitations

- Images should depict the same scene from a fixed camera position.
- Moving objects may create ghosting or inconsistent fusion.
- MTB alignment handles exposure differences but does not solve major camera movement or parallax.
- Debevec reconstruction depends on accurate exposure durations and compatible camera response assumptions.
- Exposure fusion does not produce a physically calibrated radiance map.
- Tone mapping changes the appearance of the reconstructed radiance data for display.
- Synthetic test images validate software behavior, not real-world HDR quality.

## Testing

Run the project tests:

```powershell
python -m pytest "10-desert-hdr-fusion\tests" -v
```

Run the complete portfolio test suite:

```powershell
python -m pytest -v
```

## Future improvements

- Ghost removal for moving subjects.
- Camera response curve calibration.
- RAW image input.
- More advanced tone-mapping operators.
- Exposure-quality analysis.
- Real desert-scene evaluation using exposure-bracketed photographs.
