
from types import SimpleNamespace

import numpy as np
import pytest

from crowd_vision.visualization import (
    annotate_frame,
    overlay_heatmap,
)


def test_annotation_preserves_frame_shape():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)

    analysis = {"total_people": 0}

    result = annotate_frame(
        frame,
        [],
        analysis,
        "low",
    )

    assert result.shape == frame.shape
    assert result.dtype == frame.dtype


def test_overlay_preserves_dimensions():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    heatmap = np.full_like(frame, 100)

    result = overlay_heatmap(frame, heatmap, alpha=0.5)

    assert result.shape == frame.shape


def test_overlay_rejects_different_dimensions():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    heatmap = np.zeros((50, 60, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        overlay_heatmap(frame, heatmap)


def test_overlay_rejects_invalid_alpha():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        overlay_heatmap(frame, frame, alpha=1.5)
