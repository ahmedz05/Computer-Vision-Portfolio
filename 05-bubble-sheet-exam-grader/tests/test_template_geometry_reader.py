import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omr_grader import detect_answers_from_template


def test_template_geometry_reader_handles_multiple_question_columns():
    image = np.full((240, 240, 3), 255, dtype=np.uint8)
    cv2.circle(image, (70, 70), 8, (0, 0, 0), -1)
    cv2.circle(image, (170, 170), 8, (0, 0, 0), -1)
    geometry = {
        "n_questions": 2,
        "options": ["A", "B"],
        "bubble_d_mm": 5.0,
        "bubbles": {
            "q1": {"A": [0.25, 0.25], "B": [0.75, 0.25]},
            "q2": {"A": [0.25, 0.75], "B": [0.75, 0.75]},
        },
    }

    result = detect_answers_from_template(
        image,
        geometry,
        frame_width_px=200,
        frame_height_px=200,
        margin_px=20,
        scale_px_per_mm=5.0,
        fill_threshold=0.20,
    )

    assert result["answers"] == {1: "A", 2: "B"}
    assert result["measurements"][1]["status"] == "answered"
    assert result["measurements"][2]["status"] == "answered"
