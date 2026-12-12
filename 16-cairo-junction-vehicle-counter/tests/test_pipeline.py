import numpy as np

from traffic_vision.counter import LineCounter
from traffic_vision.pipeline import annotate_frame


def test_annotation_preserves_frame_dimensions():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    counter = LineCounter()
    result = annotate_frame(frame, [], [], counter)

    assert result.shape == frame.shape
    assert result.dtype == frame.dtype