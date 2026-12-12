
import pytest
import torch

from crop_ocr.recognition import greedy_decode


def test_greedy_decode():
    # Sequence: blank, ا, ا, blank, ب, ب
    logits = torch.full((6, 3), -10.0)

    for time, index in enumerate([0, 1, 1, 0, 2, 2]):
        logits[time, index] = 10.0

    result = greedy_decode(
        logits,
        {1: "ا", 2: "ب"},
    )

    assert result == "اب"


def test_greedy_decode_rejects_invalid_shape():
    with pytest.raises(ValueError):
        greedy_decode(
            torch.randn(2, 3, 4),
            {1: "ا"},
        )
