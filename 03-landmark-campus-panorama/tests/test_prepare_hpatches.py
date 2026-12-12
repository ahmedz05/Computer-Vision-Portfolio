import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_hpatches import assign_sequence_splits


def test_hpatches_splits_are_reproducible_and_include_both_sequence_types():
    names = [f"i_scene_{index}" for index in range(10)] + [
        f"v_scene_{index}" for index in range(10)
    ]
    first = assign_sequence_splits(names, seed=7)
    second = assign_sequence_splits(names, seed=7)

    assert first == second
    assert set(first.values()) == {"train", "val", "test"}
    for split in ("train", "val", "test"):
        assert any(name.startswith("i_") and value == split for name, value in first.items())
        assert any(name.startswith("v_") and value == split for name, value in first.items())


def test_hpatches_split_rejects_missing_sequence_type():
    with pytest.raises(ValueError, match="both illumination and viewpoint"):
        assign_sequence_splits([f"i_scene_{index}" for index in range(10)])
