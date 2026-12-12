from types import SimpleNamespace

import numpy as np
from PIL import Image

from prepare_medmnist import export_split


def test_export_split_writes_rgb_images_into_class_folders(tmp_path):
    dataset = SimpleNamespace(
        imgs=np.array(
            [
                np.zeros((28, 28), dtype=np.uint8),
                np.full((28, 28), 255, dtype=np.uint8),
            ]
        ),
        labels=np.array([[0], [1]]),
    )

    count = export_split(
        dataset=dataset,
        split_name="train",
        class_names={"0": "normal", "1": "pneumonia"},
        output_root=tmp_path,
    )

    assert count == 2

    normal_path = tmp_path / "train" / "normal" / "train_000000.png"
    pneumonia_path = tmp_path / "train" / "pneumonia" / "train_000001.png"

    assert normal_path.is_file()
    assert pneumonia_path.is_file()

    with Image.open(normal_path) as image:
        assert image.mode == "RGB"
        assert image.size == (28, 28)


def test_export_split_rejects_unknown_label(tmp_path):
    dataset = SimpleNamespace(
        imgs=np.zeros((1, 28, 28), dtype=np.uint8),
        labels=np.array([[2]]),
    )

    try:
        export_split(
            dataset=dataset,
            split_name="test",
            class_names={"0": "normal", "1": "pneumonia"},
            output_root=tmp_path,
        )
    except ValueError as error:
        assert "Unexpected label" in str(error)
    else:
        raise AssertionError("Unknown labels must be rejected.")
