
import csv

import pytest
import torch
from PIL import Image

from crop_ocr.dataset import (
    ArabicOCRDataset,
    DEFAULT_ARABIC_CHARACTERS,
    build_vocabulary,
    collate_batch,
    decode_indices,
    encode_text,
    load_annotations,
)


def test_build_vocabulary():
    vocabulary = build_vocabulary(["اب", "با"])

    assert set(vocabulary) == {"ا", "ب"}
    assert set(vocabulary.values()) == {1, 2}


def test_encode_and_decode():
    vocabulary = build_vocabulary(["اب"])
    reverse = {value: key for key, value in vocabulary.items()}

    encoded = encode_text("اب", vocabulary)

    assert decode_indices(encoded, reverse) == "اب"


def test_decode_removes_repeated_indices():
    assert decode_indices(
        [1, 1, 0, 1, 2, 2],
        {1: "ا", 2: "ب"},
    ) == "ااب"


def test_load_annotations(tmp_path):
    csv_path = tmp_path / "labels.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "text"],
        )
        writer.writeheader()
        writer.writerow({
            "image_path": "images/sample.png",
            "text": "مرحبا",
        })

    records = load_annotations(csv_path)

    assert len(records) == 1
    assert records[0]["text"] == "مرحبا"


def test_load_annotations_rejects_missing_columns(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("filename,label\nx.png,مرحبا\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_annotations(csv_path)


def test_dataset_and_collate(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()

    Image.new("L", (100, 50), "white").save(
        image_root / "sample.png"
    )

    csv_path = tmp_path / "labels.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "text"],
        )
        writer.writeheader()
        writer.writerow({
            "image_path": "sample.png",
            "text": "اب",
        })

    vocabulary = build_vocabulary(["اب"])

    dataset = ArabicOCRDataset(
        csv_path,
        image_root,
        vocabulary,
    )

    image, target, text = dataset[0]

    assert image.shape == (1, 64, 512)
    assert target.numel() == 2
    assert text == "اب"

    batch = collate_batch([dataset[0]])

    images, targets, lengths, texts = batch

    assert images.shape == (1, 1, 64, 512)
    assert targets.numel() == 2
    assert lengths.tolist() == [2]
    assert texts == ["اب"]


def test_dataset_rejects_unknown_character(tmp_path):
    csv_path = tmp_path / "labels.csv"

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "text"],
        )
        writer.writeheader()
        writer.writerow({
            "image_path": "sample.png",
            "text": "ب",
        })

    with pytest.raises(ValueError):
        ArabicOCRDataset(
            csv_path,
            tmp_path,
            {"ا": 1},
        )



def test_declared_arabic_alphabet_includes_digits_absent_from_training():
    vocabulary = build_vocabulary(
        ["اب"],
        extra_characters=DEFAULT_ARABIC_CHARACTERS,
    )

    assert "٧" in vocabulary
    assert "٥" in vocabulary
    assert "،" in vocabulary
