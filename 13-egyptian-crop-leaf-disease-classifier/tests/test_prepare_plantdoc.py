from pathlib import Path

from PIL import Image
import pytest

from prepare_plantdoc import build_manifest


def _samples():
    samples = []
    for label in ("Apple Scab Leaf", "Tomato Early Blight"):
        for index in range(10):
            samples.append({
                "image": Image.new("RGB", (12, 12), (index * 10, 20, 30)),
                "class_label": label,
                "split": "train",
            })
        for index in range(2):
            samples.append({
                "image": Image.new("RGB", (12, 12), (30, index * 20, 40)),
                "class_label": label,
                "split": "test",
            })
    return samples


def test_manifest_preserves_provider_test_partition(tmp_path):
    result = build_manifest(_samples(), tmp_path / "plantdoc", seed=17)
    manifest = result["manifest"]

    assert manifest["split_counts"]["test"] == 4
    assert manifest["split_counts"]["train"] + manifest["split_counts"]["validation"] == 20
    assert len(manifest["classes"]) == 2
    assert (tmp_path / "plantdoc/manifest.json").is_file()
    assert (tmp_path / "plantdoc/DATASET_CARD.json").is_file()


def test_manifest_rejects_unknown_provider_split(tmp_path):
    samples = _samples()
    samples[0]["split"] = "validation"
    with pytest.raises(ValueError, match="provider split"):
        build_manifest(samples, tmp_path / "plantdoc")


def test_manifest_rejects_missing_class_label(tmp_path):
    samples = _samples()
    samples[0]["class_label"] = ""
    with pytest.raises(ValueError, match="class_label"):
        build_manifest(samples, tmp_path / "plantdoc")
