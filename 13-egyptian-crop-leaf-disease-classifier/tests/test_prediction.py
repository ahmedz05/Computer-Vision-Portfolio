
import json

import pytest
import torch
from PIL import Image
from torch import nn

from crop_disease.prediction import (
    build_inference_transform,
    load_checkpoint,
    predict_batch,
    predict_image,
    save_predictions,
)


@pytest.fixture
def class_mapping():
    return {"healthy": 0, "diseased": 1}


@pytest.fixture
def sample_model():
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 16 * 16, 2),
    )


@pytest.fixture
def sample_image(tmp_path):
    path = tmp_path / "leaf.jpg"
    Image.new("RGB", (80, 60), color=(40, 150, 60)).save(path)
    return path


def test_build_inference_transform():
    transform = build_inference_transform(64)
    image = Image.new("RGB", (80, 60))

    tensor = transform(image)

    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == torch.float32


@pytest.mark.parametrize("image_size", [0, -1, True, 2.5])
def test_invalid_image_size(image_size):
    with pytest.raises(ValueError):
        build_inference_transform(image_size)


def test_successful_prediction(
    sample_model,
    sample_image,
    class_mapping,
):
    result = predict_image(
        sample_model,
        sample_image,
        class_mapping,
        device="cpu",
        image_size=16,
    )

    assert result["predicted_class"] in class_mapping
    assert 0 <= result["confidence"] <= 1
    assert result["device"] == "cpu"
    assert len(result["top_predictions"]) == 2


def test_prediction_top_k(
    sample_model,
    sample_image,
    class_mapping,
):
    result = predict_image(
        sample_model,
        sample_image,
        class_mapping,
        device="cpu",
        image_size=16,
        top_k=1,
    )

    assert len(result["top_predictions"]) == 1


def test_top_k_cannot_exceed_class_count(
    sample_model,
    sample_image,
    class_mapping,
):
    result = predict_image(
        sample_model,
        sample_image,
        class_mapping,
        device="cpu",
        image_size=16,
        top_k=10,
    )

    assert len(result["top_predictions"]) == 2


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_invalid_top_k(
    sample_model,
    sample_image,
    class_mapping,
    top_k,
):
    with pytest.raises(ValueError):
        predict_image(
            sample_model,
            sample_image,
            class_mapping,
            device="cpu",
            image_size=16,
            top_k=top_k,
        )


def test_prediction_confidences_are_probabilities(
    sample_model,
    sample_image,
    class_mapping,
):
    result = predict_image(
        sample_model,
        sample_image,
        class_mapping,
        device="cpu",
        image_size=16,
    )

    total = sum(
        item["confidence"]
        for item in result["top_predictions"]
    )

    assert total == pytest.approx(1.0, abs=1e-6)


def test_missing_image_raises(
    sample_model,
    class_mapping,
    tmp_path,
):
    with pytest.raises(FileNotFoundError):
        predict_image(
            sample_model,
            tmp_path / "missing.jpg",
            class_mapping,
            device="cpu",
        )


def test_invalid_image_raises(
    sample_model,
    class_mapping,
    tmp_path,
):
    path = tmp_path / "invalid.jpg"
    path.write_text("not an image")

    with pytest.raises(ValueError):
        predict_image(
            sample_model,
            path,
            class_mapping,
            device="cpu",
        )


def test_invalid_class_mapping_raises(
    sample_model,
    sample_image,
):
    with pytest.raises(ValueError):
        predict_image(
            sample_model,
            sample_image,
            {"healthy": 0, "diseased": 2},
            device="cpu",
        )


def test_prediction_restores_model_mode(
    sample_model,
    sample_image,
    class_mapping,
):
    sample_model.train()

    predict_image(
        sample_model,
        sample_image,
        class_mapping,
        device="cpu",
        image_size=16,
    )

    assert sample_model.training is True


def test_batch_prediction(
    sample_model,
    sample_image,
    class_mapping,
    tmp_path,
):
    second_image = tmp_path / "second.jpg"
    Image.new("RGB", (50, 50), color=(120, 80, 30)).save(second_image)

    results = predict_batch(
        sample_model,
        [sample_image, second_image],
        class_mapping,
        device="cpu",
        image_size=16,
    )

    assert len(results) == 2
    assert all("predicted_class" in item for item in results)


def test_empty_batch_raises(
    sample_model,
    class_mapping,
):
    with pytest.raises(ValueError):
        predict_batch(
            sample_model,
            [],
            class_mapping,
            device="cpu",
        )


def test_checkpoint_loading(
    sample_model,
    class_mapping,
    tmp_path,
):
    checkpoint_path = tmp_path / "best_model.pt"

    torch.save(
        {
            "model_state_dict": sample_model.state_dict(),
            "class_to_idx": class_mapping,
            "epoch": 2,
            "best_validation_loss": 0.25,
        },
        checkpoint_path,
    )

    new_model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 16 * 16, 2),
    )

    loaded_model, loaded_mapping = load_checkpoint(
        new_model,
        checkpoint_path,
        device="cpu",
    )

    assert loaded_mapping == class_mapping
    assert loaded_model.training is False

    for name, parameter in loaded_model.state_dict().items():
        assert torch.equal(
            parameter,
            sample_model.state_dict()[name],
        )


def test_missing_checkpoint_raises(
    sample_model,
    tmp_path,
):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            sample_model,
            tmp_path / "missing.pt",
            device="cpu",
        )


def test_invalid_checkpoint_raises(
    sample_model,
    tmp_path,
):
    path = tmp_path / "invalid.pt"
    torch.save({"wrong_key": {}}, path)

    with pytest.raises(ValueError):
        load_checkpoint(
            sample_model,
            path,
            device="cpu",
        )


def test_save_predictions(
    sample_model,
    sample_image,
    class_mapping,
    tmp_path,
):
    predictions = predict_batch(
        sample_model,
        [sample_image],
        class_mapping,
        device="cpu",
        image_size=16,
    )

    output_path = save_predictions(
        predictions,
        tmp_path / "reports" / "predictions.json",
    )

    assert output_path.is_file()

    with output_path.open(encoding="utf-8") as file:
        saved = json.load(file)

    assert len(saved) == 1
    assert saved[0]["predicted_class"] in class_mapping


def test_save_predictions_rejects_invalid_input(tmp_path):
    with pytest.raises(TypeError):
        save_predictions({}, tmp_path / "output.json")


def test_invalid_model_raises(
    sample_image,
    class_mapping,
):
    with pytest.raises(TypeError):
        predict_image(
            "not a model",
            sample_image,
            class_mapping,
        )
