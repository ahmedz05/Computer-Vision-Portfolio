import pytest
import torch
from PIL import Image

from medical_screening.models import build_cnn
from medical_screening.prediction import (
    create_model,
    load_model,
    preprocess_image,
    predict_tensor,
    predict_image,
    predict_batch,
)


def create_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), color=(120, 80, 40)).save(path)


def create_checkpoint(path, num_classes=2):
    model = build_cnn(num_classes)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": 1,
            "best_val_loss": 0.5,
            "class_names": ["healthy", "affected"],
        },
        path,
    )


def test_create_cnn():
    model = create_model("cnn", 2)

    assert model is not None


def test_create_resnet():
    model = create_model("resnet", 2)

    assert model is not None


def test_invalid_architecture():
    with pytest.raises(ValueError):
        create_model("invalid", 2)


def test_preprocess_image(tmp_path):
    image_path = tmp_path / "image.png"
    create_image(image_path)

    tensor, original = preprocess_image(image_path)

    assert tensor.shape == (1, 3, 224, 224)
    assert original.mode == "RGB"


def test_preprocess_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess_image(tmp_path / "missing.png")


def test_preprocess_invalid_size(tmp_path):
    image_path = tmp_path / "image.png"
    create_image(image_path)

    with pytest.raises(ValueError):
        preprocess_image(image_path, image_size=0)


def test_predict_tensor():
    model = build_cnn(2)
    image = torch.randn(1, 3, 224, 224)

    result = predict_tensor(
        model,
        image,
        ["healthy", "affected"],
        torch.device("cpu"),
    )

    assert result["predicted_class"] in ["healthy", "affected"]
    assert 0 <= result["confidence"] <= 1
    assert len(result["probabilities"]) == 2


def test_predict_tensor_rejects_multiple_images():
    model = build_cnn(2)

    with pytest.raises(ValueError):
        predict_tensor(
            model,
            torch.randn(2, 3, 224, 224),
            ["healthy", "affected"],
            torch.device("cpu"),
        )


def test_predict_tensor_rejects_class_mismatch():
    model = build_cnn(2)

    with pytest.raises(ValueError):
        predict_tensor(
            model,
            torch.randn(1, 3, 224, 224),
            ["healthy", "affected", "other"],
            torch.device("cpu"),
        )


def test_load_model(tmp_path):
    checkpoint = tmp_path / "model.pt"
    create_checkpoint(checkpoint)

    model, device = load_model(
        checkpoint,
        ["healthy", "affected"],
        device="cpu",
    )

    assert model is not None
    assert device.type == "cpu"
    assert not model.training


def test_load_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(
            tmp_path / "missing.pt",
            ["healthy", "affected"],
        )


def test_load_model_requires_classes(tmp_path):
    checkpoint = tmp_path / "model.pt"
    create_checkpoint(checkpoint)

    with pytest.raises(ValueError):
        load_model(checkpoint, [])


def test_load_model_rejects_invalid_checkpoint(tmp_path):
    checkpoint = tmp_path / "invalid.pt"
    torch.save({"wrong_key": {}}, checkpoint)

    with pytest.raises(ValueError):
        load_model(
            checkpoint,
            ["healthy", "affected"],
            device="cpu",
        )


def test_predict_image(tmp_path):
    checkpoint = tmp_path / "model.pt"
    image_path = tmp_path / "image.png"

    create_checkpoint(checkpoint)
    create_image(image_path)

    model, device = load_model(
        checkpoint,
        ["healthy", "affected"],
        device="cpu",
    )

    result = predict_image(
        model,
        image_path,
        ["healthy", "affected"],
        device,
    )

    assert result["image_path"] == str(image_path.resolve())
    assert result["predicted_class"] in ["healthy", "affected"]


def test_predict_batch(tmp_path):
    checkpoint = tmp_path / "model.pt"
    first_image = tmp_path / "first.png"
    second_image = tmp_path / "second.png"

    create_checkpoint(checkpoint)
    create_image(first_image)
    create_image(second_image)

    model, device = load_model(
        checkpoint,
        ["healthy", "affected"],
        device="cpu",
    )

    results = predict_batch(
        model,
        [first_image, second_image],
        ["healthy", "affected"],
        device,
    )

    assert len(results) == 2


def test_predict_batch_rejects_empty_list():
    with pytest.raises(ValueError):
        predict_batch(
            build_cnn(2),
            [],
            ["healthy", "affected"],
            torch.device("cpu"),
        )


def test_load_model_rejects_mismatched_checkpoint_class_order(tmp_path):
    checkpoint = tmp_path / "model.pt"
    create_checkpoint(checkpoint)

    with pytest.raises(ValueError, match="class order"):
        load_model(
            checkpoint,
            ["affected", "healthy"],
            device="cpu",
        )
