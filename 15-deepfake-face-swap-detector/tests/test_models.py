import pytest
import torch

from deepfake_detector.models import DeepfakeCNN


def test_model_output_shape():
    model = DeepfakeCNN(pretrained=False).eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 2)


def test_model_rejects_non_rgb_input():
    model = DeepfakeCNN(pretrained=False)
    with pytest.raises(ValueError):
        model(torch.randn(1, 1, 224, 224))


def test_model_rejects_other_class_count():
    with pytest.raises(ValueError):
        DeepfakeCNN(num_classes=3)



def test_detector_loads_weights_only_checkpoint(tmp_path):
    import torch

    from deepfake_detector.recognition import load_detector

    model = DeepfakeCNN(pretrained=False)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "mobilenet_v3_small",
            "class_to_idx": {"real": 0, "fake": 1},
            "image_size": 224,
        },
        checkpoint_path,
    )

    loaded_model, device, checkpoint = load_detector(
        checkpoint_path,
        device="cpu",
    )

    assert not loaded_model.training
    assert device.type == "cpu"
    assert checkpoint["architecture"] == "mobilenet_v3_small"


def test_detector_rejects_incompatible_checkpoint_mapping(tmp_path):
    import torch

    from deepfake_detector.recognition import load_detector

    model = DeepfakeCNN(pretrained=False)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "architecture": "mobilenet_v3_small",
            "class_to_idx": {"fake": 0, "real": 1},
        },
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="class mapping"):
        load_detector(checkpoint_path, device="cpu")
