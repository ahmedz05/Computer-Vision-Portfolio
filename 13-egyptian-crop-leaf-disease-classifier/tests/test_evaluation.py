
import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from crop_disease.evaluation import evaluate_model


@pytest.fixture
def class_mapping():
    return {
        "healthy": 0,
        "diseased": 1,
    }


@pytest.fixture
def sample_data():
    torch.manual_seed(42)

    images = torch.randn(12, 1, 4, 4)
    labels = (images.mean(dim=(1, 2, 3)) > 0).long()

    dataset = TensorDataset(images, labels)

    return DataLoader(dataset, batch_size=4)


@pytest.fixture
def sample_model():
    torch.manual_seed(42)

    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(16, 2),
    )


def test_successful_evaluation(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    assert result["samples_evaluated"] == 12
    assert result["number_of_classes"] == 2
    assert 0 <= result["accuracy"] <= 1
    assert result["device"] == "cpu"


def test_evaluation_returns_all_metrics(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    expected = {
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    }

    assert expected.issubset(result)


def test_metrics_are_in_valid_range(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    for metric in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ):
        assert 0 <= result[metric] <= 1


def test_confusion_matrix_shape(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    matrix = result["confusion_matrix"]

    assert len(matrix) == 2
    assert all(len(row) == 2 for row in matrix)


def test_confusion_matrix_contains_all_samples(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    total = sum(sum(row) for row in result["confusion_matrix"])

    assert total == result["samples_evaluated"]


def test_predictions_match_targets_length(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    assert len(result["predictions"]) == 12
    assert len(result["targets"]) == 12


def test_per_class_metrics_are_returned(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    assert set(result["per_class_metrics"]) == {
        "healthy",
        "diseased",
    }

    for metrics in result["per_class_metrics"].values():
        assert {
            "precision",
            "recall",
            "f1_score",
            "support",
        }.issubset(metrics)


def test_classification_report_is_returned(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    assert "healthy" in result["classification_report"]
    assert "diseased" in result["classification_report"]
    assert "macro avg" in result["classification_report"]
    assert "weighted avg" in result["classification_report"]


def test_evaluation_saves_json_report(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
        output_dir=tmp_path,
    )

    report_path = result["report_path"]

    assert report_path.is_file()

    with report_path.open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["samples_evaluated"] == 12
    assert report["class_names"] == ["healthy", "diseased"]


def test_evaluation_saves_confusion_matrix_image(
    sample_model,
    sample_data,
    class_mapping,
    tmp_path,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
        output_dir=tmp_path,
    )

    image_path = result["confusion_matrix_path"]

    assert image_path.is_file()
    assert image_path.stat().st_size > 0


def test_evaluation_does_not_update_model_weights(
    sample_model,
    sample_data,
    class_mapping,
):
    original_state = {
        name: value.clone()
        for name, value in sample_model.state_dict().items()
    }

    evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    for name, value in sample_model.state_dict().items():
        assert torch.equal(value, original_state[name])


def test_evaluation_restores_training_mode(
    sample_model,
    sample_data,
    class_mapping,
):
    sample_model.train()

    evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    assert sample_model.training is True


def test_evaluation_preserves_eval_mode(
    sample_model,
    sample_data,
    class_mapping,
):
    sample_model.eval()

    evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    assert sample_model.training is False


def test_invalid_model_raises_type_error(
    sample_data,
    class_mapping,
):
    with pytest.raises(TypeError):
        evaluate_model(
            "not a model",
            sample_data,
            class_mapping,
        )


@pytest.mark.parametrize(
    "mapping",
    [
        {},
        {"healthy": 0},
        {"healthy": 0, "diseased": 2},
        {"healthy": 0, "diseased": True},
        {"": 0, "diseased": 1},
    ],
)
def test_invalid_class_mapping_raises(
    sample_model,
    sample_data,
    mapping,
):
    with pytest.raises(ValueError):
        evaluate_model(
            sample_model,
            sample_data,
            mapping,
            device="cpu",
        )


def test_missing_loader_raises(
    sample_model,
    class_mapping,
):
    with pytest.raises(ValueError):
        evaluate_model(
            sample_model,
            None,
            class_mapping,
            device="cpu",
        )


def test_empty_loader_raises(
    sample_model,
    class_mapping,
):
    dataset = TensorDataset(
        torch.empty(0, 1, 4, 4),
        torch.empty(0, dtype=torch.long),
    )

    loader = DataLoader(dataset, batch_size=4)

    with pytest.raises(ValueError):
        evaluate_model(
            sample_model,
            loader,
            class_mapping,
            device="cpu",
        )


def test_model_output_class_mismatch_raises(
    sample_data,
    class_mapping,
):
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16, 3),
    )

    with pytest.raises(ValueError):
        evaluate_model(
            model,
            sample_data,
            class_mapping,
            device="cpu",
        )


def test_invalid_target_labels_raise(
    sample_model,
    class_mapping,
):
    images = torch.randn(4, 1, 4, 4)
    labels = torch.tensor([0, 1, 2, 0])

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=4,
    )

    with pytest.raises(ValueError):
        evaluate_model(
            sample_model,
            loader,
            class_mapping,
            device="cpu",
        )


def test_evaluation_supports_cpu_device(
    sample_model,
    sample_data,
    class_mapping,
):
    result = evaluate_model(
        sample_model,
        sample_data,
        class_mapping,
        device="cpu",
    )

    assert result["device"] == "cpu"
