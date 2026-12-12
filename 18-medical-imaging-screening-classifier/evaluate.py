import argparse
from pathlib import Path

from medical_screening.dataset_manager import scan_dataset
from medical_screening.data_pipeline import create_dataloaders
from medical_screening.evaluation import (
    evaluate_model,
    save_metrics,
    plot_confusion_matrix,
)
from medical_screening.prediction import load_model


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained medical image classifier."
    )

    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--architecture", choices=["cnn", "resnet"], default="cnn")
    parser.add_argument("--backbone", choices=["resnet18", "resnet50"], default="resnet18")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="auto")

    args = parser.parse_args()

    dataset = scan_dataset(args.data)
    loaders = create_dataloaders(
        dataset,
        image_size=args.image_size,
        batch_size=args.batch_size,
        augment_train=False,
    )

    class_names = dataset["classes"]

    model, device = load_model(
        checkpoint_path=args.checkpoint,
        class_names=class_names,
        architecture=args.architecture,
        backbone=args.backbone,
        device=args.device,
    )

    metrics = evaluate_model(
        model=model,
        loader=loaders["test"],
        class_names=class_names,
        device=device,
    )

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    save_metrics(metrics, output_dir / "evaluation_metrics.json")

    figure = plot_confusion_matrix(
        metrics,
        class_names,
        output_dir / "confusion_matrix.png",
    )

    import matplotlib.pyplot as plt
    plt.close(figure)

    print(f"Test accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Reports saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()