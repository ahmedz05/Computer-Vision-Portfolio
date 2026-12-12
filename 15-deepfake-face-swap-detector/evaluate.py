import argparse
from torch.utils.data import DataLoader

from deepfake_detector.dataset import DeepfakeDataset, load_manifest
from deepfake_detector.evaluation import evaluate_model
from deepfake_detector.recognition import load_detector


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained deepfake classifier")
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--dataset-root", default=".")
    parser.add_argument("--checkpoint", default="models/deepfake_mobilenetv3.pth")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="outputs/test_metrics.json")
    args = parser.parse_args()
    model, device, _ = load_detector(args.checkpoint, args.device)
    records = load_manifest(args.test_csv, args.dataset_root)
    loader = DataLoader(DeepfakeDataset(records), batch_size=args.batch_size, shuffle=False, num_workers=0)
    metrics = evaluate_model(model, loader, device, args.output)
    print(metrics)
    print(f"Metrics saved to: {args.output}")


if __name__ == "__main__":
    main()
