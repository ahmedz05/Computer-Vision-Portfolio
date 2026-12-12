import argparse
from torch.utils.data import DataLoader

from deepfake_detector.dataset import DeepfakeDataset, load_manifest
from deepfake_detector.training import train_model


def main():
    parser = argparse.ArgumentParser(description="Train the deepfake frame classifier")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--dataset-root", default=".")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="models/deepfake_mobilenetv3.pth")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet weights (may download weights)")
    args = parser.parse_args()
    train_records = load_manifest(args.train_csv, args.dataset_root)
    val_records = load_manifest(args.val_csv, args.dataset_root)
    train_loader = DataLoader(DeepfakeDataset(train_records), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(DeepfakeDataset(val_records), batch_size=args.batch_size, shuffle=False, num_workers=0)
    _, history = train_model(train_loader, val_loader, args.epochs, args.lr,
                             args.output, args.device, args.pretrained)
    for row in history:
        print(f"Epoch {row['epoch']}: train_loss={row['train']['loss']:.4f} "
              f"train_acc={row['train']['accuracy']:.3f} "
              f"val_loss={row['validation']['loss']:.4f} "
              f"val_acc={row['validation']['accuracy']:.3f}")
    print(f"Best checkpoint saved to: {args.output}")


if __name__ == "__main__":
    main()
