import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .preprocessing import preprocess_pil_image

LABEL_TO_INDEX = {"real": 0, "fake": 1}
INDEX_TO_LABEL = {value: key for key, value in LABEL_TO_INDEX.items()}


def load_manifest(csv_path: str | Path, dataset_root: str | Path = ".") -> list[dict]:
    """Load CSV rows containing image_path,label; labels must be real or fake."""
    csv_path = Path(csv_path)
    root = Path(dataset_root)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {csv_path}")
    records = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"image_path", "label"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain image_path,label columns")
        for line_number, row in enumerate(reader, start=2):
            raw_path = (row.get("image_path") or "").strip()
            raw_label = (row.get("label") or "").strip().lower()
            if not raw_path:
                raise ValueError(f"Missing image_path on CSV line {line_number}")
            if raw_label not in LABEL_TO_INDEX:
                raise ValueError(f"Invalid label {raw_label!r} on CSV line {line_number}; use real or fake")
            image_path = Path(raw_path)
            if not image_path.is_absolute():
                image_path = root / image_path
            if not image_path.is_file():
                raise FileNotFoundError(f"Image from CSV line {line_number} not found: {image_path}")
            records.append({"image_path": image_path, "label": LABEL_TO_INDEX[raw_label]})
    if not records:
        raise ValueError(f"Manifest contains no samples: {csv_path}")
    return records


class DeepfakeDataset(Dataset):
    def __init__(self, records: list[dict], image_size: int = 224):
        if not records:
            raise ValueError("records cannot be empty")
        self.records = records
        self.image_size = image_size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        try:
            with Image.open(record["image_path"]) as image:
                tensor = preprocess_pil_image(image, self.image_size)
        except Exception as exc:
            raise ValueError(f"Failed to load sample: {record['image_path']}") from exc
        return tensor, torch.tensor(record["label"], dtype=torch.long)
