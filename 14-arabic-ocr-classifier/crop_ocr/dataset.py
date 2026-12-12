
import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset

DEFAULT_ARABIC_CHARACTERS = (
    "ابتثجحخدذرزسشصضطظعغفقكلمنهويىةءآأإؤئ"
    "پچژگڤڨ"
    "٠١٢٣٤٥٦٧٨٩0123456789"
    "ـًٌٍَُِّْٰ"
    " ،؛؟٫٬.:;!?-_/()[]{}\"'…"
)


from crop_ocr.preprocessing import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    preprocess_image,
    validate_text,
)


def load_annotations(csv_path):
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(f"Annotation file not found: {csv_path}")

    records = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError("CSV file is empty.")

        required = {"image_path", "text"}

        if not required.issubset(reader.fieldnames):
            raise ValueError(
                "CSV must contain image_path and text columns."
            )

        for row_number, row in enumerate(reader, start=2):
            image_path = (row.get("image_path") or "").strip()
            text = row.get("text")

            if not image_path:
                raise ValueError(
                    f"Missing image_path on CSV row {row_number}."
                )

            text = validate_text(text)

            records.append({
                "image_path": image_path,
                "text": text,
            })

    if not records:
        raise ValueError("Dataset contains no annotations.")

    return records


def build_vocabulary(texts, extra_characters=""):
    """Create a deterministic character-to-index mapping.

    Index 0 is reserved for the CTC blank token.
    """

    characters = sorted(
        {character for text in texts for character in text}
        | set(extra_characters)
    )

    if not characters:
        raise ValueError("Cannot build a vocabulary from empty text.")

    return {
        character: index + 1
        for index, character in enumerate(characters)
    }


def encode_text(text, char_to_idx):
    unknown = sorted(set(text) - set(char_to_idx))

    if unknown:
        raise ValueError(
            f"Text contains characters missing from vocabulary: {unknown}"
        )

    return [char_to_idx[character] for character in text]


def decode_indices(indices, idx_to_char, blank_index=0):
    output = []
    previous = None

    for index in indices:
        index = int(index)

        if index != blank_index and index != previous:
            if index not in idx_to_char:
                raise ValueError(f"Unknown character index: {index}")

            output.append(idx_to_char[index])

        previous = index

    return "".join(output)


class ArabicOCRDataset(Dataset):
    def __init__(
        self,
        csv_path,
        image_root,
        char_to_idx,
        image_height=DEFAULT_HEIGHT,
        image_width=DEFAULT_WIDTH,
    ):
        self.records = load_annotations(csv_path)
        self.image_root = Path(image_root).resolve()
        self.char_to_idx = dict(char_to_idx)
        self.image_height = image_height
        self.image_width = image_width

        if not self.char_to_idx:
            raise ValueError("Character vocabulary cannot be empty.")

        for record in self.records:
            encode_text(record["text"], self.char_to_idx)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        relative_path = Path(record["image_path"])

        if relative_path.is_absolute():
            raise ValueError("Dataset paths must be relative.")

        image_path = (self.image_root / relative_path).resolve()

        if not image_path.is_relative_to(self.image_root):
            raise ValueError("Image path escapes the dataset directory.")

        image = preprocess_image(
            image_path,
            image_height=self.image_height,
            image_width=self.image_width,
        )

        target = torch.tensor(
            encode_text(record["text"], self.char_to_idx),
            dtype=torch.long,
        )

        return image, target, record["text"]


def collate_batch(batch):
    images, targets, texts = zip(*batch)

    images = torch.stack(images)
    target_lengths = torch.tensor(
        [len(target) for target in targets],
        dtype=torch.long,
    )

    targets = torch.cat(targets)

    return images, targets, target_lengths, list(texts)
