
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.exhibit_recognition import (
    register_exhibit,
    recognize_exhibit,
    validate_exhibit_metadata,
)


class ExhibitDatabase:
    """Manage registered exhibit images and their searchable features."""

    def __init__(self) -> None:
        self._exhibits: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._exhibits)

    def __contains__(self, exhibit_id: str) -> bool:
        return exhibit_id in self._exhibits

    def add(
        self,
        image: np.ndarray,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Register a new exhibit."""
        validate_exhibit_metadata(metadata)

        exhibit_id = metadata["id"]

        if exhibit_id in self._exhibits:
            raise ValueError(f"Exhibit '{exhibit_id}' already exists.")

        record = register_exhibit(image, metadata)
        self._exhibits[exhibit_id] = record
        return record

    def remove(self, exhibit_id: str) -> bool:
        """Remove an exhibit. Return False if it does not exist."""
        return self._exhibits.pop(exhibit_id, None) is not None

    def get(self, exhibit_id: str) -> dict[str, Any] | None:
        """Retrieve an exhibit by its ID."""
        return self._exhibits.get(exhibit_id)

    def list_exhibits(self) -> list[dict[str, Any]]:
        """Return public metadata for every registered exhibit."""
        return [
            record["metadata"].copy()
            for record in self._exhibits.values()
        ]

    def recognize(
        self,
        query_image: np.ndarray,
        **options: Any,
    ) -> dict[str, Any]:
        """Search all registered exhibits."""
        return recognize_exhibit(
            query_image,
            list(self._exhibits.values()),
            **options,
        )

    def save(
        self,
        catalog_path: str | Path,
        image_directory: str | Path | None = None,
    ) -> None:
        """Save exhibit metadata and reference images to disk."""
        catalog_path = Path(catalog_path)
        image_directory = (
            Path(image_directory)
            if image_directory is not None
            else catalog_path.parent / "exhibit_images"
        )

        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        image_directory.mkdir(parents=True, exist_ok=True)

        entries = []

        for exhibit_id, record in self._exhibits.items():
            image = record.get("image")

            if not isinstance(image, np.ndarray):
                raise ValueError(
                    f"Exhibit '{exhibit_id}' has no stored reference image."
                )

            image_filename = f"{exhibit_id}.png"
            image_path = image_directory / image_filename

            if not cv2.imwrite(str(image_path), image):
                raise IOError(f"Could not save exhibit image: {image_path}")

            entries.append({
                "metadata": record["metadata"],
                "image": image_filename,
            })

        payload = {
            "version": 1,
            "exhibits": entries,
        }

        with catalog_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4, ensure_ascii=False)

    @classmethod
    def load(
        cls,
        catalog_path: str | Path,
        image_directory: str | Path | None = None,
    ) -> "ExhibitDatabase":
        """Load a saved catalog and rebuild its ORB features."""
        catalog_path = Path(catalog_path)

        if not catalog_path.is_file():
            raise FileNotFoundError(
                f"Exhibit catalog not found: {catalog_path}"
            )

        image_directory = (
            Path(image_directory)
            if image_directory is not None
            else catalog_path.parent / "exhibit_images"
        )

        with catalog_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise ValueError("Catalog must contain a JSON object.")

        if payload.get("version") != 1:
            raise ValueError("Unsupported exhibit catalog version.")

        entries = payload.get("exhibits")

        if not isinstance(entries, list):
            raise ValueError("Catalog exhibits must be a list.")

        database = cls()

        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Each catalog entry must be an object.")

            metadata = entry.get("metadata")
            filename = entry.get("image")

            validate_exhibit_metadata(metadata)

            if not isinstance(filename, str) or not filename:
                raise ValueError("Each exhibit must have an image filename.")

            # Only accept a filename, not an arbitrary path.
            if Path(filename).name != filename:
                raise ValueError("Invalid exhibit image filename.")

            image_path = image_directory / filename

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Exhibit reference image not found: {image_path}"
                )

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

            if image is None:
                raise ValueError(
                    f"Could not read exhibit reference image: {image_path}"
                )

            database.add(image, metadata)

        return database
