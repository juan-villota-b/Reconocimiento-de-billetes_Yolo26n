#!/usr/bin/env python3
"""Validate the local YOLO detection dataset without modifying it."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "processed" / "billetes_det_v2"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
BOX_TOLERANCE = 1e-6  # Accommodate labels rounded to six decimal places at image edges.


def resolve_dataset_layout(dataset_root: Path) -> dict[str, tuple[str, str]]:
    """Return relative image/label directories for supported YOLO layouts."""
    if (dataset_root / "images").exists() or (dataset_root / "labels").exists():
        return {
            split: (f"images/{split}", f"labels/{split}")
            for split in ("train", "val", "test")
        }
    return {
        "train": ("train/images", "train/labels"),
        "val": ("valid/images", "valid/labels"),
        "test": ("test/images", "test/labels"),
    }


def load_class_names(dataset_root: Path) -> list[str]:
    metadata_path = dataset_root / "data.yaml"
    if not metadata_path.is_file():
        raise ValueError(f"Missing dataset metadata: {metadata_path}")

    with metadata_path.open(encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle) or {}

    names = metadata.get("names")
    if isinstance(names, dict):
        try:
            indexed_names = {int(key): value for key, value in names.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("data.yaml class names must use consecutive integer keys") from exc
        if len(indexed_names) != len(names) or sorted(indexed_names) != list(range(len(names))):
            raise ValueError("data.yaml class names must use consecutive integer keys starting at 0")
        names = [indexed_names[index] for index in range(len(names))]
    if not isinstance(names, list) or not names:
        raise ValueError("data.yaml must contain a non-empty 'names' list or mapping")

    names = [str(name) for name in names]
    declared_count = metadata.get("nc", len(names))
    if int(declared_count) != len(names):
        raise ValueError(
            f"data.yaml declares nc={declared_count}, but contains {len(names)} class names"
        )
    return names


def build_dataset_config(dataset_root: Path) -> dict:
    """Build an absolute, machine-local Ultralytics configuration."""
    config = {
        "path": str(dataset_root.resolve()),
        "names": load_class_names(dataset_root),
    }
    layout = resolve_dataset_layout(dataset_root)
    config.update({split: directories[0] for split, directories in layout.items()})
    return config


def _relative_paths(paths: list[Path], dataset_root: Path, limit: int = 10) -> str:
    shown = ", ".join(str(path.relative_to(dataset_root)) for path in paths[:limit])
    if len(paths) > limit:
        shown += f", ... ({len(paths) - limit} more)"
    return shown


def _annotation_kind(parts: list[str]) -> str:
    if len(parts) == 5:
        return "bbox"
    if len(parts) >= 7 and len(parts) % 2 == 1:
        return "polygon"
    return "invalid"


def validate_dataset(dataset_root: Path) -> tuple[list[str], dict]:
    errors: list[str] = []
    stats: dict = {"classes": [], "splits": {}}

    try:
        names = load_class_names(dataset_root)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return [str(exc)], stats

    stats["classes"] = names
    layout = resolve_dataset_layout(dataset_root)
    for split, (image_folder, label_folder) in layout.items():
        images_dir = dataset_root / image_folder
        labels_dir = dataset_root / label_folder
        if not images_dir.is_dir():
            errors.append(f"Missing image directory: {images_dir}")
            continue
        if not labels_dir.is_dir():
            errors.append(f"Missing label directory: {labels_dir}")
            continue

        image_paths = sorted(
            path
            for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        label_paths = sorted(labels_dir.rglob("*.txt"))
        images = {path.stem: path for path in image_paths}
        labels = {path.stem: path for path in label_paths}

        missing_labels = sorted(
            (images[stem] for stem in images.keys() - labels.keys()),
            key=str,
        )
        orphan_labels = sorted(
            (labels[stem] for stem in labels.keys() - images.keys()),
            key=str,
        )
        if missing_labels:
            errors.append(
                f"{split}: {len(missing_labels)} images without labels: "
                + _relative_paths(missing_labels, dataset_root)
            )
        if orphan_labels:
            errors.append(
                f"{split}: {len(orphan_labels)} labels without images: "
                + _relative_paths(orphan_labels, dataset_root)
            )

        class_counts: Counter[int] = Counter()
        format_counts: Counter[str] = Counter()
        object_count = 0
        for label_path in label_paths:
            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                errors.append(f"Cannot read {label_path}: {exc}")
                continue

            annotation_rows = [
                (line_number, line.split())
                for line_number, line in enumerate(lines, start=1)
                if line.strip()
            ]
            row_kinds = {_annotation_kind(parts) for _, parts in annotation_rows}
            if {"bbox", "polygon"} <= row_kinds:
                errors.append(
                    f"{label_path.relative_to(dataset_root)}: mixes bbox and polygon rows; "
                    "convert polygons to boxes before detection training"
                )
                continue

            for line_number, parts in annotation_rows:
                location = f"{label_path.relative_to(dataset_root)}:{line_number}"
                kind = _annotation_kind(parts)
                if kind == "invalid":
                    errors.append(
                        f"{location}: expected 5 bbox values or a class with at least 3 polygon points; "
                        f"found {len(parts)} values"
                    )
                    continue
                try:
                    class_id = int(parts[0])
                    coordinates = [float(value) for value in parts[1:]]
                except ValueError:
                    errors.append(f"{location}: class ID must be an integer and coordinates numeric")
                    continue
                if not 0 <= class_id < len(names):
                    errors.append(f"{location}: class ID {class_id} is outside 0..{len(names) - 1}")
                    continue
                if not all(math.isfinite(value) for value in coordinates):
                    errors.append(f"{location}: annotation contains a non-finite value")
                    continue
                if not all(0.0 <= value <= 1.0 for value in coordinates):
                    errors.append(f"{location}: normalized coordinates must be within [0, 1]")
                    continue

                if kind == "bbox":
                    x_center, y_center, width, height = coordinates
                    if width <= 0.0 or height <= 0.0:
                        errors.append(f"{location}: box width and height must be positive")
                        continue
                    if not (
                        -BOX_TOLERANCE <= x_center - width / 2 <= 1.0 + BOX_TOLERANCE
                        and -BOX_TOLERANCE <= x_center + width / 2 <= 1.0 + BOX_TOLERANCE
                    ):
                        errors.append(f"{location}: box exceeds horizontal image bounds")
                        continue
                    if not (
                        -BOX_TOLERANCE <= y_center - height / 2 <= 1.0 + BOX_TOLERANCE
                        and -BOX_TOLERANCE <= y_center + height / 2 <= 1.0 + BOX_TOLERANCE
                    ):
                        errors.append(f"{location}: box exceeds vertical image bounds")
                        continue
                else:
                    x_values = coordinates[0::2]
                    y_values = coordinates[1::2]
                    if max(x_values) <= min(x_values) or max(y_values) <= min(y_values):
                        errors.append(f"{location}: polygon must span a non-zero width and height")
                        continue

                object_count += 1
                class_counts[class_id] += 1
                format_counts[kind] += 1

        stats["splits"][split] = {
            "images": len(image_paths),
            "labels": len(label_paths),
            "objects": object_count,
            "bbox_objects": format_counts["bbox"],
            "polygon_objects": format_counts["polygon"],
            "class_counts": dict(sorted(class_counts.items())),
        }

    return errors, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset directory containing data.yaml and a supported YOLO layout (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    errors, stats = validate_dataset(dataset_root)

    if stats["classes"]:
        print(f"Dataset: {dataset_root}")
        print("Classes: " + ", ".join(
            f"{class_id}={name}" for class_id, name in enumerate(stats["classes"])
        ))
    for split, split_stats in stats["splits"].items():
        print(
            f"{split}: {split_stats['images']} images, "
            f"{split_stats['labels']} label files, {split_stats['objects']} objects "
            f"({split_stats['bbox_objects']} bbox, {split_stats['polygon_objects']} polygon)"
        )
        print(f"  Objects by class ID: {split_stats['class_counts']}")

    if errors:
        print("\nDataset validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print("\nDataset validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
