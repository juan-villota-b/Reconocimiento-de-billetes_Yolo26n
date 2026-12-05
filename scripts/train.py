#!/usr/bin/env python3
"""Validate the local dataset and train a reproducible YOLO baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from validate_dataset import DEFAULT_DATASET_ROOT, PROJECT_ROOT, build_dataset_config, validate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model or checkpoint")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640, help="Square training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size; use -1 for auto-batch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="Examples: cpu, 0, or 0,1; omit for Ultralytics auto-selection")
    parser.add_argument("--name", default="baseline-yolov8n-640", help="Run name under runs/")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate data and write the local YAML without importing Ultralytics or training",
    )
    args = parser.parse_args()
    for option in ("epochs", "imgsz", "seed"):
        if getattr(args, option) < 0:
            parser.error(f"--{option} must be non-negative")
    if args.epochs == 0 and not args.prepare_only:
        parser.error("--epochs must be greater than zero unless --prepare-only is used")
    if args.batch == 0 or args.batch < -1:
        parser.error("--batch must be -1 (auto) or greater than zero")
    if args.imgsz == 0:
        parser.error("--imgsz must be greater than zero")
    return args


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    errors, _ = validate_dataset(dataset_root)
    if errors:
        print("Dataset validation failed; training was not started:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    cache_dir = PROJECT_ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    config_path = cache_dir / "colombian-bills.local.yaml"
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(build_dataset_config(dataset_root), handle, sort_keys=False)
    print(f"Local dataset config: {config_path}")

    if args.prepare_only:
        print("Preparation complete; no training was started.")
        return 0

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "Ultralytics is not installed. Activate the virtual environment and run "
            "'python -m pip install -r requirements.txt'.",
            file=sys.stderr,
        )
        return 2

    train_options = {
        "data": str(config_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "deterministic": True,
        "project": str(PROJECT_ROOT / "runs"),
        "name": args.name,
    }
    if args.device:
        train_options["device"] = args.device

    model = YOLO(args.model)
    model.train(**train_options)
    best_checkpoint = Path(model.trainer.best)
    print(f"Training complete. Best checkpoint: {best_checkpoint}")
    print("Evaluate it before copying it to models/best.pt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
