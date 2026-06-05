#!/usr/bin/env python3
"""
Train a YOLO11 pedestrian detector on this repository's KAIST-style dataset.

What this script does:
1) Builds YOLO-compatible split txt files from dataset/ImageSets/*.txt
2) Writes a YOLO11 data yaml
3) Launches Ultralytics YOLO training
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import yaml


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 for pedestrian detection")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO11 model or weights path")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device, e.g. 0 or 0,1 or cpu")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--project", type=str, default="runs/yolo11", help="Output project directory")
    parser.add_argument("--name", type=str, default="kaist_pedestrian", help="Run name")
    parser.add_argument("--dataset-dir", type=str, default="dataset", help="Dataset root directory")
    parser.add_argument(
        "--data-yaml",
        type=str,
        default="data/kaist_pedestrian_yolo11.yaml",
        help="Output data yaml path",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only prepare split txt + data yaml, do not start training",
    )
    return parser.parse_args()


def _resolve_image_path(images_dir: Path, stem: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate.resolve()
    return None


def _read_stems(split_file: Path) -> List[str]:
    stems: List[str] = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if item:
            stems.append(item)
    return stems


def _write_image_list(images_dir: Path, split_file: Path, out_file: Path, repo_root: Path) -> int:
    stems = _read_stems(split_file)
    paths: List[str] = []
    missing = 0

    for stem in stems:
        image_path = _resolve_image_path(images_dir, stem)
        if image_path is None:
            missing += 1
            continue
        paths.append(image_path.relative_to(repo_root).as_posix())

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(paths) + ("\n" if paths else ""), encoding="utf-8")

    if missing > 0:
        print(f"[WARN] {split_file.name}: skipped {missing} ids because images were not found")
    print(f"[OK] {out_file.as_posix()} -> {len(paths)} images")
    return len(paths)


def _build_yaml(yaml_path: Path, train_txt: Path, val_txt: Path, test_txt: Path) -> None:
    # Ultralytics resolves relative paths from the yaml file directory, not repo root.
    yaml_dir = yaml_path.parent.resolve()

    def rel_from_yaml(path: Path) -> str:
        return Path(os.path.relpath(path.resolve(), yaml_dir)).as_posix()

    payload = {
        "train": rel_from_yaml(train_txt),
        "val": rel_from_yaml(val_txt),
        "test": rel_from_yaml(test_txt),
        "nc": 1,
        "names": ["pedestrian"],
    }
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=False)
    print(f"[OK] Wrote data yaml: {yaml_path.as_posix()}")


def prepare_dataset_files(repo_root: Path, dataset_dir_arg: str, data_yaml_arg: str) -> Path:
    dataset_dir = Path(dataset_dir_arg)
    if not dataset_dir.is_absolute():
        dataset_dir = (repo_root / dataset_dir).resolve()

    images_dir = dataset_dir / "images"
    split_dir = dataset_dir / "ImageSets"

    required = [
        images_dir,
        split_dir / "train.txt",
        split_dir / "val.txt",
        split_dir / "test.txt",
    ]
    for item in required:
        if not item.exists():
            raise FileNotFoundError(f"Required path not found: {item}")

    train_images_txt = split_dir / "train_images.txt"
    val_images_txt = split_dir / "val_images.txt"
    test_images_txt = split_dir / "test_images.txt"

    _write_image_list(images_dir, split_dir / "train.txt", train_images_txt, repo_root)
    _write_image_list(images_dir, split_dir / "val.txt", val_images_txt, repo_root)
    _write_image_list(images_dir, split_dir / "test.txt", test_images_txt, repo_root)

    data_yaml = Path(data_yaml_arg)
    if not data_yaml.is_absolute():
        data_yaml = (repo_root / data_yaml).resolve()
    _build_yaml(data_yaml, train_images_txt, val_images_txt, test_images_txt)
    return data_yaml


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    data_yaml = prepare_dataset_files(repo_root, args.dataset_dir, args.data_yaml)

    if args.prepare_only:
        print("[INFO] Preparation completed. Skip training because --prepare-only was set.")
        return

    # Import lazily so the file generation still works even if ultralytics is missing.
    from ultralytics import YOLO

    print(f"[INFO] Training with model={args.model}, data={data_yaml.as_posix()}")
    model = YOLO(args.model)
    model.train(
        data=data_yaml.as_posix(),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
