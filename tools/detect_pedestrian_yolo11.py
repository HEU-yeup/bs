#!/usr/bin/env python3
"""Run YOLO11 pedestrian inference and save results."""

from __future__ import annotations

import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO11 pedestrian detection")
    parser.add_argument("--weights", type=str, required=True, help="Trained YOLO11 weights, e.g. best.pt")
    parser.add_argument("--source", type=str, default="dataset/images", help="Image/video/folder path")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="0", help="CUDA device or cpu")
    parser.add_argument("--project", type=str, default="runs/yolo11_detect", help="Output project directory")
    parser.add_argument("--name", type=str, default="pedestrian", help="Run name")
    parser.add_argument("--exist-ok", action="store_true", help="Reuse existing run directory if it exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        classes=[0],  # class 0: pedestrian
        save=True,
        save_txt=True,
        save_conf=True,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
    )


if __name__ == "__main__":
    main()
