#!/usr/bin/env python3
"""
Run trajectory prediction pipeline for 4 YOLO11 pedestrian detection methods:
1) single
2) single_kd
3) multimodal
4) multimodal_kd

Each method runs:
  detection -> trajectory data generation -> trajectory training -> evaluation
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run trajectory prediction for 4 YOLO11 methods")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable")
    parser.add_argument("--project", type=str, default="runs/yolo11_trajectory_four", help="Output root")

    # Detection weights for 4 methods
    parser.add_argument(
        "--single-weights",
        type=str,
        default="runs/yolo11_four/exp1_single_yolo112/weights/best.pt",
        help="Single-modal detector weights",
    )
    parser.add_argument(
        "--single-kd-weights",
        type=str,
        default="runs/yolo11_four/exp2_single_kd_yolo112/weights/best.pt",
        help="Single-modal KD detector weights",
    )
    parser.add_argument(
        "--multimodal-weights",
        type=str,
        default="runs/yolo11_four/exp3_multimodal_yolo112/weights/best.pt",
        help="Multimodal detector weights",
    )
    parser.add_argument(
        "--multimodal-kd-weights",
        type=str,
        default="runs/yolo11_four/exp4_multimodal_kd_yolo11_os32/weights/best.pt",
        help="Multimodal KD detector weights",
    )

    # Dataset paths
    parser.add_argument("--single-images-dir", type=str, default="dataset/images", help="RGB images directory")
    parser.add_argument(
        "--multimodal-images-dir",
        type=str,
        default="dataset_yolo11_multimodal/images",
        help="Fused multimodal images directory",
    )
    parser.add_argument("--train-list", type=str, default="dataset/ImageSets/train.txt", help="Train split list")
    parser.add_argument("--val-list", type=str, default="dataset/ImageSets/val.txt", help="Val split list")

    # Detection params
    parser.add_argument("--imgsz", type=int, default=640, help="Detection image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="Detection NMS IoU")
    parser.add_argument("--device", type=str, default="0", help="CUDA device, e.g. 0 or cpu")

    # Trajectory train params
    parser.add_argument("--epochs", type=int, default=80, help="Trajectory epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Trajectory batch size")
    parser.add_argument("--obs-len", type=int, default=8, help="Observed trajectory length")
    parser.add_argument("--pred-len", type=int, default=12, help="Predicted trajectory length")
    parser.add_argument("--hidden-size", type=int, default=128, help="Trajectory model hidden size")
    parser.add_argument("--embedding-size", type=int, default=64, help="Trajectory model embedding size")
    parser.add_argument("--lr", type=float, default=0.001, help="Trajectory learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Trajectory weight decay")
    parser.add_argument(
        "--train-sample-ratio",
        type=float,
        default=1.0,
        help="Use only this ratio of trajectory train samples for speed (0,1].",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="Upper bound of trajectory train samples (0 means no limit).",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=42,
        help="Random seed used for trajectory train subsampling.",
    )

    parser.add_argument("--skip-existing", action="store_true", help="Skip a stage if expected output exists")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    return parser.parse_args()


def _resolve_path(repo_root: Path, p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = (repo_root / path).resolve()
    return path


def _run(cmd: List[str], dry_run: bool) -> None:
    print("\n[RUN] " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def _has_txt_files(path: Path) -> bool:
    return path.exists() and any(path.glob("*.txt"))


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    project = _resolve_path(repo_root, args.project)
    project.mkdir(parents=True, exist_ok=True)

    detect_script = repo_root / "tools" / "detect_pedestrian_yolo11.py"
    traj_gen_script = repo_root / "generate_trajectory_data.py"
    traj_train_script = repo_root / "trajectory_prediction" / "train.py"
    traj_eval_script = repo_root / "trajectory_prediction" / "evaluate.py"
    for p in [detect_script, traj_gen_script, traj_train_script, traj_eval_script]:
        if not p.exists():
            raise FileNotFoundError(f"Required script not found: {p}")

    train_list = _resolve_path(repo_root, args.train_list)
    val_list = _resolve_path(repo_root, args.val_list)
    if not train_list.exists():
        raise FileNotFoundError(f"Train list not found: {train_list}")
    if not val_list.exists():
        raise FileNotFoundError(f"Val list not found: {val_list}")

    methods: List[Dict[str, str]] = [
        {
            "key": "single",
            "weights": args.single_weights,
            "images_dir": args.single_images_dir,
        },
        {
            "key": "single_kd",
            "weights": args.single_kd_weights,
            "images_dir": args.single_images_dir,
        },
        {
            "key": "multimodal",
            "weights": args.multimodal_weights,
            "images_dir": args.multimodal_images_dir,
        },
        {
            "key": "multimodal_kd",
            "weights": args.multimodal_kd_weights,
            "images_dir": args.multimodal_images_dir,
        },
    ]

    summary: Dict[str, Dict[str, str]] = {}

    for method in methods:
        key = method["key"]
        weights = _resolve_path(repo_root, method["weights"])
        images_dir = _resolve_path(repo_root, method["images_dir"])

        if not weights.exists():
            raise FileNotFoundError(f"[{key}] weights not found: {weights}")
        if not images_dir.exists():
            raise FileNotFoundError(f"[{key}] images dir not found: {images_dir}")

        detect_project = project / "detections"
        detect_name = key
        detect_labels_dir = detect_project / detect_name / "labels"

        traj_root = project / "trajectories" / key
        traj_train_dir = traj_root / "train"
        traj_val_dir = traj_root / "val"

        model_dir = project / "trajectory_models" / key
        model_best = model_dir / "best.pt"

        eval_dir = project / "trajectory_eval" / key
        eval_json = eval_dir / "results.json"

        print(f"\n========== [{key}] ==========")

        # 1) detection
        if args.skip_existing and _has_txt_files(detect_labels_dir):
            print(f"[SKIP] detection labels exist: {detect_labels_dir}")
        else:
            cmd_detect = [
                args.python,
                str(detect_script),
                "--weights",
                str(weights),
                "--source",
                str(images_dir),
                "--imgsz",
                str(args.imgsz),
                "--conf",
                str(args.conf),
                "--iou",
                str(args.iou),
                "--device",
                args.device,
                "--project",
                str(detect_project),
                "--name",
                detect_name,
                "--exist-ok",
            ]
            _run(cmd_detect, args.dry_run)

        # 2) trajectory generation
        traj_ready = (traj_train_dir / "trajectories.txt").exists() and (traj_val_dir / "trajectories.txt").exists()
        if args.skip_existing and traj_ready:
            print(f"[SKIP] trajectory data exists: {traj_root}")
        else:
            cmd_traj = [
                args.python,
                str(traj_gen_script),
                "--labels-dir",
                str(detect_labels_dir),
                "--images-dir",
                str(images_dir),
                "--train-list",
                str(train_list),
                "--val-list",
                str(val_list),
                "--output-dir",
                str(traj_root),
            ]
            _run(cmd_traj, args.dry_run)

        # 3) trajectory training
        if args.skip_existing and model_best.exists():
            print(f"[SKIP] trajectory model exists: {model_best}")
        else:
            cmd_train = [
                args.python,
                str(traj_train_script),
                "--train-data",
                str(traj_train_dir),
                "--val-data",
                str(traj_val_dir),
                "--obs-len",
                str(args.obs_len),
                "--pred-len",
                str(args.pred_len),
                "--hidden-size",
                str(args.hidden_size),
                "--embedding-size",
                str(args.embedding_size),
                "--batch-size",
                str(args.batch_size),
                "--epochs",
                str(args.epochs),
                "--lr",
                str(args.lr),
                "--weight-decay",
                str(args.weight_decay),
                "--train-sample-ratio",
                str(args.train_sample_ratio),
                "--max-train-samples",
                str(args.max_train_samples),
                "--subset-seed",
                str(args.subset_seed),
                "--save-dir",
                str(model_dir),
            ]
            _run(cmd_train, args.dry_run)

        # 4) evaluation
        if args.skip_existing and eval_json.exists():
            print(f"[SKIP] eval result exists: {eval_json}")
        else:
            cmd_eval = [
                args.python,
                str(traj_eval_script),
                "--test-data",
                str(traj_val_dir),
                "--weights",
                str(model_best),
                "--obs-len",
                str(args.obs_len),
                "--pred-len",
                str(args.pred_len),
                "--hidden-size",
                str(args.hidden_size),
                "--embedding-size",
                str(args.embedding_size),
                "--batch-size",
                str(args.batch_size),
                "--save-results",
                "--output-dir",
                str(eval_dir),
            ]
            _run(cmd_eval, args.dry_run)

        summary[key] = {
            "det_labels": str(detect_labels_dir),
            "traj_train": str(traj_train_dir / "trajectories.txt"),
            "traj_val": str(traj_val_dir / "trajectories.txt"),
            "model": str(model_best),
            "eval": str(eval_json),
        }

    summary_path = project / "trajectory_four_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[OK] All four trajectory pipelines finished.")
    print(f"[INFO] Summary: {summary_path}")


if __name__ == "__main__":
    main()
