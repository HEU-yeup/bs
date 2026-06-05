#!/usr/bin/env python3
"""
Run all four YOLO11 experiments in sequence:
1) single
2) single_kd
3) multimodal
4) multimodal_kd
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all 4 YOLO11 experiments with one command")
    parser.add_argument("--python", type=str, default=sys.executable, help="Python executable")
    parser.add_argument("--project", type=str, default="runs/yolo11_four", help="Output project directory")
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Base student model")
    parser.add_argument("--teacher-model", type=str, default="yolo11s.pt", help="Teacher model architecture/weights")
    parser.add_argument(
        "--single-kd-student",
        type=str,
        default="weights/yolo11s_pruned_unstructured_0.30.pt",
        help="Single KD student checkpoint (if missing, fallback to --model)",
    )
    parser.add_argument(
        "--multimodal-kd-student",
        type=str,
        choices=["scratch", "baseline"],
        default="scratch",
        help="Student init for multimodal KD: scratch uses --model, baseline uses exp3 best.pt",
    )
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs for each experiment")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=40, help="Batch size")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--device", type=str, default="0", help="CUDA device, e.g. 0 or cpu")
    parser.add_argument("--fusion-alpha", type=float, default=0.7, help="RGB weight in RGB-thermal fusion")
    parser.add_argument("--kd-conf", type=float, default=0.40, help="Teacher confidence for pseudo labels")
    parser.add_argument("--kd-iou", type=float, default=0.60, help="Teacher NMS IoU for pseudo labels")
    parser.add_argument("--kd-merge-iou", type=float, default=0.65, help="IoU threshold for pseudo+GT merge")
    parser.add_argument("--kd-refine-iou", type=float, default=0.60, help="IoU threshold for GT refinement")
    parser.add_argument("--kd-refine-alpha", type=float, default=0.25, help="GT refinement ratio")
    parser.add_argument("--kd-oversample-changed", type=int, default=3, help="Oversample factor for KD-changed images")
    parser.add_argument("--amp", action="store_true", help="Enable AMP")
    parser.add_argument("--skip-completed", action="store_true", help="Skip run if best.pt already exists")
    parser.add_argument("--name-suffix", type=str, default="", help="Suffix added to run names")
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


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    train_script = repo_root / "tools" / "train_yolo11_four_methods.py"
    if not train_script.exists():
        raise FileNotFoundError(f"Train script not found: {train_script}")

    project = _resolve_path(repo_root, args.project)
    project.mkdir(parents=True, exist_ok=True)

    suffix = args.name_suffix
    if suffix and not suffix.startswith("_"):
        suffix = "_" + suffix
    exp1 = f"exp1_single_yolo11{suffix}"
    exp2 = f"exp2_single_kd_yolo11{suffix}"
    exp3 = f"exp3_multimodal_yolo11{suffix}"
    exp4 = f"exp4_multimodal_kd_yolo11{suffix}"

    def best_path(run_name: str) -> Path:
        return project / run_name / "weights" / "best.pt"

    def common_args(run_name: str) -> List[str]:
        out = [
            "--epochs",
            str(args.epochs),
            "--batch",
            str(args.batch),
            "--imgsz",
            str(args.imgsz),
            "--workers",
            str(args.workers),
            "--device",
            args.device,
            "--project",
            project.as_posix(),
            "--name",
            run_name,
        ]
        if args.amp:
            out.append("--amp")
        return out

    # 1) single
    if not (args.skip_completed and best_path(exp1).exists()):
        cmd1 = [
            args.python,
            str(train_script),
            "--method",
            "single",
            "--model",
            args.model,
            *common_args(exp1),
        ]
        _run(cmd1, args.dry_run)
    else:
        print(f"[SKIP] {exp1} exists: {best_path(exp1)}")

    teacher_best = best_path(exp1)
    if not args.dry_run and not teacher_best.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found after exp1: {teacher_best}")

    # 2) single_kd
    single_kd_student = _resolve_path(repo_root, args.single_kd_student)
    if not single_kd_student.exists():
        print(f"[WARN] single KD student not found, fallback to base model: {single_kd_student}")
        single_kd_student_arg = args.model
    else:
        single_kd_student_arg = single_kd_student.as_posix()

    if not (args.skip_completed and best_path(exp2).exists()):
        cmd2 = [
            args.python,
            str(train_script),
            "--method",
            "single_kd",
            "--model",
            single_kd_student_arg,
            "--teacher-model",
            args.teacher_model,
            "--teacher-weights",
            teacher_best.as_posix(),
            "--kd-merge-gt",
            "--kd-conf",
            str(args.kd_conf),
            "--kd-iou",
            str(args.kd_iou),
            "--kd-merge-iou",
            str(args.kd_merge_iou),
            "--kd-refine-gt",
            "--kd-refine-iou",
            str(args.kd_refine_iou),
            "--kd-refine-alpha",
            str(args.kd_refine_alpha),
            "--kd-oversample-changed",
            str(args.kd_oversample_changed),
            *common_args(exp2),
        ]
        _run(cmd2, args.dry_run)
    else:
        print(f"[SKIP] {exp2} exists: {best_path(exp2)}")

    # 3) multimodal
    if not (args.skip_completed and best_path(exp3).exists()):
        cmd3 = [
            args.python,
            str(train_script),
            "--method",
            "multimodal",
            "--model",
            args.model,
            "--fusion-alpha",
            str(args.fusion_alpha),
            *common_args(exp3),
        ]
        _run(cmd3, args.dry_run)
    else:
        print(f"[SKIP] {exp3} exists: {best_path(exp3)}")

    # 4) multimodal_kd
    if args.multimodal_kd_student == "baseline":
        mm_kd_student = best_path(exp3).as_posix()
    else:
        mm_kd_student = args.model

    if not (args.skip_completed and best_path(exp4).exists()):
        cmd4 = [
            args.python,
            str(train_script),
            "--method",
            "multimodal_kd",
            "--model",
            mm_kd_student,
            "--teacher-model",
            args.teacher_model,
            "--teacher-weights",
            teacher_best.as_posix(),
            "--fusion-alpha",
            str(args.fusion_alpha),
            "--kd-merge-gt",
            "--kd-conf",
            str(args.kd_conf),
            "--kd-iou",
            str(args.kd_iou),
            "--kd-merge-iou",
            str(args.kd_merge_iou),
            "--kd-refine-gt",
            "--kd-refine-iou",
            str(args.kd_refine_iou),
            "--kd-refine-alpha",
            str(args.kd_refine_alpha),
            "--kd-oversample-changed",
            str(args.kd_oversample_changed),
            *common_args(exp4),
        ]
        _run(cmd4, args.dry_run)
    else:
        print(f"[SKIP] {exp4} exists: {best_path(exp4)}")

    print("\n[OK] All four experiments finished.")
    print(f"[INFO] Project dir: {project.as_posix()}")
    print("[INFO] Runs:")
    print(f"  - {exp1}")
    print(f"  - {exp2}")
    print(f"  - {exp3}")
    print(f"  - {exp4}")


if __name__ == "__main__":
    main()
