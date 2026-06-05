#!/usr/bin/env python3
"""
Unified YOLO11 training entry for four pedestrian-detection methods:
1) single-modal
2) single-modal distillation
3) multimodal (RGB + thermal fusion)
4) multimodal distillation
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, List, Tuple

import cv2

from train_yolo11_pedestrian import _build_yaml, _read_stems, _resolve_image_path, _write_image_list


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def _get_yolo_cls() -> Any:
    # Lazy import keeps --prepare-only available even when torch/ultralytics is not installed.
    from ultralytics import YOLO

    return YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 with 4 pedestrian-detection methods")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["single", "single_kd", "multimodal", "multimodal_kd"],
        help="Training method",
    )
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Student model/weights")
    parser.add_argument("--teacher-model", type=str, default="yolo11l.pt", help="Teacher model/weights")
    parser.add_argument("--teacher-weights", type=str, default="", help="Path to trained teacher weights")
    parser.add_argument("--epochs", type=int, default=200, help="Student epochs")
    parser.add_argument("--teacher-epochs", type=int, default=120, help="Teacher epochs when auto-training teacher")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=40, help="Student batch size")
    parser.add_argument("--teacher-batch", type=int, default=32, help="Teacher batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device, e.g. 0 or cpu")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--amp", action="store_true", help="Enable AMP. Default is off for stability.")
    parser.add_argument("--project", type=str, default="runs/yolo11_four", help="Project output dir")
    parser.add_argument("--name", type=str, default="", help="Experiment name override")
    parser.add_argument("--dataset-dir", type=str, default="dataset", help="Base dataset directory")
    parser.add_argument(
        "--base-data-yaml",
        type=str,
        default="data/kaist_pedestrian_yolo11.yaml",
        help="Base single-modal yaml path",
    )
    parser.add_argument(
        "--multimodal-data-yaml",
        type=str,
        default="data/kaist_pedestrian_yolo11_multimodal.yaml",
        help="Multimodal yaml path",
    )
    parser.add_argument(
        "--fusion-alpha",
        type=float,
        default=0.7,
        help="RGB weight in RGB-thermal fusion image, range [0,1]",
    )
    parser.add_argument("--kd-conf", type=float, default=0.25, help="Teacher confidence for pseudo labels")
    parser.add_argument("--kd-iou", type=float, default=0.7, help="Teacher NMS IoU for pseudo labels")
    parser.add_argument(
        "--kd-merge-iou",
        type=float,
        default=0.5,
        help="IoU threshold used when merging pseudo labels with GT",
    )
    parser.add_argument(
        "--kd-only-empty-gt",
        action="store_true",
        help="Only add pseudo labels for images that have no GT labels",
    )
    parser.add_argument(
        "--kd-refine-gt",
        action="store_true",
        help="Refine GT boxes with teacher boxes when IoU is high",
    )
    parser.add_argument(
        "--kd-refine-iou",
        type=float,
        default=0.5,
        help="IoU threshold for GT refinement with teacher boxes",
    )
    parser.add_argument(
        "--kd-refine-alpha",
        type=float,
        default=0.25,
        help="GT refinement strength in [0,1], larger means closer to teacher boxes",
    )
    parser.add_argument(
        "--kd-merge-gt",
        action="store_true",
        help="Merge GT labels into pseudo labels for train split",
    )
    parser.add_argument(
        "--kd-oversample-changed",
        type=int,
        default=1,
        help="Repeat KD-changed training images N times in train list (1 disables oversampling)",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only prepare dataset/yaml files, do not start training",
    )
    return parser.parse_args()


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _safe_remove_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _xywhn_to_xyxy(box: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x, y, w, h = box
    return (x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0)


def _iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _read_yolo_labels(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    labels: List[Tuple[int, float, float, float, float]] = []
    if not label_path.exists() or label_path.stat().st_size == 0:
        return labels
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls, x, y, w, h = int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        labels.append((cls, x, y, w, h))
    return labels


def _write_yolo_labels(label_path: Path, labels: List[Tuple[int, float, float, float, float]]) -> None:
    _ensure_dir(label_path.parent)
    lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in labels]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def prepare_base_dataset(repo_root: Path, dataset_dir: Path, data_yaml: Path) -> Path:
    images_dir = dataset_dir / "images"
    split_dir = dataset_dir / "ImageSets"
    required = [images_dir, split_dir / "train.txt", split_dir / "val.txt", split_dir / "test.txt"]
    for item in required:
        if not item.exists():
            raise FileNotFoundError(f"Required path not found: {item}")

    train_images_txt = split_dir / "train_images.txt"
    val_images_txt = split_dir / "val_images.txt"
    test_images_txt = split_dir / "test_images.txt"
    _write_image_list(images_dir, split_dir / "train.txt", train_images_txt, repo_root)
    _write_image_list(images_dir, split_dir / "val.txt", val_images_txt, repo_root)
    _write_image_list(images_dir, split_dir / "test.txt", test_images_txt, repo_root)
    _build_yaml(data_yaml, train_images_txt, val_images_txt, test_images_txt)
    return data_yaml


def _resolve_thermal_path(thermal_dir: Path, stem: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate = thermal_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _fuse_rgb_thermal(rgb_path: Path, thermal_path: Path, out_path: Path, alpha: float) -> None:
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    thermal = cv2.imread(str(thermal_path), cv2.IMREAD_GRAYSCALE)
    if rgb is None or thermal is None:
        raise RuntimeError(f"Failed to read image pair: {rgb_path}, {thermal_path}")
    thermal_color = cv2.applyColorMap(thermal, cv2.COLORMAP_JET)
    fused = cv2.addWeighted(rgb, alpha, thermal_color, 1.0 - alpha, 0.0)
    _ensure_dir(out_path.parent)
    ok = cv2.imwrite(str(out_path), fused)
    if not ok:
        raise RuntimeError(f"Failed to write fused image: {out_path}")


def prepare_multimodal_dataset(repo_root: Path, dataset_dir: Path, data_yaml: Path, alpha: float) -> Tuple[Path, Path]:
    split_dir = dataset_dir / "ImageSets"
    rgb_dir = dataset_dir / "images"
    thermal_dir = dataset_dir / "images_thermal"
    labels_dir = dataset_dir / "labels"
    if not thermal_dir.exists():
        raise FileNotFoundError(f"Thermal image directory not found: {thermal_dir}")

    out_dataset = repo_root / "dataset_yolo11_multimodal"
    out_images = out_dataset / "images"
    out_labels = out_dataset / "labels"
    out_split = out_dataset / "ImageSets"
    _ensure_dir(out_images)
    _ensure_dir(out_labels)
    _ensure_dir(out_split)

    all_splits = ["train", "val", "test"]
    unique_stems = set()
    for split in all_splits:
        stems = _read_stems(split_dir / f"{split}.txt")
        for stem in stems:
            if stem:
                unique_stems.add(stem)
        shutil.copy2(split_dir / f"{split}.txt", out_split / f"{split}.txt")

    skipped = 0
    for stem in sorted(unique_stems):
        rgb_path = _resolve_image_path(rgb_dir, stem)
        thermal_path = _resolve_thermal_path(thermal_dir, stem)
        if rgb_path is None or thermal_path is None:
            skipped += 1
            continue
        out_img_path = out_images / f"{stem}.jpg"
        _fuse_rgb_thermal(rgb_path, thermal_path, out_img_path, alpha=alpha)

        src_label = labels_dir / f"{stem}.txt"
        dst_label = out_labels / f"{stem}.txt"
        if src_label.exists():
            shutil.copy2(src_label, dst_label)
        else:
            _write_yolo_labels(dst_label, [])

    if skipped > 0:
        print(f"[WARN] Multimodal prepare skipped {skipped} pairs due to missing RGB/thermal images")

    train_images_txt = out_split / "train_images.txt"
    val_images_txt = out_split / "val_images.txt"
    test_images_txt = out_split / "test_images.txt"
    _write_image_list(out_images, out_split / "train.txt", train_images_txt, repo_root)
    _write_image_list(out_images, out_split / "val.txt", val_images_txt, repo_root)
    _write_image_list(out_images, out_split / "test.txt", test_images_txt, repo_root)
    _build_yaml(data_yaml, train_images_txt, val_images_txt, test_images_txt)

    print(f"[OK] Multimodal fused dataset prepared: {out_dataset.as_posix()}")
    return out_dataset, data_yaml


def _ensure_link_or_copy(src: Path, dst: Path) -> None:
    _ensure_dir(dst.parent)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def _train_teacher_if_needed(
    method_tag: str,
    args: argparse.Namespace,
    data_yaml: Path,
) -> Path:
    if args.teacher_weights:
        p = Path(args.teacher_weights)
        if not p.exists():
            raise FileNotFoundError(f"--teacher-weights not found: {p}")
        return p.resolve()

    teacher_name = f"{method_tag}_teacher"
    YOLO = _get_yolo_cls()
    teacher_model = YOLO(args.teacher_model)
    _attach_tensorboard_callbacks(teacher_model, Path(args.project) / teacher_name)
    teacher_model.train(
        data=data_yaml.as_posix(),
        epochs=args.teacher_epochs,
        imgsz=args.imgsz,
        batch=args.teacher_batch,
        device=args.device,
        workers=args.workers,
        amp=args.amp,
        project=args.project,
        name=teacher_name,
    )
    best = Path(args.project) / teacher_name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Teacher training completed but no best weights found: {best}")
    return best.resolve()


def _teacher_predict_labels(
    teacher: Any,
    image_path: Path,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
) -> List[Tuple[int, float, float, float, float]]:
    results = teacher.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
        classes=[0],
    )
    if not results:
        return []
    boxes = results[0].boxes
    if boxes is None or boxes.xywhn is None or boxes.xywhn.shape[0] == 0:
        return []

    out: List[Tuple[int, float, float, float, float]] = []
    xywhn = boxes.xywhn.detach().cpu().numpy()
    cls = boxes.cls.detach().cpu().numpy().astype(int)
    for i in range(len(xywhn)):
        if cls[i] != 0:
            continue
        x, y, w, h = float(xywhn[i][0]), float(xywhn[i][1]), float(xywhn[i][2]), float(xywhn[i][3])
        out.append((0, x, y, w, h))
    return out


def _merge_gt_and_pseudo(
    gt: List[Tuple[int, float, float, float, float]],
    pseudo: List[Tuple[int, float, float, float, float]],
    iou_thr: float = 0.5,
) -> List[Tuple[int, float, float, float, float]]:
    merged = list(gt)
    gt_boxes = [_xywhn_to_xyxy((x, y, w, h)) for _, x, y, w, h in gt]
    for p in pseudo:
        p_box = _xywhn_to_xyxy((p[1], p[2], p[3], p[4]))
        max_iou = 0.0
        for g_box in gt_boxes:
            max_iou = max(max_iou, _iou_xyxy(p_box, g_box))
        if max_iou < iou_thr:
            merged.append(p)
    return merged


def _refine_gt_with_teacher(
    gt: List[Tuple[int, float, float, float, float]],
    pseudo: List[Tuple[int, float, float, float, float]],
    iou_thr: float,
    alpha: float,
) -> Tuple[List[Tuple[int, float, float, float, float]], int]:
    if not gt or not pseudo:
        return list(gt), 0

    alpha = max(0.0, min(1.0, alpha))
    pseudo_boxes_xyxy = [_xywhn_to_xyxy((x, y, w, h)) for _, x, y, w, h in pseudo]
    refined: List[Tuple[int, float, float, float, float]] = []
    refined_count = 0

    for g in gt:
        cls, gx, gy, gw, gh = g
        g_xyxy = _xywhn_to_xyxy((gx, gy, gw, gh))

        best_iou = 0.0
        best_idx = -1
        for i, p_xyxy in enumerate(pseudo_boxes_xyxy):
            iou = _iou_xyxy(g_xyxy, p_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_idx = i

        if best_idx >= 0 and best_iou >= iou_thr:
            _, px, py, pw, ph = pseudo[best_idx]
            nx = (1.0 - alpha) * gx + alpha * px
            ny = (1.0 - alpha) * gy + alpha * py
            nw = (1.0 - alpha) * gw + alpha * pw
            nh = (1.0 - alpha) * gh + alpha * ph
            nx = max(0.0, min(1.0, nx))
            ny = max(0.0, min(1.0, ny))
            nw = max(1e-6, min(1.0, nw))
            nh = max(1e-6, min(1.0, nh))
            refined.append((cls, nx, ny, nw, nh))
            refined_count += 1
        else:
            refined.append(g)

    return refined, refined_count


def _labels_changed(
    a: List[Tuple[int, float, float, float, float]],
    b: List[Tuple[int, float, float, float, float]],
    eps: float = 1e-6,
) -> bool:
    if len(a) != len(b):
        return True
    for x, y in zip(a, b):
        if x[0] != y[0]:
            return True
        if abs(x[1] - y[1]) > eps or abs(x[2] - y[2]) > eps or abs(x[3] - y[3]) > eps or abs(x[4] - y[4]) > eps:
            return True
    return False


def prepare_kd_dataset(
    repo_root: Path,
    source_dataset: Path,
    teacher_image_dataset: Path,
    method_tag: str,
    teacher_weights: Path,
    args: argparse.Namespace,
) -> Tuple[Path, Path]:
    src_images = source_dataset / "images"
    teacher_images = teacher_image_dataset / "images"
    src_labels = source_dataset / "labels"
    src_split = source_dataset / "ImageSets"
    required = [src_images, src_labels, src_split / "train.txt", src_split / "val.txt", src_split / "test.txt"]
    for item in required:
        if not item.exists():
            raise FileNotFoundError(f"KD source path not found: {item}")
    if not teacher_images.exists():
        raise FileNotFoundError(f"Teacher image directory not found: {teacher_images}")

    out_dataset = repo_root / f"dataset_yolo11_{method_tag}_kd"
    out_images = out_dataset / "images"
    out_labels = out_dataset / "labels"
    out_split = out_dataset / "ImageSets"
    _safe_remove_dir(out_dataset)
    _ensure_dir(out_images)
    _ensure_dir(out_labels)
    _ensure_dir(out_split)

    for split in ["train", "val", "test"]:
        shutil.copy2(src_split / f"{split}.txt", out_split / f"{split}.txt")

    stems_train = _read_stems(out_split / "train.txt")
    stems_val = _read_stems(out_split / "val.txt")
    stems_test = _read_stems(out_split / "test.txt")
    all_stems = sorted(set(stems_train + stems_val + stems_test))

    for stem in all_stems:
        image_path = _resolve_image_path(src_images, stem)
        if image_path is None:
            continue
        _ensure_link_or_copy(image_path, out_images / f"{stem}.jpg")

    YOLO = _get_yolo_cls()
    teacher = YOLO(str(teacher_weights))
    stats = {
        "method_tag": method_tag,
        "teacher_weights": str(teacher_weights),
        "teacher_images": str(teacher_images),
        "train_images": len(stems_train),
        "images_with_gt": 0,
        "images_with_teacher_pseudo": 0,
        "images_with_teacher_input": 0,
        "images_changed": 0,
        "gt_boxes_total": 0,
        "teacher_pseudo_boxes_total": 0,
        "added_pseudo_boxes_total": 0,
        "refined_gt_boxes_total": 0,
        "changed_image_stems_count": 0,
        "train_list_oversample_factor": max(1, int(args.kd_oversample_changed)),
    }
    changed_stems: List[str] = []

    for idx, stem in enumerate(stems_train):
        image_path = _resolve_image_path(src_images, stem)
        teacher_image_path = _resolve_image_path(teacher_images, stem)
        if image_path is None or teacher_image_path is None:
            continue
        stats["images_with_teacher_input"] += 1
        pseudo = _teacher_predict_labels(
            teacher=teacher,
            image_path=teacher_image_path,
            imgsz=args.imgsz,
            conf=args.kd_conf,
            iou=args.kd_iou,
            device=args.device,
        )
        src_gt = _read_yolo_labels(src_labels / f"{stem}.txt")
        stats["gt_boxes_total"] += len(src_gt)
        stats["teacher_pseudo_boxes_total"] += len(pseudo)
        if len(src_gt) > 0:
            stats["images_with_gt"] += 1
        if len(pseudo) > 0:
            stats["images_with_teacher_pseudo"] += 1

        base_gt = src_gt
        refined_gt = base_gt
        refined_count = 0
        if args.kd_refine_gt and len(base_gt) > 0 and len(pseudo) > 0:
            refined_gt, refined_count = _refine_gt_with_teacher(
                base_gt,
                pseudo,
                iou_thr=args.kd_refine_iou,
                alpha=args.kd_refine_alpha,
            )

        if args.kd_only_empty_gt and len(src_gt) > 0:
            out_labels_for_stem = src_gt
        elif args.kd_merge_gt:
            out_labels_for_stem = _merge_gt_and_pseudo(refined_gt, pseudo, iou_thr=args.kd_merge_iou)
        else:
            out_labels_for_stem = pseudo

        stats["refined_gt_boxes_total"] += refined_count
        stats["added_pseudo_boxes_total"] += max(0, len(out_labels_for_stem) - len(refined_gt))
        if _labels_changed(src_gt, out_labels_for_stem):
            stats["images_changed"] += 1
            changed_stems.append(stem)

        _write_yolo_labels(out_labels / f"{stem}.txt", out_labels_for_stem)
        if (idx + 1) % 500 == 0:
            print(f"[INFO] Generated KD labels: {idx + 1}/{len(stems_train)}")

    for stem in stems_val + stems_test:
        gt = _read_yolo_labels(src_labels / f"{stem}.txt")
        _write_yolo_labels(out_labels / f"{stem}.txt", gt)

    kd_yaml = repo_root / "data" / f"kaist_pedestrian_yolo11_{method_tag}_kd.yaml"
    train_images_txt = out_split / "train_images.txt"
    val_images_txt = out_split / "val_images.txt"
    test_images_txt = out_split / "test_images.txt"
    _write_image_list(out_images, out_split / "train.txt", train_images_txt, repo_root)
    _write_image_list(out_images, out_split / "val.txt", val_images_txt, repo_root)
    _write_image_list(out_images, out_split / "test.txt", test_images_txt, repo_root)

    # Emphasize KD signal by oversampling images whose labels were changed by distillation.
    factor = max(1, int(args.kd_oversample_changed))
    if factor > 1 and changed_stems:
        base_lines = [ln.strip() for ln in train_images_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        extra: List[str] = []
        for stem in changed_stems:
            rel = (out_images / f"{stem}.jpg").relative_to(repo_root).as_posix()
            for _ in range(factor - 1):
                extra.append(rel)
        train_images_txt.write_text("\n".join(base_lines + extra) + "\n", encoding="utf-8")
        print(f"[INFO] Oversampled KD-changed images: +{len(extra)} entries (factor={factor})")

    _build_yaml(kd_yaml, train_images_txt, val_images_txt, test_images_txt)

    stats["changed_image_stems_count"] = len(set(changed_stems))
    stats["changed_ratio"] = float(stats["images_changed"]) / max(1, int(stats["train_images"]))
    stats["changed_unique_ratio"] = float(stats["changed_image_stems_count"]) / max(1, int(stats["train_images"]))

    stats_path = out_dataset / "kd_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] KD stats: {json.dumps(stats, ensure_ascii=False)}")
    if stats["images_changed"] == 0:
        print("[WARN] KD produced no label changes. Distillation effect will likely be negligible.")
    print(f"[OK] KD stats written to: {stats_path.as_posix()}")

    print(f"[OK] KD dataset prepared: {out_dataset.as_posix()}")
    return out_dataset, kd_yaml


def _train_student(args: argparse.Namespace, data_yaml: Path, run_name: str) -> None:
    YOLO = _get_yolo_cls()
    model = YOLO(args.model)
    _attach_tensorboard_callbacks(model, Path(args.project) / run_name)
    model.train(
        data=data_yaml.as_posix(),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        amp=args.amp,
        project=args.project,
        name=run_name,
    )


def _attach_tensorboard_callbacks(model: Any, run_dir: Path) -> None:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as e:
        print(f"[WARN] TensorBoard writer unavailable, skip explicit TB logging: {e}")
        return

    tb_dir = run_dir / "tensorboard"
    writer = SummaryWriter(str(tb_dir))
    state = {"closed": False}

    def _safe_scalar(name: str, value: Any, step: int) -> None:
        try:
            if value is None:
                return
            writer.add_scalar(name, float(value), step)
        except Exception:
            return

    def on_fit_epoch_end(trainer: Any) -> None:
        epoch = int(getattr(trainer, "epoch", 0))
        metrics = getattr(trainer, "metrics", {})
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                _safe_scalar(f"metrics/{k}", v, epoch)

        tloss = getattr(trainer, "tloss", None)
        if tloss is not None:
            try:
                values = tloss.detach().cpu().tolist() if hasattr(tloss, "detach") else list(tloss)
                for i, v in enumerate(values):
                    _safe_scalar(f"train/loss_{i}", v, epoch)
            except Exception:
                pass

        lrs = getattr(trainer, "lr", None)
        if isinstance(lrs, dict):
            for k, v in lrs.items():
                _safe_scalar(f"lr/{k}", v, epoch)
        writer.flush()

    def on_train_end(trainer: Any) -> None:
        if not state["closed"]:
            writer.flush()
            writer.close()
            state["closed"] = True

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_end", on_train_end)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    project_dir = Path(args.project)
    if not project_dir.is_absolute():
        project_dir = (repo_root / project_dir).resolve()
    args.project = project_dir.as_posix()

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.is_absolute():
        dataset_dir = (repo_root / dataset_dir).resolve()

    base_yaml = Path(args.base_data_yaml)
    if not base_yaml.is_absolute():
        base_yaml = (repo_root / base_yaml).resolve()
    base_yaml = prepare_base_dataset(repo_root, dataset_dir, base_yaml)

    run_name = args.name or args.method
    if args.method == "single":
        if args.prepare_only:
            print(f"[INFO] Prepared single-modal dataset yaml: {base_yaml}")
            return
        _train_student(args, base_yaml, run_name=run_name)
        return

    if args.method == "single_kd":
        teacher_weights = _train_teacher_if_needed("single", args, base_yaml)
        _, kd_yaml = prepare_kd_dataset(
            repo_root=repo_root,
            source_dataset=dataset_dir,
            teacher_image_dataset=dataset_dir,
            method_tag="single",
            teacher_weights=teacher_weights,
            args=args,
        )
        if args.prepare_only:
            print(f"[INFO] Prepared single_kd dataset yaml: {kd_yaml}")
            return
        _train_student(args, kd_yaml, run_name=run_name)
        return

    mm_yaml = Path(args.multimodal_data_yaml)
    if not mm_yaml.is_absolute():
        mm_yaml = (repo_root / mm_yaml).resolve()
    mm_dataset, mm_yaml = prepare_multimodal_dataset(repo_root, dataset_dir, mm_yaml, alpha=args.fusion_alpha)

    if args.method == "multimodal":
        if args.prepare_only:
            print(f"[INFO] Prepared multimodal dataset yaml: {mm_yaml}")
            return
        _train_student(args, mm_yaml, run_name=run_name)
        return

    if args.method == "multimodal_kd":
        teacher_weights = _train_teacher_if_needed("multimodal", args, mm_yaml)
        # Match YOLOv5 progressive KD strategy:
        # teacher predicts on original RGB images, student trains on multimodal-fused dataset.
        _, kd_yaml = prepare_kd_dataset(
            repo_root=repo_root,
            source_dataset=mm_dataset,
            teacher_image_dataset=dataset_dir,
            method_tag="multimodal",
            teacher_weights=teacher_weights,
            args=args,
        )
        if args.prepare_only:
            print(f"[INFO] Prepared multimodal_kd dataset yaml: {kd_yaml}")
            return
        _train_student(args, kd_yaml, run_name=run_name)
        return

    raise ValueError(f"Unsupported method: {args.method}")


if __name__ == "__main__":
    main()
