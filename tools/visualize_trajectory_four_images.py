#!/usr/bin/env python3
"""
Generate 4 trajectory demo images (single/single_kd/multimodal/multimodal_kd).

Each image overlays:
- observed trajectory (current history)
- predicted future trajectory

The script reads trajectory models and val trajectories produced by:
tools/run_yolo11_trajectory_four_methods.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trajectory_prediction.models.social_lstm import SocialLSTM

try:
    import torch
except Exception:
    torch = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class Track:
    frames: np.ndarray  # [N]
    xy: np.ndarray  # [N, 2]


@dataclass
class ModelBundle:
    model: SocialLSTM
    obs_len: int
    pred_len: int
    use_norm: bool
    norm_mean: torch.Tensor
    norm_std: torch.Tensor


@dataclass
class DetBox:
    cx: float  # normalized [0,1]
    cy: float  # normalized [0,1]
    w: float   # normalized [0,1]
    h: float   # normalized [0,1]
    conf: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize four-method trajectory prediction as 4 images")
    parser.add_argument("--project", type=str, default="runs/yolo11_trajectory_four", help="Trajectory project root")
    parser.add_argument("--output-dir", type=str, default="", help="Output dir, default: <project>/trajectory_demo")
    parser.add_argument("--val-list", type=str, default="dataset/ImageSets/val.txt", help="Validation frame list")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="Use trajectories from this split")

    parser.add_argument("--single-images-dir", type=str, default="dataset/images", help="RGB images dir")
    parser.add_argument(
        "--multimodal-images-dir",
        type=str,
        default="dataset_yolo11_multimodal/images",
        help="Multimodal fused images dir",
    )
    parser.add_argument(
        "--render-on-rgb-for-all",
        action="store_true",
        help="Render all 4 methods on RGB images for clearer visualization",
    )

    parser.add_argument("--ref-method", type=str, default="multimodal_kd", choices=["single", "single_kd", "multimodal", "multimodal_kd"])
    parser.add_argument("--ref-track-id", type=int, default=-1, help="Anchor track id in ref method (optional)")
    parser.add_argument("--ref-frame-id", type=int, default=-1, help="Anchor frame id in val list (optional)")
    parser.add_argument(
        "--strict-ref-frame",
        action="store_true",
        help="When --ref-frame-id is set, require using exactly that frame as anchor",
    )
    parser.add_argument(
        "--anchor-policy",
        type=str,
        default="near",
        choices=["near", "balanced", "longest"],
        help="How to auto-pick anchor when ref-track-id/frame-id are not set",
    )

    parser.add_argument("--obs-len", type=int, default=0, help="Override obs_len (0: use checkpoint config)")
    parser.add_argument("--pred-len", type=int, default=0, help="Override pred_len (0: use checkpoint config)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Inference device, e.g. cuda:0 or cpu")

    parser.add_argument("--line-thickness", type=int, default=4, help="Trajectory line thickness")
    parser.add_argument("--point-radius", type=int, default=4, help="Trajectory point radius")
    parser.add_argument("--font-scale", type=float, default=0.8, help="Text font scale")
    parser.add_argument("--target-box-size", type=int, default=72, help="Target pedestrian highlight box size in pixels")
    parser.add_argument("--text-lang", type=str, default="auto", choices=["auto", "zh", "en"], help="Text language")
    parser.add_argument("--font-path", type=str, default="", help="Chinese font file path (.ttf/.ttc), optional")
    parser.add_argument(
        "--prefer-clear-large",
        action="store_true",
        help="Prefer near and clear pedestrian by detection box size + sharpness scoring",
    )
    parser.add_argument("--min-box-height", type=int, default=56, help="Minimum target box height in pixels")
    parser.add_argument("--min-box-area", type=int, default=1200, help="Minimum target box area in pixels")
    parser.add_argument("--min-box-aspect", type=float, default=1.15, help="Minimum box aspect ratio h/w")
    parser.add_argument("--max-box-aspect", type=float, default=6.0, help="Maximum box aspect ratio h/w")
    parser.add_argument(
        "--method-frame-window",
        type=int,
        default=140,
        help="Frame window around anchor for per-method person-like target search",
    )
    parser.add_argument(
        "--pick-kd-best",
        action="store_true",
        help="Auto-search a sample where multimodal_kd trajectory error is the best among 4 methods",
    )
    parser.add_argument(
        "--kd-best-stride",
        type=int,
        default=12,
        help="Sample stride on candidate anchor windows during KD-best search",
    )
    parser.add_argument(
        "--kd-best-max-candidates",
        type=int,
        default=120,
        help="Maximum candidate anchors to evaluate during KD-best search",
    )
    parser.add_argument(
        "--kd-best-min-margin",
        type=float,
        default=0.0,
        help="Require (best_other_error - kd_error) >= margin to accept KD-best candidate",
    )
    parser.add_argument(
        "--find-showcase",
        action="store_true",
        help="Search for a showcase sample: clear pedestrian + multimodal_kd best + same frame for all 4 methods",
    )
    parser.add_argument("--showcase-stride", type=int, default=8, help="Anchor sampling stride for showcase search")
    parser.add_argument("--showcase-max-candidates", type=int, default=200, help="Maximum showcase candidates to evaluate")
    parser.add_argument("--showcase-min-margin", type=float, default=0.0, help="Require min(other_ade)-kd_ade >= this value")
    parser.add_argument("--showcase-min-box-height", type=int, default=70, help="Minimum target bbox height (pixels) for showcase")
    parser.add_argument("--showcase-min-sharpness", type=float, default=40.0, help="Minimum Laplacian sharpness in target bbox")
    parser.add_argument(
        "--showcase-min-span",
        type=float,
        default=28.0,
        help="Minimum GT future displacement span in pixels (avoid near-static point-like lines)",
    )
    parser.add_argument(
        "--showcase-min-kd-pred-path",
        type=float,
        default=18.0,
        help="Minimum multimodal_kd predicted path length in pixels",
    )
    parser.add_argument(
        "--showcase-kd-vs-others-min-ratio",
        type=float,
        default=0.65,
        help="Require KD predicted path length >= ratio * median(other methods' predicted path lengths)",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=0,
        help="Zoom-crop square size in pixels around target pedestrian (0 disables)",
    )
    parser.add_argument(
        "--crop-center",
        type=str,
        default="obs_last",
        choices=["obs_last", "obs_pred_mean"],
        help="Center used for zoom-crop",
    )
    parser.add_argument("--draw-gt-future", action="store_true", help="Also draw GT future trajectory")
    parser.add_argument("--hide-observed", action="store_true", help="Hide observed trajectory (green)")
    parser.add_argument("--hide-target-point", action="store_true", help="Hide yellow target center point")
    parser.add_argument("--hide-target-label", action="store_true", help="Hide yellow target arrow/label")
    return parser.parse_args()


def _ensure_torch() -> None:
    if torch is not None:
        return
    raise RuntimeError(
        "PyTorch is not installed in current Python environment.\n"
        "Install one of:\n"
        "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu\n"
        "or (CUDA 12.1):\n"
        "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
    )


def _parse_device_arg(device_arg: str) -> "torch.device":
    dev = str(device_arg).strip().lower()
    if dev.isdigit():
        dev = f"cuda:{dev}"
    elif dev == "cuda":
        dev = "cuda:0"

    if dev.startswith("cuda"):
        if torch is None or not torch.cuda.is_available():
            print("[WARN] CUDA unavailable, fallback to CPU.")
            return torch.device("cpu")  # type: ignore[union-attr]
        return torch.device(dev)  # type: ignore[union-attr]

    if dev == "cpu":
        return torch.device("cpu")  # type: ignore[union-attr]

    raise RuntimeError(
        f"Invalid device string: '{device_arg}'. Use one of: cpu / cuda / cuda:0 / 0 / 1 ..."
    )


def _resolve_path(repo_root: Path, p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = (repo_root / path).resolve()
    return path


@lru_cache(maxsize=1)
def _pick_chinese_font_path() -> Optional[str]:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return None


@lru_cache(maxsize=64)
def _load_font(size: int, font_path: str):
    if ImageFont is None:
        return None
    fp = font_path or _pick_chinese_font_path()
    if fp is None:
        return None
    try:
        return ImageFont.truetype(fp, size=size)
    except Exception:
        return None


def _can_draw_chinese(font_path: str) -> bool:
    return _load_font(20, font_path or "") is not None


def _draw_text(
    image: np.ndarray,
    text: str,
    org: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float,
    thickness: int,
    prefer_chinese: bool,
    font_path: str,
) -> np.ndarray:
    if prefer_chinese and Image is not None and ImageDraw is not None:
        font_size = max(16, int(22 * font_scale))
        font = _load_font(font_size, font_path or "")
        if font is not None:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil_img)
            # PIL expects RGB; convert BGR->RGB
            draw.text(org, text, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)
    return image


def load_tracks(path: Path) -> Dict[int, Track]:
    if not path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Trajectory file is empty: {path}")

    data = np.loadtxt(path, dtype=np.float32)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 4:
        raise RuntimeError(f"Trajectory format error at {path}, expected columns: frame_id ped_id x y")

    grouped: Dict[int, List[Tuple[int, float, float]]] = {}
    for row in data:
        frame_id = int(row[0])
        ped_id = int(row[1])
        x, y = float(row[2]), float(row[3])
        grouped.setdefault(ped_id, []).append((frame_id, x, y))

    tracks: Dict[int, Track] = {}
    for ped_id, seq in grouped.items():
        seq = sorted(seq, key=lambda item: item[0])
        frames = np.array([item[0] for item in seq], dtype=np.int32)
        xy = np.array([[item[1], item[2]] for item in seq], dtype=np.float32)
        tracks[ped_id] = Track(frames=frames, xy=xy)
    return tracks


def read_stems(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"List file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_image_path(images_dir: Path, stem: str) -> Optional[Path]:
    p = Path(stem)
    if p.suffix:
        candidate = images_dir / p.as_posix()
        if candidate.exists():
            return candidate
        if p.is_absolute() and p.exists():
            return p
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _read_yolo_det_boxes(label_path: Path) -> List[DetBox]:
    out: List[DetBox] = []
    if not label_path.exists() or label_path.stat().st_size == 0:
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            if cls != 0:
                continue
            cx = float(parts[1]); cy = float(parts[2]); w = float(parts[3]); h = float(parts[4])
            conf = float(parts[5]) if len(parts) > 5 else 1.0
        except Exception:
            continue
        out.append(DetBox(cx=cx, cy=cy, w=w, h=h, conf=conf))
    return out


def _find_closest_box_norm(boxes: List[DetBox], x_norm: float, y_norm: float) -> Optional[DetBox]:
    if not boxes:
        return None
    best = None
    best_d = 1e18
    for b in boxes:
        d = (b.cx - x_norm) ** 2 + (b.cy - y_norm) ** 2
        if d < best_d:
            best_d = d
            best = b
    return best


def _box_to_xyxy_px(box: DetBox, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = int(round((box.cx - box.w / 2.0) * w))
    y1 = int(round((box.cy - box.h / 2.0) * h))
    x2 = int(round((box.cx + box.w / 2.0) * w))
    y2 = int(round((box.cy + box.h / 2.0) * h))
    x1 = max(0, min(x1, w - 1)); x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1)); y2 = max(0, min(y2, h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def _is_person_like_box(
    box: DetBox,
    img_w: int,
    img_h: int,
    min_h_px: int,
    min_area_px: int,
    min_aspect: float,
    max_aspect: float,
) -> bool:
    w_px = max(1.0, box.w * float(img_w))
    h_px = max(1.0, box.h * float(img_h))
    area = w_px * h_px
    aspect = h_px / w_px
    if h_px < float(min_h_px):
        return False
    if area < float(min_area_px):
        return False
    if aspect < float(min_aspect) or aspect > float(max_aspect):
        return False
    return True


def _find_closest_person_like_box_norm(
    boxes: List[DetBox],
    x_norm: float,
    y_norm: float,
    img_w: int,
    img_h: int,
    min_h_px: int,
    min_area_px: int,
    min_aspect: float,
    max_aspect: float,
) -> Optional[DetBox]:
    filtered = [
        b for b in boxes
        if _is_person_like_box(
            b,
            img_w=img_w,
            img_h=img_h,
            min_h_px=min_h_px,
            min_area_px=min_area_px,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
        )
    ]
    return _find_closest_box_norm(filtered, x_norm, y_norm)


def _patch_sharpness(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _score_anchor_candidate(
    image_path: Path,
    box: DetBox,
    x_norm: float,
    y_norm: float,
) -> float:
    # Pre-score: large, lower-in-image, confident, close to tracked point.
    area = max(0.0, box.w * box.h)
    dist = np.sqrt((box.cx - x_norm) ** 2 + (box.cy - y_norm) ** 2)
    base = 8.0 * area + 1.6 * box.cy + 0.3 * box.conf - 2.2 * dist

    image = cv2.imread(str(image_path))
    if image is None:
        return base
    h, w = image.shape[:2]
    x1, y1, x2, y2 = _box_to_xyxy_px(box, w, h)
    patch = image[y1:y2, x1:x2]
    if patch.size == 0:
        return base
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharp = _patch_sharpness(gray)
    # Saturate sharpness contribution.
    sharp_term = min(1.8, sharp / 220.0)
    return base + sharp_term


def _pick_best_large_clear_anchor(
    tracks: Dict[int, Track],
    obs_len: int,
    pred_len: int,
    val_stems: List[str],
    images_dir: Path,
    labels_dir: Path,
    ref_frame_id: int,
    min_h_px: int,
    min_area_px: int,
    min_aspect: float,
    max_aspect: float,
) -> Optional[Tuple[int, int]]:
    candidates: List[Tuple[float, int, int]] = []
    if not labels_dir.exists():
        return None

    # First pass: cheap score from detections only.
    for tid, track in tracks.items():
        idxs = valid_end_indices(track, obs_len, pred_len)
        if len(idxs) == 0:
            continue
        step = max(1, len(idxs) // 8)
        probe = idxs[::step]
        if probe[-1] != idxs[-1]:
            probe = np.concatenate([probe, idxs[-1:]], axis=0)
        for p in probe:
            frame_id = int(track.frames[p])
            if frame_id < 0 or frame_id >= len(val_stems):
                continue
            if ref_frame_id >= 0 and abs(frame_id - ref_frame_id) > 120:
                continue
            stem = val_stems[frame_id]
            boxes = _read_yolo_det_boxes(labels_dir / f"{stem}.txt")
            if not boxes:
                continue
            img_path = resolve_image_path(images_dir, stem)
            if img_path is None:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            x_norm = float(track.xy[p, 0]) / max(1.0, float(w))
            y_norm = float(track.xy[p, 1]) / max(1.0, float(h))
            box = _find_closest_person_like_box_norm(
                boxes,
                x_norm=x_norm,
                y_norm=y_norm,
                img_w=w,
                img_h=h,
                min_h_px=min_h_px,
                min_area_px=min_area_px,
                min_aspect=min_aspect,
                max_aspect=max_aspect,
            )
            if box is None:
                continue
            area = box.w * box.h
            dist = np.sqrt((box.cx - x_norm) ** 2 + (box.cy - y_norm) ** 2)
            quick = 8.0 * area + 1.6 * box.cy + 0.3 * box.conf - 2.2 * dist
            candidates.append((quick, tid, int(p)))

    if not candidates:
        return None

    # Second pass: full score with sharpness on top-K.
    candidates.sort(key=lambda x: x[0], reverse=True)
    top = candidates[:30]
    best_score = -1e18
    best_tid = -1
    best_idx = -1
    for _, tid, p in top:
        track = tracks[tid]
        frame_id = int(track.frames[p])
        if frame_id < 0 or frame_id >= len(val_stems):
            continue
        stem = val_stems[frame_id]
        img_path = resolve_image_path(images_dir, stem)
        if img_path is None:
            continue
        boxes = _read_yolo_det_boxes(labels_dir / f"{stem}.txt")
        if not boxes:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        x_norm = float(track.xy[p, 0]) / max(1.0, float(w))
        y_norm = float(track.xy[p, 1]) / max(1.0, float(h))
        box = _find_closest_person_like_box_norm(
            boxes,
            x_norm=x_norm,
            y_norm=y_norm,
            img_w=w,
            img_h=h,
            min_h_px=min_h_px,
            min_area_px=min_area_px,
            min_aspect=min_aspect,
            max_aspect=max_aspect,
        )
        if box is None:
            continue
        score = _score_anchor_candidate(img_path, box, x_norm, y_norm)
        if score > best_score:
            best_score = score
            best_tid = tid
            best_idx = int(p)

    if best_tid < 0:
        return None
    return best_tid, best_idx


def _load_checkpoint(weights_path: Path, device: torch.device) -> dict:
    try:
        return torch.load(str(weights_path), map_location=device)
    except TypeError:
        return torch.load(str(weights_path), map_location=device, weights_only=False)


def _normalize_xy(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    m = mean.to(x.device, dtype=x.dtype).view(1, 1, 2)
    s = std.to(x.device, dtype=x.dtype).view(1, 1, 2)
    return (x - m) / s


def _denormalize_xy(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    m = mean.to(x.device, dtype=x.dtype).view(1, 1, 2)
    s = std.to(x.device, dtype=x.dtype).view(1, 1, 2)
    return x * s + m


def load_model_bundle(weights: Path, device: torch.device, obs_len_override: int, pred_len_override: int) -> ModelBundle:
    ckpt = _load_checkpoint(weights, device)
    cfg = ckpt.get("config", {})
    obs_len = int(obs_len_override) if obs_len_override > 0 else int(cfg.get("obs_len", 8))
    pred_len = int(pred_len_override) if pred_len_override > 0 else int(cfg.get("pred_len", 12))
    hidden_size = int(cfg.get("hidden_size", 128))
    embedding_size = int(cfg.get("embedding_size", 64))

    model = SocialLSTM(
        input_size=2,
        embedding_size=embedding_size,
        hidden_size=hidden_size,
        output_size=2,
    ).to(device)
    state = ckpt.get("model_state_dict")
    if state is None:
        raise RuntimeError(f"Invalid checkpoint (missing model_state_dict): {weights}")
    model.load_state_dict(state)
    model.eval()

    norm_cfg = ckpt.get("normalization", {})
    use_norm = bool(norm_cfg.get("enabled", False))
    norm_mean = torch.tensor(norm_cfg.get("mean", [0.0, 0.0]), dtype=torch.float32)
    norm_std = torch.tensor(norm_cfg.get("std", [1.0, 1.0]), dtype=torch.float32)
    norm_std = torch.clamp(norm_std, min=1e-6)

    return ModelBundle(
        model=model,
        obs_len=obs_len,
        pred_len=pred_len,
        use_norm=use_norm,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )


def valid_end_indices(track: Track, obs_len: int, pred_len: int) -> np.ndarray:
    start = obs_len - 1
    end = len(track.xy) - pred_len - 1
    if end < start:
        return np.array([], dtype=np.int32)
    return np.arange(start, end + 1, dtype=np.int32)


def choose_anchor_sequence(
    tracks: Dict[int, Track],
    obs_len: int,
    pred_len: int,
    ref_track_id: int,
    ref_frame_id: int,
    anchor_policy: str,
    strict_ref_frame: bool,
) -> Tuple[int, int]:
    if ref_track_id >= 0:
        if ref_track_id not in tracks:
            raise RuntimeError(f"ref_track_id={ref_track_id} not found in reference trajectories")
        t = tracks[ref_track_id]
        idxs = valid_end_indices(t, obs_len, pred_len)
        if len(idxs) == 0:
            raise RuntimeError("Reference track exists but has no valid obs+pred window")
        if ref_frame_id >= 0:
            frame_to_idx = {int(f): i for i, f in enumerate(t.frames)}
            if ref_frame_id in frame_to_idx:
                cur_idx = frame_to_idx[ref_frame_id]
                if cur_idx in set(idxs.tolist()):
                    return ref_track_id, int(cur_idx)
            if strict_ref_frame:
                raise RuntimeError(f"strict-ref-frame enabled but track {ref_track_id} has no valid window at frame {ref_frame_id}")
            nearest = int(idxs[np.argmin(np.abs(t.frames[idxs] - ref_frame_id))])
            return ref_track_id, nearest
        return ref_track_id, int(idxs[len(idxs) // 2])

    best_tid = -1
    best_idx = -1
    best_score = -1e18
    for tid, track in tracks.items():
        idxs = valid_end_indices(track, obs_len, pred_len)
        if len(idxs) == 0:
            continue
        if ref_frame_id >= 0:
            frame_arr = track.frames[idxs]
            exact = np.where(frame_arr == int(ref_frame_id))[0]
            if len(exact) > 0:
                end_idx = int(idxs[int(exact[0])])
                score = float(len(track.xy)) + 1000.0
            else:
                if strict_ref_frame:
                    continue
                nearest_pos = int(np.argmin(np.abs(frame_arr - ref_frame_id)))
                end_idx = int(idxs[nearest_pos])
                score = float(len(track.xy)) - 0.01 * abs(int(track.frames[end_idx]) - ref_frame_id)
        else:
            # Try multiple points on each track, prefer near-camera pedestrians.
            step = max(1, len(idxs) // 20)
            probe = idxs[::step]
            if probe[-1] != idxs[-1]:
                probe = np.concatenate([probe, idxs[-1:]], axis=0)
            x_med = float(np.median(track.xy[:, 0])) if len(track.xy) > 0 else 0.0

            local_best_score = -1e18
            local_best_idx = int(probe[0])
            for p in probe:
                x = float(track.xy[p, 0])
                y = float(track.xy[p, 1])
                x_penalty = abs(x - x_med)
                if anchor_policy == "near":
                    s = 2.0 * y - 0.35 * x_penalty + 0.01 * len(track.xy)
                elif anchor_policy == "balanced":
                    s = 1.2 * y - 0.20 * x_penalty + 0.05 * len(track.xy)
                else:  # longest
                    s = 0.10 * len(track.xy) + 0.30 * y - 0.10 * x_penalty
                if s > local_best_score:
                    local_best_score = s
                    local_best_idx = int(p)

            end_idx = local_best_idx
            score = local_best_score
        if score > best_score:
            best_score = score
            best_tid = tid
            best_idx = end_idx

    if best_tid < 0 or best_idx < 0:
        raise RuntimeError("No valid anchor sequence found in reference method")
    return best_tid, best_idx


def choose_method_sequence(
    tracks: Dict[int, Track],
    obs_len: int,
    pred_len: int,
    target_frame: int,
    target_xy: np.ndarray,
    max_frame_delta: Optional[int] = None,
) -> Tuple[int, int]:
    best_tid = -1
    best_idx = -1
    best_score = 1e18

    for tid, track in tracks.items():
        idxs = valid_end_indices(track, obs_len, pred_len)
        if len(idxs) == 0:
            continue
        frames = track.frames[idxs]
        if max_frame_delta is not None:
            keep = np.where(np.abs(frames.astype(np.int32) - int(target_frame)) <= int(max_frame_delta))[0]
            if len(keep) == 0:
                continue
            idxs = idxs[keep]
            frames = frames[keep]
            if len(idxs) == 0:
                continue
        f_dist = np.abs(frames.astype(np.int32) - int(target_frame)).astype(np.float32)
        xy = track.xy[idxs]
        p_dist = np.sqrt(np.sum((xy - target_xy.reshape(1, 2)) ** 2, axis=1))
        score_arr = f_dist + 0.05 * p_dist
        k = int(np.argmin(score_arr))
        score = float(score_arr[k])
        if score < best_score:
            best_score = score
            best_tid = tid
            best_idx = int(idxs[k])

    if best_tid < 0 or best_idx < 0:
        raise RuntimeError("No valid sequence found in method trajectories")
    return best_tid, best_idx


def choose_method_sequence_with_person_box(
    tracks: Dict[int, Track],
    obs_len: int,
    pred_len: int,
    target_frame: int,
    target_xy: np.ndarray,
    val_stems: List[str],
    images_dir: Path,
    labels_dir: Path,
    frame_window: int,
    min_h_px: int,
    min_area_px: int,
    min_aspect: float,
    max_aspect: float,
) -> Optional[Tuple[int, int]]:
    best_tid = -1
    best_idx = -1
    best_score = 1e18

    for tid, track in tracks.items():
        idxs = valid_end_indices(track, obs_len, pred_len)
        if len(idxs) == 0:
            continue
        step = max(1, len(idxs) // 14)
        probe = idxs[::step]
        if probe[-1] != idxs[-1]:
            probe = np.concatenate([probe, idxs[-1:]], axis=0)
        for p in probe:
            frame_id = int(track.frames[p])
            if abs(frame_id - int(target_frame)) > int(frame_window):
                continue
            if frame_id < 0 or frame_id >= len(val_stems):
                continue
            stem = val_stems[frame_id]
            image_path = resolve_image_path(images_dir, stem)
            if image_path is None:
                continue
            img = cv2.imread(str(image_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            x_norm = float(track.xy[p, 0]) / max(1.0, float(w))
            y_norm = float(track.xy[p, 1]) / max(1.0, float(h))
            boxes = _read_yolo_det_boxes(labels_dir / f"{stem}.txt")
            if not boxes:
                continue
            box = _find_closest_person_like_box_norm(
                boxes,
                x_norm=x_norm,
                y_norm=y_norm,
                img_w=w,
                img_h=h,
                min_h_px=min_h_px,
                min_area_px=min_area_px,
                min_aspect=min_aspect,
                max_aspect=max_aspect,
            )
            if box is None:
                continue

            box_h_px = box.h * float(h)
            box_area_px = box.w * float(w) * box.h * float(h)
            frame_penalty = 1.0 * abs(frame_id - int(target_frame))
            pos_penalty = 0.05 * float(np.linalg.norm(track.xy[p] - target_xy))
            size_bonus = 0.35 * box_h_px + 0.002 * box_area_px
            score = frame_penalty + pos_penalty - size_bonus
            if score < best_score:
                best_score = score
                best_tid = tid
                best_idx = int(p)

    if best_tid < 0:
        return None
    return best_tid, best_idx


def run_inference(bundle: ModelBundle, obs_xy: np.ndarray, device: torch.device) -> np.ndarray:
    obs = torch.from_numpy(obs_xy.astype(np.float32)).unsqueeze(0).to(device)
    if bundle.use_norm:
        obs = _normalize_xy(obs, bundle.norm_mean, bundle.norm_std)
    seq_start_end = torch.tensor([[0, 1]], dtype=torch.long, device=device)
    with torch.no_grad():
        pred = bundle.model(obs, seq_start_end, bundle.pred_len)
    if bundle.use_norm:
        pred = _denormalize_xy(pred, bundle.norm_mean, bundle.norm_std)
    return pred[0].detach().cpu().numpy()


def _traj_ade(pred_xy: np.ndarray, gt_xy: np.ndarray) -> float:
    n = min(len(pred_xy), len(gt_xy))
    if n <= 0:
        return float("inf")
    diff = pred_xy[:n] - gt_xy[:n]
    return float(np.sqrt(np.sum(diff * diff, axis=1)).mean())


def _traj_path_len(xy: np.ndarray) -> float:
    if xy is None or len(xy) < 2:
        return 0.0
    d = xy[1:] - xy[:-1]
    return float(np.sqrt(np.sum(d * d, axis=1)).sum())


def _box_clarity_stats(image_path: Path, box_xyxy: Optional[Tuple[int, int, int, int]]) -> Tuple[float, int, int]:
    if box_xyxy is None:
        return 0.0, 0, 0
    img = cv2.imread(str(image_path))
    if img is None:
        return 0.0, 0, 0
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0, 0
    patch = img[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0, 0, 0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bh = int(y2 - y1)
    area = int((x2 - x1) * (y2 - y1))
    return sharp, bh, area


def draw_trajectory_demo(
    image_path: Path,
    title: str,
    obs_xy: np.ndarray,
    pred_xy: np.ndarray,
    out_path: Path,
    gt_future_xy: Optional[np.ndarray],
    line_thickness: int,
    point_radius: int,
    font_scale: float,
    target_box_size: int,
    use_chinese: bool,
    font_path: str,
    crop_size: int,
    crop_center: str,
    target_box_xyxy: Optional[Tuple[int, int, int, int]],
    hide_observed: bool,
    hide_target_point: bool,
    hide_target_label: bool,
) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Failed to load image: {image_path}")

    obs_plot = obs_xy.astype(np.float32).copy()
    pred_plot = pred_xy.astype(np.float32).copy()
    gt_plot = None if gt_future_xy is None else gt_future_xy.astype(np.float32).copy()

    if crop_size > 0:
        h, w = image.shape[:2]
        if crop_center == "obs_pred_mean":
            mix = np.concatenate([obs_plot, pred_plot], axis=0)
            cx, cy = float(np.mean(mix[:, 0])), float(np.mean(mix[:, 1]))
        else:
            cx, cy = float(obs_plot[-1, 0]), float(obs_plot[-1, 1])

        side = max(64, int(crop_size))
        half = side // 2
        x1 = int(round(cx)) - half
        y1 = int(round(cy)) - half
        x2 = x1 + side
        y2 = y1 + side

        x1 = max(0, min(x1, w - 2))
        y1 = max(0, min(y1, h - 2))
        x2 = min(w, max(x2, x1 + 2))
        y2 = min(h, max(y2, y1 + 2))

        crop = image[y1:y2, x1:x2]
        if crop.size > 0:
            sx = float(w) / float(max(1, x2 - x1))
            sy = float(h) / float(max(1, y2 - y1))
            image = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

            def _tf(arr: np.ndarray) -> np.ndarray:
                out = arr.copy()
                out[:, 0] = (out[:, 0] - x1) * sx
                out[:, 1] = (out[:, 1] - y1) * sy
                out[:, 0] = np.clip(out[:, 0], 0, w - 1)
                out[:, 1] = np.clip(out[:, 1], 0, h - 1)
                return out

            obs_plot = _tf(obs_plot)
            pred_plot = _tf(pred_plot)
            if gt_plot is not None:
                gt_plot = _tf(gt_plot)

    obs_i = np.round(obs_plot).astype(np.int32)
    pred_i = np.round(pred_plot).astype(np.int32)
    gt_i = None if gt_plot is None else np.round(gt_plot).astype(np.int32)

    # observed trajectory: green
    if not hide_observed:
        for i in range(1, len(obs_i)):
            cv2.line(image, tuple(obs_i[i - 1]), tuple(obs_i[i]), (0, 220, 0), line_thickness, cv2.LINE_AA)
        for p in obs_i:
            cv2.circle(image, tuple(p), point_radius, (0, 220, 0), -1, cv2.LINE_AA)

    # predicted trajectory: red
    if len(pred_i) > 0:
        cv2.line(image, tuple(obs_i[-1]), tuple(pred_i[0]), (0, 0, 255), line_thickness, cv2.LINE_AA)
    for i in range(1, len(pred_i)):
        cv2.line(image, tuple(pred_i[i - 1]), tuple(pred_i[i]), (0, 0, 255), line_thickness, cv2.LINE_AA)
    for p in pred_i:
        cv2.circle(image, tuple(p), point_radius, (0, 0, 255), -1, cv2.LINE_AA)

    # optional GT future trajectory: cyan
    if gt_i is not None and len(gt_i) > 0:
        cv2.line(image, tuple(obs_i[-1]), tuple(gt_i[0]), (255, 255, 0), max(1, line_thickness - 1), cv2.LINE_AA)
        for i in range(1, len(gt_i)):
            cv2.line(image, tuple(gt_i[i - 1]), tuple(gt_i[i]), (255, 255, 0), max(1, line_thickness - 1), cv2.LINE_AA)

    # Highlight target pedestrian.
    tx, ty = int(obs_i[-1, 0]), int(obs_i[-1, 1])
    if target_box_xyxy is None:
        half = max(16, int(target_box_size) // 2)
        x1, y1 = max(0, tx - half), max(0, ty - half)
        x2, y2 = min(image.shape[1] - 1, tx + half), min(image.shape[0] - 1, ty + half)
    else:
        x1, y1, x2, y2 = target_box_xyxy
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), max(2, line_thickness - 1), cv2.LINE_AA)
    if not hide_target_point:
        cv2.circle(image, (tx, ty), max(6, point_radius + 3), (0, 255, 255), 2, cv2.LINE_AA)
    if not hide_target_label:
        hint_x = max(10, tx - 140)
        hint_y = max(30, ty - 60)
        cv2.arrowedLine(image, (hint_x + 85, hint_y + 12), (tx, ty), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.18)
        image = _draw_text(
            image,
            "目标行人" if use_chinese else "Target Pedestrian",
            (hint_x, hint_y),
            (0, 255, 255),
            0.75,
            2,
            prefer_chinese=use_chinese,
            font_path=font_path,
        )

    image = _draw_text(image, title, (18, 18), (255, 255, 255), font_scale, 2, prefer_chinese=use_chinese, font_path=font_path)
    legend_line = "绿色:观测轨迹  红色:预测轨迹  黄色框:目标行人"
    if hide_observed:
        legend_line = "红色:预测轨迹  黄色框:目标行人"
    if not use_chinese:
        legend_line = "green: observed  red: predicted  yellow box: target"
        if hide_observed:
            legend_line = "red: predicted  yellow box: target"
    image = _draw_text(image, legend_line, (18, 52), (240, 240, 240), 0.62, 2, prefer_chinese=use_chinese, font_path=font_path)
    if gt_i is not None:
        image = _draw_text(
            image,
            "青色:真实未来轨迹" if use_chinese else "cyan: GT future",
            (18, 82),
            (240, 240, 240),
            0.62,
            2,
            prefer_chinese=use_chinese,
            font_path=font_path,
        )
    if crop_size > 0:
        image = _draw_text(
            image,
            f"局部放大: {crop_size}" if use_chinese else f"zoom crop={crop_size}",
            (18, 112),
            (240, 240, 240),
            0.62,
            2,
            prefer_chinese=use_chinese,
            font_path=font_path,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), image)
    if not ok:
        raise RuntimeError(f"Failed to save image: {out_path}")


def main() -> None:
    args = parse_args()
    _ensure_torch()
    repo_root = Path(__file__).resolve().parents[1]
    project = _resolve_path(repo_root, args.project)
    if not project.exists():
        raise FileNotFoundError(f"Project dir not found: {project}")

    output_dir = _resolve_path(repo_root, args.output_dir) if args.output_dir else (project / "trajectory_demo")
    output_dir.mkdir(parents=True, exist_ok=True)

    val_list = _resolve_path(repo_root, args.val_list)
    val_stems = read_stems(val_list)

    single_images_dir = _resolve_path(repo_root, args.single_images_dir)
    multimodal_images_dir = _resolve_path(repo_root, args.multimodal_images_dir)

    mm_render_dir = single_images_dir if args.render_on_rgb_for_all else multimodal_images_dir
    method_info = [
        ("single", "single", "单模态基线", "Single Baseline", single_images_dir),
        ("single_kd", "single_kd", "单模态蒸馏", "Single KD", single_images_dir),
        ("multimodal", "multimodal", "多模态基线", "Multimodal Baseline", mm_render_dir),
        ("multimodal_kd", "multimodal_kd", "多模态蒸馏", "Multimodal KD", mm_render_dir),
    ]

    device = _parse_device_arg(args.device)

    # Language decision: no more "????". If Chinese font unavailable, auto-fallback to English.
    font_path = args.font_path.strip()
    if args.text_lang == "en":
        use_chinese = False
    elif args.text_lang == "zh":
        use_chinese = _can_draw_chinese(font_path)
        if not use_chinese:
            print("[WARN] Chinese font unavailable, fallback to English text. Use --font-path to specify a Chinese font.")
    else:
        use_chinese = _can_draw_chinese(font_path)
        if not use_chinese:
            print("[INFO] Chinese font not found, using English text to avoid garbled characters.")

    method_tracks: Dict[str, Dict[int, Track]] = {}
    method_bundles: Dict[str, ModelBundle] = {}
    for key, folder, _, _, _ in method_info:
        traj_path = project / "trajectories" / folder / args.split / "trajectories.txt"
        weights = project / "trajectory_models" / folder / "best.pt"
        method_tracks[key] = load_tracks(traj_path)
        method_bundles[key] = load_model_bundle(weights, device, args.obs_len, args.pred_len)

    ref_bundle = method_bundles[args.ref_method]
    ref_tracks = method_tracks[args.ref_method]
    anchor_tid, anchor_idx = choose_anchor_sequence(
        ref_tracks,
        ref_bundle.obs_len,
        ref_bundle.pred_len,
        args.ref_track_id,
        args.ref_frame_id,
        args.anchor_policy,
        args.strict_ref_frame,
    )

    if args.prefer_clear_large and args.ref_track_id < 0:
        ref_labels_dir = project / "detections" / args.ref_method / "labels"
        ref_images_dir = single_images_dir if args.ref_method in ("single", "single_kd") else multimodal_images_dir
        best = _pick_best_large_clear_anchor(
            tracks=ref_tracks,
            obs_len=ref_bundle.obs_len,
            pred_len=ref_bundle.pred_len,
            val_stems=val_stems,
            images_dir=ref_images_dir,
            labels_dir=ref_labels_dir,
            ref_frame_id=args.ref_frame_id,
            min_h_px=args.min_box_height,
            min_area_px=args.min_box_area,
            min_aspect=args.min_box_aspect,
            max_aspect=args.max_box_aspect,
        )
        if best is not None:
            anchor_tid, anchor_idx = best
            print(f"[INFO] prefer-clear-large selected anchor: track={anchor_tid}, idx={anchor_idx}")

    anchor_track = ref_tracks[anchor_tid]
    anchor_frame = int(anchor_track.frames[anchor_idx])
    anchor_xy = anchor_track.xy[anchor_idx]

    method_meta = {k: (folder, title_zh, title_en, images_dir) for k, folder, title_zh, title_en, images_dir in method_info}
    method_order = [k for k, _, _, _, _ in method_info]

    def collect_method_result(
        method_key: str,
        target_frame: int,
        target_xy: np.ndarray,
        strict_same_frame: bool = False,
        frame_delta_override: Optional[int] = None,
    ) -> Dict[str, object]:
        folder, title_zh, title_en, images_dir = method_meta[method_key]
        bundle = method_bundles[method_key]
        tracks = method_tracks[method_key]
        labels_dir = project / "detections" / folder / "labels"
        frame_window = int(args.method_frame_window) if frame_delta_override is None else int(frame_delta_override)
        picked = choose_method_sequence_with_person_box(
            tracks=tracks,
            obs_len=bundle.obs_len,
            pred_len=bundle.pred_len,
            target_frame=target_frame,
            target_xy=target_xy,
            val_stems=val_stems,
            images_dir=images_dir,
            labels_dir=labels_dir,
            frame_window=frame_window,
            min_h_px=args.min_box_height,
            min_area_px=args.min_box_area,
            min_aspect=args.min_box_aspect,
            max_aspect=args.max_box_aspect,
        )
        if picked is not None:
            tid, end_idx = picked
        else:
            if strict_same_frame:
                raise RuntimeError(f"[{method_key}] no valid person-like track at frame={target_frame}")
            tid, end_idx = choose_method_sequence(
                tracks=tracks,
                obs_len=bundle.obs_len,
                pred_len=bundle.pred_len,
                target_frame=target_frame,
                target_xy=target_xy,
                max_frame_delta=max(0, int(frame_window)),
            )

        track = tracks[tid]
        obs_xy = track.xy[end_idx - bundle.obs_len + 1 : end_idx + 1]
        gt_future = track.xy[end_idx + 1 : end_idx + 1 + bundle.pred_len]
        pred_xy = run_inference(bundle, obs_xy, device=device)
        frame_id = int(track.frames[end_idx])
        if strict_same_frame and frame_id != int(target_frame):
            raise RuntimeError(f"[{method_key}] strict_same_frame mismatch: got {frame_id}, want {target_frame}")
        if frame_id < 0 or frame_id >= len(val_stems):
            raise RuntimeError(f"[{method_key}] frame_id={frame_id} out of list range.")
        stem = val_stems[frame_id]
        image_path = resolve_image_path(images_dir, stem)
        if image_path is None:
            raise FileNotFoundError(f"[{method_key}] image not found for stem '{stem}' in {images_dir}")

        target_box_xyxy: Optional[Tuple[int, int, int, int]] = None
        label_path = labels_dir / f"{stem}.txt"
        boxes = _read_yolo_det_boxes(label_path)
        img_for_box = cv2.imread(str(image_path))
        if img_for_box is not None and boxes:
            ih, iw = img_for_box.shape[:2]
            x_norm = float(obs_xy[-1, 0]) / max(1.0, float(iw))
            y_norm = float(obs_xy[-1, 1]) / max(1.0, float(ih))
            b = _find_closest_person_like_box_norm(
                boxes,
                x_norm=x_norm,
                y_norm=y_norm,
                img_w=iw,
                img_h=ih,
                min_h_px=args.min_box_height,
                min_area_px=args.min_box_area,
                min_aspect=args.min_box_aspect,
                max_aspect=args.max_box_aspect,
            )
            if b is None:
                b = _find_closest_box_norm(boxes, x_norm, y_norm)
            if b is not None:
                target_box_xyxy = _box_to_xyxy_px(b, iw, ih)

        return {
            "method_key": method_key,
            "title_zh": title_zh,
            "title_en": title_en,
            "track_id": int(tid),
            "frame_id": int(frame_id),
            "obs_xy": obs_xy,
            "gt_future": gt_future,
            "pred_xy": pred_xy,
            "image_path": image_path,
            "target_box_xyxy": target_box_xyxy,
            "normalization": bool(bundle.use_norm),
            "obs_len": int(bundle.obs_len),
            "pred_len": int(bundle.pred_len),
        }

    selected_results: Dict[str, Dict[str, object]] = {}
    kd_best_info: Dict[str, object] = {
        "enabled": bool(args.pick_kd_best or args.find_showcase),
        "mode": "showcase" if args.find_showcase else ("kd_best" if args.pick_kd_best else "off"),
        "constraints": {
            "min_margin": float(args.showcase_min_margin if args.find_showcase else args.kd_best_min_margin),
            "min_box_height": int(args.showcase_min_box_height),
            "min_sharpness": float(args.showcase_min_sharpness),
            "min_span": float(args.showcase_min_span),
            "min_kd_pred_path": float(args.showcase_min_kd_pred_path),
            "kd_vs_others_min_ratio": float(args.showcase_kd_vs_others_min_ratio),
        },
    }

    if args.pick_kd_best or args.find_showcase:
        stride = max(1, int(args.showcase_stride if args.find_showcase else args.kd_best_stride))
        max_candidates = max(1, int(args.showcase_max_candidates if args.find_showcase else args.kd_best_max_candidates))
        min_margin_req = float(args.showcase_min_margin if args.find_showcase else args.kd_best_min_margin)
        candidates: List[Tuple[float, int, int]] = []
        ref_ids = [args.ref_track_id] if args.ref_track_id >= 0 else list(ref_tracks.keys())
        for tid in ref_ids:
            if tid not in ref_tracks:
                continue
            t = ref_tracks[tid]
            idxs = valid_end_indices(t, ref_bundle.obs_len, ref_bundle.pred_len)
            if len(idxs) == 0:
                continue
            sampled = idxs[::stride]
            if sampled[-1] != idxs[-1]:
                sampled = np.concatenate([sampled, idxs[-1:]], axis=0)
            for end_idx in sampled:
                frame_id = int(t.frames[end_idx])
                if args.ref_frame_id >= 0 and abs(frame_id - args.ref_frame_id) > max(1, int(args.method_frame_window)):
                    continue
                quick = float(t.xy[end_idx, 1]) + 0.01 * len(t.xy)
                candidates.append((quick, int(tid), int(end_idx)))

        candidates.sort(key=lambda x: x[0], reverse=True)
        candidates = candidates[:max_candidates]

        best_margin = -1e18
        best_payload: Optional[Tuple[int, int, Dict[str, Dict[str, object]], Dict[str, float], float, int, int]] = None
        best_rank: Optional[Tuple[float, float, float]] = None

        for _, tid, end_idx in candidates:
            t = ref_tracks[tid]
            target_frame = int(t.frames[end_idx])
            target_xy = t.xy[end_idx]
            try:
                local_results: Dict[str, Dict[str, object]] = {}
                local_ades: Dict[str, float] = {}
                for mk in method_order:
                    res = collect_method_result(
                        mk,
                        target_frame,
                        target_xy,
                        strict_same_frame=bool(args.find_showcase),
                        frame_delta_override=0 if args.find_showcase else None,
                    )
                    local_results[mk] = res
                    local_ades[mk] = _traj_ade(np.asarray(res["pred_xy"]), np.asarray(res["gt_future"]))
            except Exception:
                continue

            kd_err = local_ades.get("multimodal_kd", float("inf"))
            other_errs = [local_ades[k] for k in method_order if k != "multimodal_kd"]
            if len(other_errs) < 1:
                continue
            margin = min(other_errs) - kd_err
            ref_res = local_results.get("multimodal_kd")
            sharp, box_h, _ = (0.0, 0, 0)
            if ref_res is not None:
                sharp, box_h, _ = _box_clarity_stats(
                    Path(str(ref_res["image_path"])),
                    ref_res.get("target_box_xyxy"),  # type: ignore[arg-type]
                )

            if args.find_showcase:
                if margin < min_margin_req:
                    continue
                if box_h < int(args.showcase_min_box_height):
                    continue
                if sharp < float(args.showcase_min_sharpness):
                    continue
                kd_res = local_results.get("multimodal_kd")
                if kd_res is None:
                    continue
                gt_future_arr = np.asarray(kd_res["gt_future"])
                obs_arr = np.asarray(kd_res["obs_xy"])
                if len(gt_future_arr) < 1 or len(obs_arr) < 1:
                    continue
                span = float(np.linalg.norm(gt_future_arr[-1] - obs_arr[-1]))
                if span < float(args.showcase_min_span):
                    continue
                kd_pred_path = _traj_path_len(np.asarray(kd_res["pred_xy"]))
                if kd_pred_path < float(args.showcase_min_kd_pred_path):
                    continue
                other_paths: List[float] = []
                for mk in method_order:
                    if mk == "multimodal_kd":
                        continue
                    other_paths.append(_traj_path_len(np.asarray(local_results[mk]["pred_xy"])))
                med_other = float(np.median(np.array(other_paths, dtype=np.float32))) if other_paths else 0.0
                if med_other > 1e-6:
                    ratio = kd_pred_path / med_other
                else:
                    ratio = 1.0
                if ratio < float(args.showcase_kd_vs_others_min_ratio):
                    continue
                # Primary: KD ADE smaller; Secondary: margin larger; Tertiary: clearer/larger person.
                rank = (kd_err, -margin, -(0.4 * float(box_h) + 0.02 * float(sharp)))
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_margin = margin
                    best_payload = (tid, end_idx, local_results, local_ades, sharp, box_h, int(target_frame))
            else:
                if margin > best_margin:
                    best_margin = margin
                    best_payload = (tid, end_idx, local_results, local_ades, sharp, box_h, int(target_frame))

        if best_payload is not None:
            best_tid, best_end_idx, local_results, local_ades, best_sharp, best_box_h, picked_frame = best_payload
            if best_margin >= min_margin_req:
                anchor_tid, anchor_idx = int(best_tid), int(best_end_idx)
                anchor_track = ref_tracks[anchor_tid]
                anchor_frame = int(anchor_track.frames[anchor_idx])
                anchor_xy = anchor_track.xy[anchor_idx]
                selected_results = local_results
            kd_best_info = {
                "enabled": True,
                "best_margin": float(best_margin),
                "accepted": bool(best_margin >= min_margin_req),
                "ades": {k: float(v) for k, v in local_ades.items()},
                "min_margin_required": float(min_margin_req),
                "candidate_count": int(len(candidates)),
                "anchor_track_id": int(best_tid),
                "anchor_end_idx": int(best_end_idx),
                "picked_frame": int(picked_frame),
                "target_box_height": int(best_box_h),
                "target_box_sharpness": float(best_sharp),
                "same_frame_for_all_methods": bool(args.find_showcase),
            }
            print(f"[INFO] KD-best search margin={best_margin:.4f}, accepted={kd_best_info['accepted']}")
        else:
            kd_best_info = {"enabled": True, "accepted": False, "candidate_count": int(len(candidates)), "reason": "no valid candidate"}
            print("[WARN] KD-best search found no valid candidate, fallback to normal anchor.")

    if args.find_showcase and not selected_results:
        raise RuntimeError(
            "find-showcase did not find a valid sample that satisfies all constraints. "
            "Try lowering --showcase-min-margin / --showcase-min-box-height / --showcase-min-sharpness."
        )

    summary = {
        "project": project.as_posix(),
        "output_dir": output_dir.as_posix(),
        "render_on_rgb_for_all": bool(args.render_on_rgb_for_all),
        "kd_best_search": kd_best_info,
        "anchor": {
            "method": args.ref_method,
            "track_id": int(anchor_tid),
            "frame_id": int(anchor_frame),
            "xy": [float(anchor_xy[0]), float(anchor_xy[1])],
        },
        "methods": {},
    }

    for key in method_order:
        if key in selected_results:
            res = selected_results[key]
        else:
            res = collect_method_result(key, anchor_frame, anchor_xy)

        out_path = output_dir / f"{key}.jpg"
        title = f"{res['title_zh'] if use_chinese else res['title_en']} | frame={res['frame_id']} track={res['track_id']}"
        draw_trajectory_demo(
            image_path=Path(str(res["image_path"])),
            title=title,
            obs_xy=np.asarray(res["obs_xy"]),
            pred_xy=np.asarray(res["pred_xy"]),
            out_path=out_path,
            gt_future_xy=np.asarray(res["gt_future"]) if args.draw_gt_future else None,
            line_thickness=max(1, int(args.line_thickness)),
            point_radius=max(1, int(args.point_radius)),
            font_scale=max(0.3, float(args.font_scale)),
            target_box_size=max(24, int(args.target_box_size)),
            use_chinese=bool(use_chinese),
            font_path=font_path,
            crop_size=max(0, int(args.crop_size)),
            crop_center=args.crop_center,
            target_box_xyxy=res["target_box_xyxy"],  # type: ignore[arg-type]
            hide_observed=bool(args.hide_observed),
            hide_target_point=bool(args.hide_target_point),
            hide_target_label=bool(args.hide_target_label),
        )

        summary["methods"][key] = {
            "title": res["title_zh"] if use_chinese else res["title_en"],
            "frame_id": int(res["frame_id"]),
            "track_id": int(res["track_id"]),
            "image": Path(str(res["image_path"])).as_posix(),
            "output": out_path.as_posix(),
            "obs_len": int(res["obs_len"]),
            "pred_len": int(res["pred_len"]),
            "normalization": bool(res["normalization"]),
            "ade": _traj_ade(np.asarray(res["pred_xy"]), np.asarray(res["gt_future"])),
            "crop_size": int(max(0, int(args.crop_size))),
            "target_box_xyxy": list(res["target_box_xyxy"]) if res["target_box_xyxy"] is not None else None,
        }
        print(f"[OK] {key}: {out_path}")

    summary_path = output_dir / "demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Summary: {summary_path}")


if __name__ == "__main__":
    main()
