#!/usr/bin/env python3
"""
Realtime-like trajectory prediction demo on a video.

Pipeline per frame:
1) YOLO11 pedestrian detection + tracking IDs (Ultralytics track mode)
2) Build online history per ID from bbox centers
3) Social-LSTM predicts future trajectory from last obs_len points
4) Draw bbox, observed trail, and predicted future on frame
5) Save output video (optionally display window)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from dataclasses import dataclass, field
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime trajectory prediction demo on video")
    parser.add_argument("--video", type=str, required=True, help="Input video path")
    parser.add_argument("--det-weights", type=str, required=True, help="YOLO detection weights (best.pt)")
    parser.add_argument("--traj-weights", type=str, required=True, help="Trajectory model weights (best.pt)")
    parser.add_argument("--output", type=str, default="", help="Output video path")
    parser.add_argument("--save-json", type=str, default="", help="Optional summary json path")

    parser.add_argument("--device", type=str, default="0", help="0/cuda:0/cpu")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU")
    parser.add_argument(
        "--classes",
        type=str,
        default="",
        help="Class filter, e.g. '0' or '0,1'. Empty means no class filtering.",
    )
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Tracker config for Ultralytics")

    parser.add_argument("--obs-len", type=int, default=0, help="Override obs_len (0 uses traj checkpoint config)")
    parser.add_argument("--pred-len", type=int, default=0, help="Override pred_len (0 uses traj checkpoint config)")
    parser.add_argument("--point-mode", type=str, default="bottom", choices=["center", "bottom"], help="Trajectory point from bbox")

    parser.add_argument("--trail-len", type=int, default=30, help="Observed trail length drawn on frame")
    parser.add_argument("--max-track-history", type=int, default=120, help="Max history points kept per ID")
    parser.add_argument("--max-miss", type=int, default=45, help="Drop a track if missing this many frames")
    parser.add_argument("--frame-step", type=int, default=1, help="Process every N frames (>=1)")

    parser.add_argument("--line-thickness", type=int, default=3, help="Line thickness")
    parser.add_argument("--point-radius", type=int, default=3, help="Point radius")
    parser.add_argument("--show", action="store_true", help="Display real-time window")
    parser.add_argument("--window-name", type=str, default="Realtime Trajectory Demo", help="Display window title")
    return parser.parse_args()


def _ensure_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch not installed in this environment.")


def _parse_device_arg(device_arg: str) -> str:
    dev = str(device_arg).strip().lower()
    if dev.isdigit():
        return f"cuda:{dev}"
    if dev == "cuda":
        return "cuda:0"
    if dev in ("cpu",):
        return "cpu"
    if dev.startswith("cuda:"):
        return dev
    raise RuntimeError(f"Invalid --device: {device_arg}")


def _parse_classes_arg(classes_arg: str) -> Optional[List[int]]:
    s = str(classes_arg).strip()
    if not s:
        return None
    out: List[int] = []
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    return out if out else None


@dataclass
class TrajModelBundle:
    model: SocialLSTM
    obs_len: int
    pred_len: int
    use_norm: bool
    norm_mean: torch.Tensor
    norm_std: torch.Tensor


@dataclass
class OnlineTrack:
    points: deque = field(default_factory=lambda: deque(maxlen=120))
    last_pred: Optional[np.ndarray] = None
    last_bbox: Optional[Tuple[int, int, int, int]] = None
    last_conf: float = 0.0
    last_seen: int = -1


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


def load_trajectory_model(weights: Path, device: torch.device, obs_len_override: int, pred_len_override: int) -> TrajModelBundle:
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
        raise RuntimeError(f"Invalid trajectory checkpoint: missing model_state_dict: {weights}")
    model.load_state_dict(state)
    model.eval()

    norm_cfg = ckpt.get("normalization", {})
    use_norm = bool(norm_cfg.get("enabled", False))
    norm_mean = torch.tensor(norm_cfg.get("mean", [0.0, 0.0]), dtype=torch.float32)
    norm_std = torch.tensor(norm_cfg.get("std", [1.0, 1.0]), dtype=torch.float32)
    norm_std = torch.clamp(norm_std, min=1e-6)

    return TrajModelBundle(
        model=model,
        obs_len=obs_len,
        pred_len=pred_len,
        use_norm=use_norm,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )


def predict_future(bundle: TrajModelBundle, obs_xy: np.ndarray, device: torch.device) -> np.ndarray:
    obs = torch.from_numpy(obs_xy.astype(np.float32)).unsqueeze(0).to(device)
    if bundle.use_norm:
        obs = _normalize_xy(obs, bundle.norm_mean, bundle.norm_std)
    seq_start_end = torch.tensor([[0, 1]], dtype=torch.long, device=device)
    with torch.no_grad():
        pred = bundle.model(obs, seq_start_end, bundle.pred_len)
    if bundle.use_norm:
        pred = _denormalize_xy(pred, bundle.norm_mean, bundle.norm_std)
    return pred[0].detach().cpu().numpy()


def _bbox_to_point(x1: float, y1: float, x2: float, y2: float, mode: str) -> Tuple[float, float]:
    cx = (x1 + x2) * 0.5
    if mode == "bottom":
        return cx, y2
    return cx, (y1 + y2) * 0.5


def _draw_track_overlay(
    frame: np.ndarray,
    tid: int,
    track: OnlineTrack,
    trail_len: int,
    line_thickness: int,
    point_radius: int,
) -> None:
    x1 = y1 = x2 = y2 = None
    if track.last_bbox is not None:
        x1, y1, x2, y2 = track.last_bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), max(1, line_thickness - 1), cv2.LINE_AA)
        cv2.putText(
            frame,
            f"ID {tid} {track.last_conf:.2f}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    pts = np.array(list(track.points), dtype=np.float32)
    if len(pts) > 0:
        pts = pts[-max(2, int(trail_len)) :]
        p = np.round(pts).astype(np.int32)
        for i in range(1, len(p)):
            cv2.line(frame, tuple(p[i - 1]), tuple(p[i]), (0, 220, 0), line_thickness, cv2.LINE_AA)
        cv2.circle(frame, tuple(p[-1]), max(2, point_radius + 1), (0, 220, 0), -1, cv2.LINE_AA)

    if track.last_pred is not None and len(track.last_pred) > 0 and len(pts) > 0:
        pred_i = np.round(track.last_pred).astype(np.int32)
        last = tuple(np.round(pts[-1]).astype(np.int32))
        cv2.line(frame, last, tuple(pred_i[0]), (0, 0, 255), line_thickness, cv2.LINE_AA)
        for i in range(1, len(pred_i)):
            cv2.line(frame, tuple(pred_i[i - 1]), tuple(pred_i[i]), (0, 0, 255), line_thickness, cv2.LINE_AA)
        for pxy in pred_i:
            cv2.circle(frame, tuple(pxy), max(1, point_radius), (0, 0, 255), -1, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    _ensure_torch()

    repo_root = Path(__file__).resolve().parents[1]
    video_path = Path(args.video).expanduser()
    if not video_path.is_absolute():
        video_path = (repo_root / video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    det_weights = Path(args.det_weights)
    if not det_weights.is_absolute():
        det_weights = (repo_root / det_weights).resolve()
    traj_weights = Path(args.traj_weights)
    if not traj_weights.is_absolute():
        traj_weights = (repo_root / traj_weights).resolve()
    if not det_weights.exists():
        raise FileNotFoundError(f"Detection weights not found: {det_weights}")
    if not traj_weights.exists():
        raise FileNotFoundError(f"Trajectory weights not found: {traj_weights}")

    if args.output:
        out_path = Path(args.output)
        if not out_path.is_absolute():
            out_path = (repo_root / out_path).resolve()
    else:
        out_path = video_path.with_name(f"{video_path.stem}_traj_demo.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.save_json:
        summary_path = Path(args.save_json)
        if not summary_path.is_absolute():
            summary_path = (repo_root / summary_path).resolve()
    else:
        summary_path = out_path.with_suffix(".json")

    device_str = _parse_device_arg(args.device)
    if device_str.startswith("cuda") and (torch is None or not torch.cuda.is_available()):
        print("[WARN] CUDA not available, fallback to CPU.")
        device_str = "cpu"
    torch_device = torch.device(device_str)
    classes_filter = _parse_classes_arg(args.classes)

    from ultralytics import YOLO  # lazy import

    det_model = YOLO(str(det_weights))
    traj_bundle = load_trajectory_model(traj_weights, torch_device, args.obs_len, args.pred_len)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-6:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output video: {out_path}")

    tracks: Dict[int, OnlineTrack] = {}
    max_hist = max(20, int(args.max_track_history))
    frame_idx = 0
    start_t = time.time()
    infer_frames = 0
    detections_total = 0
    frames_with_dets = 0
    frames_with_ids = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        do_infer = (frame_idx - 1) % max(1, int(args.frame_step)) == 0
        active_ids = set()

        if do_infer:
            results = det_model.track(
                source=frame,
                persist=True,
                tracker=args.tracker,
                conf=float(args.conf),
                iou=float(args.iou),
                imgsz=int(args.imgsz),
                device=device_str,
                classes=classes_filter,
                verbose=False,
            )
            infer_frames += 1

            if results and len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None and boxes.xyxy is not None:
                    xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                    n_det = int(len(xyxy))
                    detections_total += n_det
                    if n_det > 0:
                        frames_with_dets += 1

                    if boxes.id is not None:
                        ids = boxes.id.detach().cpu().numpy().astype(np.int32)
                    else:
                        ids = None
                    confs = boxes.conf.detach().cpu().numpy().astype(np.float32) if boxes.conf is not None else np.ones(n_det, dtype=np.float32)

                    if ids is not None and len(ids) == n_det:
                        frames_with_ids += 1
                        for i in range(n_det):
                            tid = int(ids[i])
                            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                            conf = float(confs[i]) if i < len(confs) else 1.0
                            cx, cy = _bbox_to_point(x1, y1, x2, y2, args.point_mode)

                            st = tracks.get(tid)
                            if st is None:
                                st = OnlineTrack(points=deque(maxlen=max_hist))
                                tracks[tid] = st
                            st.points.append((cx, cy))
                            st.last_bbox = (int(x1), int(y1), int(x2), int(y2))
                            st.last_conf = conf
                            st.last_seen = frame_idx
                            active_ids.add(tid)

                            if len(st.points) >= traj_bundle.obs_len:
                                obs_xy = np.array(list(st.points)[-traj_bundle.obs_len :], dtype=np.float32)
                                st.last_pred = predict_future(traj_bundle, obs_xy, torch_device)
                    else:
                        # Fallback: draw detections even when tracker IDs are unavailable.
                        for i in range(n_det):
                            x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
                            conf = float(confs[i]) if i < len(confs) else 1.0
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2, cv2.LINE_AA)
                            cv2.putText(
                                frame,
                                f"DET {conf:.2f}",
                                (x1, max(18, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (255, 200, 0),
                                2,
                                cv2.LINE_AA,
                            )

        # Drop stale tracks
        for tid in list(tracks.keys()):
            if frame_idx - tracks[tid].last_seen > max(1, int(args.max_miss)):
                del tracks[tid]

        # Draw overlays
        for tid, st in tracks.items():
            _draw_track_overlay(
                frame=frame,
                tid=tid,
                track=st,
                trail_len=max(2, int(args.trail_len)),
                line_thickness=max(1, int(args.line_thickness)),
                point_radius=max(1, int(args.point_radius)),
            )

        elapsed = max(1e-6, time.time() - start_t)
        cur_fps = frame_idx / elapsed
        cv2.putText(frame, f"Frames: {frame_idx}/{frame_count if frame_count > 0 else '?'}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Tracks: {len(tracks)}  Dets(all): {detections_total}  FPS: {cur_fps:.1f}", (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "green: observed  red: predicted", (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 2, cv2.LINE_AA)

        writer.write(frame)
        if args.show:
            cv2.imshow(args.window_name, frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    total_elapsed = max(1e-6, time.time() - start_t)
    summary = {
        "input_video": str(video_path),
        "output_video": str(out_path),
        "det_weights": str(det_weights),
        "traj_weights": str(traj_weights),
        "device": device_str,
        "frames_processed": frame_idx,
        "inference_frames": infer_frames,
        "avg_fps_total": frame_idx / total_elapsed,
        "classes_filter": classes_filter,
        "detections_total": int(detections_total),
        "frames_with_dets": int(frames_with_dets),
        "frames_with_ids": int(frames_with_ids),
        "obs_len": traj_bundle.obs_len,
        "pred_len": traj_bundle.pred_len,
        "normalization": bool(traj_bundle.use_norm),
        "point_mode": args.point_mode,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved video: {out_path}")
    print(f"[OK] Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
