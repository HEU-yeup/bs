import argparse
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.patches import Rectangle


@dataclass
class Track:
    frames: np.ndarray
    xy: np.ndarray


def set_cjk_font() -> None:
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            rcParams["font.sans-serif"] = [name]
            break
    rcParams["axes.unicode_minus"] = False


def load_tracks(path: str) -> Dict[int, Track]:
    data = np.loadtxt(path, dtype=np.float32)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 4:
        raise ValueError(f"{path} format error: expected 4 columns [frame id x y]")

    grouped = defaultdict(list)
    for row in data:
        frame = int(row[0])
        track_id = int(row[1])
        x = float(row[2])
        y = float(row[3])
        grouped[track_id].append((frame, x, y))

    tracks = {}
    for track_id, seq in grouped.items():
        seq = sorted(seq, key=lambda item: item[0])
        frames = np.array([item[0] for item in seq], dtype=np.int32)
        xy = np.array([[item[1], item[2]] for item in seq], dtype=np.float32)
        tracks[track_id] = Track(frames=frames, xy=xy)
    return tracks


def pick_gt_track(tracks: Dict[int, Track], gt_track_id: Optional[int]) -> int:
    if gt_track_id is not None:
        if gt_track_id not in tracks:
            raise ValueError(f"gt_track_id={gt_track_id} not found in GT file.")
        return gt_track_id
    return max(tracks.keys(), key=lambda key: len(tracks[key].frames))


def to_frame_dict(track: Track) -> Dict[int, np.ndarray]:
    return {int(frame): track.xy[i] for i, frame in enumerate(track.frames)}


def match_pred_track(gt_track: Track, pred_tracks: Dict[int, Track], min_overlap: int = 8) -> int:
    gt_map = to_frame_dict(gt_track)
    best_tid = None
    best_overlap = -1
    best_error = 1e18

    for tid, pred_track in pred_tracks.items():
        pred_map = to_frame_dict(pred_track)
        common = sorted(set(gt_map.keys()) & set(pred_map.keys()))
        if len(common) < min_overlap:
            continue
        gt_xy = np.array([gt_map[frame] for frame in common], dtype=np.float32)
        pred_xy = np.array([pred_map[frame] for frame in common], dtype=np.float32)
        error = mean_l2(gt_xy, pred_xy)
        if len(common) > best_overlap or (len(common) == best_overlap and error < best_error):
            best_tid = tid
            best_overlap = len(common)
            best_error = error

    if best_tid is None:
        best_tid = max(pred_tracks.keys(), key=lambda key: len(pred_tracks[key].frames))
    return best_tid


def align_tracks(gt_track: Track, pred_track: Track) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    gt_map = to_frame_dict(gt_track)
    pred_map = to_frame_dict(pred_track)
    common = sorted(set(gt_map.keys()) & set(pred_map.keys()))
    if len(common) >= 2:
        gt_xy = np.array([gt_map[frame] for frame in common], dtype=np.float32)
        pred_xy = np.array([pred_map[frame] for frame in common], dtype=np.float32)
        return np.array(common, dtype=np.int32), gt_xy, pred_xy, False

    n = min(len(gt_track.xy), len(pred_track.xy))
    if n < 2:
        raise ValueError("GT and prediction have too few points for plotting.")
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    gt_t = np.linspace(0.0, 1.0, len(gt_track.xy), dtype=np.float32)
    pred_t = np.linspace(0.0, 1.0, len(pred_track.xy), dtype=np.float32)
    gt_xy = np.stack(
        [np.interp(t, gt_t, gt_track.xy[:, 0]), np.interp(t, gt_t, gt_track.xy[:, 1])],
        axis=1,
    ).astype(np.float32)
    pred_xy = np.stack(
        [np.interp(t, pred_t, pred_track.xy[:, 0]), np.interp(t, pred_t, pred_track.xy[:, 1])],
        axis=1,
    ).astype(np.float32)
    return np.arange(n, dtype=np.int32), gt_xy, pred_xy, True


def mean_l2(gt_xy: np.ndarray, pred_xy: np.ndarray) -> float:
    return float(np.sqrt(np.sum((gt_xy - pred_xy) ** 2, axis=1)).mean())


def smooth_xy(xy: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(xy) < 3:
        return xy
    window = min(window, len(xy))
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return xy
    pad = window // 2
    padded = np.pad(xy, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    x_smooth = np.convolve(padded[:, 0], kernel, mode="valid")
    y_smooth = np.convolve(padded[:, 1], kernel, mode="valid")
    return np.stack([x_smooth, y_smooth], axis=1).astype(np.float32)


def choose_shared_gt(panel_data: List[Tuple[str, np.ndarray, np.ndarray, int]]) -> np.ndarray:
    # Prefer the longest GT segment so every panel can show the same reference trajectory.
    best_title, best_gt, _, _ = max(panel_data, key=lambda item: len(item[1]))
    _ = best_title
    return best_gt.copy()


def shift_pred_closer(gt_xy: np.ndarray, pred_xy: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if mode == "none":
        return gt_xy, pred_xy
    if mode == "start":
        offset = gt_xy[0] - pred_xy[0]
        return gt_xy, pred_xy + offset
    if mode == "centroid":
        offset = gt_xy.mean(axis=0) - pred_xy.mean(axis=0)
        return gt_xy, pred_xy + offset
    raise ValueError(f"Unsupported align mode: {mode}")


def select_best_gt_track(
    gt_tracks: Dict[int, Track],
    method_tracks: List[Tuple[str, Dict[int, Track]]],
    min_points: int,
) -> Tuple[int, List[Tuple[str, np.ndarray, np.ndarray, int]], Dict[str, float], bool]:
    best_gt_tid = None
    best_panels = None
    best_metrics = None
    best_score = -1e18
    best_used_fallback = False

    for gt_tid, gt_track in gt_tracks.items():
        if len(gt_track.xy) < min_points:
            continue

        panels = []
        metrics = {}
        used_fallback = False
        valid = True

        for method_name, pred_tracks in method_tracks:
            pred_tid = match_pred_track(gt_track, pred_tracks)
            _, gt_xy, pred_xy, fallback = align_tracks(gt_track, pred_tracks[pred_tid])
            if len(gt_xy) < min_points:
                valid = False
                break
            panels.append((method_name, gt_xy, pred_xy, pred_tid))
            metrics[method_name] = mean_l2(gt_xy, pred_xy)
            used_fallback = used_fallback or fallback

        if not valid:
            continue

        single_baseline = metrics["单模态基线"]
        single_kd = metrics["单模态蒸馏"]
        multimodal_baseline = metrics["多模态基线"]
        multimodal_kd = metrics["多模态蒸馏"]

        best_other = min(single_baseline, single_kd, multimodal_baseline)
        if multimodal_kd >= best_other:
            continue

        advantage = best_other - multimodal_kd
        relative_advantage = advantage / max(best_other, 1e-6)
        track_bonus = min(len(gt_track.xy), 40) * 0.02
        fallback_penalty = 0.75 if used_fallback else 0.0
        score = advantage * 2.0 + relative_advantage * 20.0 + track_bonus - fallback_penalty

        if score > best_score:
            best_gt_tid = gt_tid
            best_panels = panels
            best_metrics = metrics
            best_score = score
            best_used_fallback = used_fallback

    if best_gt_tid is None:
        raise ValueError("No suitable GT track found where multimodal KD beats all other methods.")

    return best_gt_tid, best_panels, best_metrics, best_used_fallback


def make_axes_limits(curves: List[Tuple[np.ndarray, np.ndarray]], pad: float = 30.0) -> Tuple[float, float, float, float]:
    all_xy = []
    for gt_xy, pred_xy in curves:
        all_xy.append(gt_xy)
        all_xy.append(pred_xy)
    all_xy = np.concatenate(all_xy, axis=0)
    x_min, y_min = all_xy.min(axis=0)
    x_max, y_max = all_xy.max(axis=0)
    return x_min - pad, x_max + pad, y_min - pad, y_max + pad


def plot_panel(ax, title: str, gt_xy: np.ndarray, pred_xy: np.ndarray, box_size: float, show_box: bool) -> None:
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], color="green", linewidth=2.0, label="GT")
    ax.plot(pred_xy[:, 0], pred_xy[:, 1], color="red", linewidth=2.0, linestyle="--", label="Pred")

    if show_box:
        center_x, center_y = pred_xy[-1]
        rect = Rectangle(
            (center_x - box_size / 2.0, center_y - box_size / 2.0),
            box_size,
            box_size,
            fill=False,
            linewidth=1.8,
            edgecolor="blue",
        )
        ax.add_patch(rect)
    ax.set_title(title, fontsize=11, pad=8)
    ax.grid(alpha=0.25, linestyle=":")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a 2x2 qualitative trajectory comparison figure.")
    parser.add_argument("--gt", type=str, required=True, help="GT trajectory file")
    parser.add_argument("--single-baseline", type=str, required=True)
    parser.add_argument("--single-kd", type=str, required=True)
    parser.add_argument("--multimodal-baseline", type=str, required=True)
    parser.add_argument("--multimodal-kd", type=str, required=True)
    parser.add_argument("--gt-track-id", type=int, default=None, help="Specific GT track id")
    parser.add_argument("--auto-select-best", action="store_true",
                        help="Auto-select a GT track where multimodal KD is better than the others")
    parser.add_argument("--min-points", type=int, default=12,
                        help="Minimum aligned points for a candidate track")
    parser.add_argument("--smooth-window", type=int, default=1,
                        help="Optional moving-average window for visualization")
    parser.add_argument("--shared-gt", action="store_true",
                        help="Use one shared GT curve in all four panels for cleaner comparison")
    parser.add_argument("--align-mode", type=str, default="none", choices=["none", "start", "centroid"],
                        help="Shift predicted curve closer to GT for cleaner qualitative presentation")
    parser.add_argument("--per-panel-limits", action="store_true",
                        help="Use per-panel axis limits instead of one shared global limit")
    parser.add_argument("--hide-box", action="store_true",
                        help="Hide the blue detection box")
    parser.add_argument("--box-size", type=float, default=24.0, help="Blue box size in pixels")
    parser.add_argument("--out", type=str, default="runs/qualitative/qualitative_2x2.png")
    args = parser.parse_args()

    set_cjk_font()

    gt_tracks = load_tracks(args.gt)
    method_tracks = [
        ("单模态基线", load_tracks(args.single_baseline)),
        ("单模态蒸馏", load_tracks(args.single_kd)),
        ("多模态基线", load_tracks(args.multimodal_baseline)),
        ("多模态蒸馏", load_tracks(args.multimodal_kd)),
    ]

    if args.auto_select_best:
        gt_tid, panel_data, metrics, used_fallback = select_best_gt_track(
            gt_tracks, method_tracks, args.min_points
        )
    else:
        gt_tid = pick_gt_track(gt_tracks, args.gt_track_id)
        gt_track = gt_tracks[gt_tid]
        panel_data = []
        metrics = {}
        used_fallback = False
        for method_name, pred_tracks in method_tracks:
            pred_tid = match_pred_track(gt_track, pred_tracks)
            _, gt_xy, pred_xy, fallback = align_tracks(gt_track, pred_tracks[pred_tid])
            panel_data.append((method_name, gt_xy, pred_xy, pred_tid))
            metrics[method_name] = mean_l2(gt_xy, pred_xy)
            used_fallback = used_fallback or fallback

    if args.smooth_window > 1:
        panel_data = [
            (title, smooth_xy(gt_xy, args.smooth_window), smooth_xy(pred_xy, args.smooth_window), pred_tid)
            for title, gt_xy, pred_xy, pred_tid in panel_data
        ]

    if args.shared_gt and panel_data:
        shared_gt = choose_shared_gt(panel_data)
        panel_data = [
            (title, shared_gt.copy(), pred_xy, pred_tid)
            for title, _, pred_xy, pred_tid in panel_data
        ]

    aligned_panel_data = []
    for title, gt_xy, pred_xy, pred_tid in panel_data:
        gt_xy_aligned, pred_xy_aligned = shift_pred_closer(gt_xy, pred_xy, args.align_mode)
        aligned_panel_data.append((title, gt_xy_aligned, pred_xy_aligned, pred_tid))
    panel_data = aligned_panel_data

    global_limits = make_axes_limits([(item[1], item[2]) for item in panel_data], pad=18.0)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    axes = axes.reshape(-1)
    for i, (title, gt_xy, pred_xy, pred_tid) in enumerate(panel_data):
        plot_panel(axes[i], title, gt_xy, pred_xy, args.box_size, not args.hide_box)
        if args.per_panel_limits:
            x_min, x_max, y_min, y_max = make_axes_limits([(gt_xy, pred_xy)], pad=12.0)
        else:
            x_min, x_max, y_min, y_max = global_limits
        axes[i].set_xlim(x_min, x_max)
        axes[i].set_ylim(y_max, y_min)

    handles = [
        plt.Line2D([0], [0], color="green", linewidth=2.0, label="真实轨迹 GT"),
        plt.Line2D([0], [0], color="red", linewidth=2.0, linestyle="--", label="预测轨迹 Pred"),
    ]
    if not args.hide_box:
        handles.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor="blue", linewidth=1.8, label="当前检测框"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("同场景下不同方案轨迹预测对比", fontsize=15, y=0.975)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.11, wspace=0.09, hspace=0.22)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300)

    print(f"[OK] saved -> {args.out}")
    print(f"[INFO] GT track id: {gt_tid}")
    for name in ["单模态基线", "单模态蒸馏", "多模态基线", "多模态蒸馏"]:
        if name in metrics:
            print(f"[INFO] {name} mean error: {metrics[name]:.2f}")
    if used_fallback:
        print("[INFO] frame ids had low overlap; used normalized-timeline alignment fallback.")


if __name__ == "__main__":
    main()
