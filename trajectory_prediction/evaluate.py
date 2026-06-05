#!/usr/bin/env python3
"""Trajectory prediction evaluation for Social-LSTM.

Supports checkpoints with normalization stats saved by trajectory_prediction/train.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import TrajectoryDataset, collate_fn
from models.social_lstm import SocialLSTM


def _normalize_xy(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    m = mean.to(x.device, dtype=x.dtype).view(1, 1, 2)
    s = std.to(x.device, dtype=x.dtype).view(1, 1, 2)
    return (x - m) / s


def _denormalize_xy(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    m = mean.to(x.device, dtype=x.dtype).view(1, 1, 2)
    s = std.to(x.device, dtype=x.dtype).view(1, 1, 2)
    return x * s + m


def compute_ade(pred_traj: torch.Tensor, gt_traj: torch.Tensor) -> float:
    error = torch.sqrt(torch.sum((pred_traj - gt_traj) ** 2, dim=2))
    return float(torch.mean(error).item())


def compute_fde(pred_traj: torch.Tensor, gt_traj: torch.Tensor) -> float:
    final_error = torch.sqrt(torch.sum((pred_traj[:, -1, :] - gt_traj[:, -1, :]) ** 2, dim=1))
    return float(torch.mean(final_error).item())


def compute_success_rate(pred_traj: torch.Tensor, gt_traj: torch.Tensor, threshold: float = 80.0) -> float:
    final_error = torch.sqrt(torch.sum((pred_traj[:, -1, :] - gt_traj[:, -1, :]) ** 2, dim=1))
    success = (final_error < threshold).float()
    return float(torch.mean(success).item())


def evaluate(
    model: SocialLSTM,
    dataloader: DataLoader,
    device: torch.device,
    use_norm: bool,
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
) -> dict:
    model.eval()

    total_ade = 0.0
    total_fde = 0.0
    total_success = 0.0
    num_batches = 0

    all_pred_errors = []
    all_final_errors = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            obs_traj_raw = batch["obs_traj"].to(device)
            pred_traj_gt_raw = batch["pred_traj"].to(device)

            if use_norm:
                obs_in = _normalize_xy(obs_traj_raw, norm_mean, norm_std)
            else:
                obs_in = obs_traj_raw

            batch_size = obs_in.shape[0]
            seq_start_end = torch.tensor([[i, i + 1] for i in range(batch_size)], dtype=torch.long)
            pred_len = pred_traj_gt_raw.shape[1]
            pred_out = model(obs_in, seq_start_end, pred_len)

            # Metrics are reported in raw pixel coordinates.
            pred_eval = _denormalize_xy(pred_out, norm_mean, norm_std) if use_norm else pred_out
            gt_eval = pred_traj_gt_raw

            ade = compute_ade(pred_eval, gt_eval)
            fde = compute_fde(pred_eval, gt_eval)
            success_rate = compute_success_rate(pred_eval, gt_eval)

            total_ade += ade
            total_fde += fde
            total_success += success_rate
            num_batches += 1

            pred_errors = torch.sqrt(torch.sum((pred_eval - gt_eval) ** 2, dim=2))
            final_errors = torch.sqrt(torch.sum((pred_eval[:, -1, :] - gt_eval[:, -1, :]) ** 2, dim=1))
            all_pred_errors.extend(pred_errors.cpu().numpy().flatten())
            all_final_errors.extend(final_errors.cpu().numpy())

    return {
        "ADE": total_ade / max(1, num_batches),
        "FDE": total_fde / max(1, num_batches),
        "Success_Rate": total_success / max(1, num_batches),
        "pred_errors": all_pred_errors,
        "final_errors": all_final_errors,
    }


def _load_checkpoint(weights_path: str, device: torch.device) -> dict:
    try:
        return torch.load(weights_path, map_location=device)
    except TypeError:
        return torch.load(weights_path, map_location=device, weights_only=False)


def main(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint = _load_checkpoint(args.weights, device)
    cfg = checkpoint.get("config", {})

    obs_len = int(cfg.get("obs_len", args.obs_len))
    pred_len = int(cfg.get("pred_len", args.pred_len))
    hidden_size = int(cfg.get("hidden_size", args.hidden_size))
    embedding_size = int(cfg.get("embedding_size", args.embedding_size))

    norm_cfg = checkpoint.get("normalization", {})
    use_norm = bool(norm_cfg.get("enabled", False))
    norm_mean = torch.tensor(norm_cfg.get("mean", [0.0, 0.0]), dtype=torch.float32)
    norm_std = torch.tensor(norm_cfg.get("std", [1.0, 1.0]), dtype=torch.float32)

    print("Model config:")
    print(f"  obs_len={obs_len}, pred_len={pred_len}, hidden_size={hidden_size}, embedding_size={embedding_size}")
    print(f"  normalization={'ON' if use_norm else 'OFF'}")

    test_dataset = TrajectoryDataset(args.test_data, obs_len=obs_len, pred_len=pred_len)
    if len(test_dataset) == 0:
        raise RuntimeError(f"Empty test dataset: {args.test_data}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=8,
        pin_memory=True,
    )

    print(f"Test samples: {len(test_dataset)}")

    model = SocialLSTM(
        input_size=2,
        embedding_size=embedding_size,
        hidden_size=hidden_size,
        output_size=2,
    ).to(device)

    if "model_state_dict" not in checkpoint:
        raise RuntimeError(f"Invalid checkpoint (missing model_state_dict): {args.weights}")
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded weights: {args.weights}")

    print("\nStart evaluation...")
    results = evaluate(model, test_loader, device, use_norm, norm_mean, norm_std)

    print("\n" + "=" * 80)
    print("Evaluation Results")
    print("=" * 80)
    print(f"ADE (Average Displacement Error): {results['ADE']:.4f} pixels")
    print(f"FDE (Final Displacement Error): {results['FDE']:.4f} pixels")
    print(f"Success Rate (< 80 pixels): {results['Success_Rate']:.4f}")
    print("=" * 80)

    pred_errors = np.array(results["pred_errors"]) if results["pred_errors"] else np.array([0.0])
    final_errors = np.array(results["final_errors"]) if results["final_errors"] else np.array([0.0])

    print("\nDetailed stats:")
    print(f"  Pred median: {np.median(pred_errors):.2f}, P75: {np.percentile(pred_errors, 75):.2f}, P95: {np.percentile(pred_errors, 95):.2f}")
    print(f"  Final median: {np.median(final_errors):.2f}, P75: {np.percentile(final_errors, 75):.2f}, P95: {np.percentile(final_errors, 95):.2f}")

    if args.save_results:
        if args.output_dir:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            results_file = output_dir / "results.txt"
            json_file = output_dir / "results.json"
        else:
            results_file = Path(args.weights).parent / "evaluation_results.txt"
            json_file = Path(args.weights).parent / "evaluation_results.json"

        with results_file.open("w", encoding="utf-8") as f:
            f.write(f"ADE: {results['ADE']:.4f}\n")
            f.write(f"FDE: {results['FDE']:.4f}\n")
            f.write(f"Success Rate: {results['Success_Rate']:.4f}\n")

        with json_file.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "ADE": results["ADE"],
                    "FDE": results["FDE"],
                    "Success_Rate": results["Success_Rate"],
                    "normalization": {"enabled": use_norm, "mean": norm_mean.tolist(), "std": norm_std.tolist()},
                },
                f,
                indent=2,
            )

        print(f"\nSaved results to: {results_file}")
        print(f"Saved json to: {json_file}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-data", type=str, required=True, help="Test data directory")
    parser.add_argument("--weights", type=str, required=True, help="Model weights path")
    parser.add_argument("--obs-len", type=int, default=8, help="Observed trajectory length")
    parser.add_argument("--pred-len", type=int, default=12, help="Predicted trajectory length")
    parser.add_argument("--hidden-size", type=int, default=128, help="Hidden size")
    parser.add_argument("--embedding-size", type=int, default=64, help="Embedding size")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--save-results", action="store_true", help="Save evaluation results")
    parser.add_argument("--output-dir", type=str, help="Output directory")

    args = parser.parse_args()
    main(args)
