#!/usr/bin/env python3
"""Trajectory prediction training with Social-LSTM.

This version keeps Social-LSTM but adds coordinate normalization for stable
training across different detection sources.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import TrajectoryDataset, collate_fn
from models.social_lstm import SocialLSTM


def _compute_norm_stats(dataset: TrajectoryDataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute global XY mean/std from training trajectories."""
    if len(dataset.trajectories) == 0:
        return torch.zeros(2, dtype=torch.float32), torch.ones(2, dtype=torch.float32)

    all_positions = np.concatenate(dataset.trajectories, axis=0).astype(np.float32)  # [N, 2]
    mean = all_positions.mean(axis=0)
    std = all_positions.std(axis=0)
    std = np.maximum(std, 1e-6)
    return torch.from_numpy(mean), torch.from_numpy(std)


def _normalize_xy(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    m = mean.to(x.device, dtype=x.dtype).view(1, 1, 2)
    s = std.to(x.device, dtype=x.dtype).view(1, 1, 2)
    return (x - m) / s


def _subsample_train_trajectories(
    dataset: TrajectoryDataset,
    sample_ratio: float,
    max_train_samples: int,
    seed: int,
) -> tuple[int, int]:
    """Subsample training trajectories to speed up training."""
    total = len(dataset.trajectories)
    if total == 0:
        return 0, 0

    target = total
    if sample_ratio < 1.0:
        target = min(target, max(1, int(total * sample_ratio)))
    if max_train_samples > 0:
        target = min(target, max_train_samples)

    if target < total:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(total, size=target, replace=False))
        dataset.trajectories = [dataset.trajectories[int(i)] for i in idx]
    return total, len(dataset.trajectories)


def train_epoch(
    model: SocialLSTM,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    pred_len: int = 12,
    norm_mean: torch.Tensor | None = None,
    norm_std: torch.Tensor | None = None,
) -> float:
    model.train()
    total_loss = 0.0

    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        obs_traj = batch["obs_traj"].to(device)
        pred_traj = batch["pred_traj"].to(device)

        if norm_mean is not None and norm_std is not None:
            obs_traj = _normalize_xy(obs_traj, norm_mean, norm_std)
            pred_traj = _normalize_xy(pred_traj, norm_mean, norm_std)

        # Social-LSTM interface requires seq_start_end
        batch_size = obs_traj.shape[0]
        seq_start_end = torch.tensor([[i, i + 1] for i in range(batch_size)], dtype=torch.long)

        pred = model(obs_traj, seq_start_end, pred_len)
        loss = criterion(pred, pred_traj)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        pbar.set_postfix({"loss": float(loss.item())})

    return total_loss / max(1, len(dataloader))


def validate(
    model: SocialLSTM,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    pred_len: int = 12,
    norm_mean: torch.Tensor | None = None,
    norm_std: torch.Tensor | None = None,
) -> float:
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            obs_traj = batch["obs_traj"].to(device)
            pred_traj = batch["pred_traj"].to(device)

            if norm_mean is not None and norm_std is not None:
                obs_traj = _normalize_xy(obs_traj, norm_mean, norm_std)
                pred_traj = _normalize_xy(pred_traj, norm_mean, norm_std)

            batch_size = obs_traj.shape[0]
            seq_start_end = torch.tensor([[i, i + 1] for i in range(batch_size)], dtype=torch.long)

            pred = model(obs_traj, seq_start_end, pred_len)
            loss = criterion(pred, pred_traj)
            total_loss += float(loss.item())

    return total_loss / max(1, len(dataloader))


def main(args: argparse.Namespace) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    traj_config = {}
    if args.config:
        cfg_path = Path(args.config)
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                traj_config = (yaml.safe_load(f) or {}).get("trajectory", {})

    obs_len = int(traj_config.get("obs_len", args.obs_len))
    pred_len = int(traj_config.get("pred_len", args.pred_len))
    hidden_size = int(traj_config.get("hidden_size", args.hidden_size))
    embedding_size = int(traj_config.get("embedding_size", args.embedding_size))
    batch_size = int(traj_config.get("batch_size", args.batch_size))
    epochs = int(traj_config.get("epochs", args.epochs))
    lr = float(traj_config.get("learning_rate", args.lr))
    patience = int(traj_config.get("patience", 15))
    weight_decay = float(traj_config.get("weight_decay", args.weight_decay))
    use_scheduler = bool(traj_config.get("lr_scheduler", True))

    sample_ratio = float(args.train_sample_ratio)
    if sample_ratio <= 0 or sample_ratio > 1:
        raise ValueError(f"--train-sample-ratio must be in (0, 1], got {sample_ratio}")
    max_train_samples = int(args.max_train_samples)
    subset_seed = int(args.subset_seed)

    print("Training config:")
    print(
        f"  epochs={epochs}, batch={batch_size}, lr={lr}, patience={patience}, wd={weight_decay}, "
        f"sample_ratio={sample_ratio}, max_train_samples={max_train_samples}"
    )

    train_dataset = TrajectoryDataset(args.train_data, obs_len=obs_len, pred_len=pred_len)
    val_dataset = TrajectoryDataset(args.val_data, obs_len=obs_len, pred_len=pred_len)

    raw_train_count, used_train_count = _subsample_train_trajectories(
        train_dataset,
        sample_ratio=sample_ratio,
        max_train_samples=max_train_samples,
        seed=subset_seed,
    )
    print(f"Train samples: {used_train_count} (raw={raw_train_count})")
    print(f"Val samples: {len(val_dataset)}")

    if len(train_dataset) == 0:
        raise RuntimeError(f"Empty train dataset: {args.train_data}")
    if len(val_dataset) == 0:
        raise RuntimeError(f"Empty val dataset: {args.val_data}")

    norm_mean, norm_std = _compute_norm_stats(train_dataset)
    print(f"Normalization mean: x={norm_mean[0].item():.3f}, y={norm_mean[1].item():.3f}")
    print(f"Normalization std : x={norm_std[0].item():.3f}, y={norm_std[1].item():.3f}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=8,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=8,
        pin_memory=True,
    )

    model = SocialLSTM(
        input_size=2,
        embedding_size=embedding_size,
        hidden_size=hidden_size,
        output_size=2,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    scheduler = (
        ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=max(1, patience // 3))
        if use_scheduler
        else None
    )

    best_val_loss = float("inf")
    patience_counter = 0
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nStart training for {epochs} epochs...")
    start_time = time.time()

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            pred_len,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )
        val_loss = validate(
            model,
            val_loader,
            criterion,
            device,
            pred_len,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )

        if scheduler is not None:
            old_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)
            new_lr = optimizer.param_groups[0]["lr"]
            if old_lr != new_lr:
                print(f"LR adjusted: {old_lr:.6f} -> {new_lr:.6f}")

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": {
                        "obs_len": obs_len,
                        "pred_len": pred_len,
                        "hidden_size": hidden_size,
                        "embedding_size": embedding_size,
                    },
                    "normalization": {
                        "enabled": True,
                        "mean": [float(norm_mean[0].item()), float(norm_mean[1].item())],
                        "std": [float(norm_std[0].item()), float(norm_std[1].item())],
                    },
                },
                save_dir / "best.pt",
            )
            print(f"Saved best model (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping: no improvement for {patience} epochs")
                break

    duration = time.time() - start_time
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Training time: {duration / 60:.1f} min")
    print(f"Model saved at: {save_dir / 'best.pt'}")
    return best_val_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", type=str, required=True, help="Train data directory")
    parser.add_argument("--val-data", type=str, required=True, help="Validation data directory")
    parser.add_argument("--config", type=str, help="Config yaml path")
    parser.add_argument("--obs-len", type=int, default=8, help="Observed trajectory length")
    parser.add_argument("--pred-len", type=int, default=12, help="Predicted trajectory length")
    parser.add_argument("--hidden-size", type=int, default=128, help="Hidden size")
    parser.add_argument("--embedding-size", type=int, default=64, help="Embedding size")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--save-dir", type=str, default="runs/trajectory", help="Save directory")
    parser.add_argument(
        "--train-sample-ratio",
        type=float,
        default=1.0,
        help="Use only this ratio of train trajectories for faster training (0,1].",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="Upper bound of train trajectories. 0 means no limit.",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=42,
        help="Random seed used when subsampling train trajectories.",
    )

    args = parser.parse_args()
    main(args)
