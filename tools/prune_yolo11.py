#!/usr/bin/env python3
"""
Prune YOLO11 weights and export a pruned student checkpoint.

This script performs magnitude-based unstructured pruning on Conv2d weights,
then removes pruning re-parameterization so the exported .pt can be loaded
directly by Ultralytics YOLO for further training/distillation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prune YOLO11 checkpoint")
    parser.add_argument("--weights", type=str, default="yolo11s.pt", help="Input YOLO11 weights")
    parser.add_argument(
        "--output",
        type=str,
        default="weights/yolo11s_pruned_unstructured_0.30.pt",
        help="Output pruned checkpoint path",
    )
    parser.add_argument(
        "--amount",
        type=float,
        default=0.30,
        help="Global pruning ratio in [0,1], e.g. 0.3 means prune 30%% weights",
    )
    parser.add_argument(
        "--include-head",
        action="store_true",
        help="Also prune detect head conv layers (default: False)",
    )
    parser.add_argument(
        "--include-dfl",
        action="store_true",
        help="Also prune DFL conv (default: False)",
    )
    return parser.parse_args()


def _get_yolo_cls():
    from ultralytics import YOLO

    return YOLO


def _count_zeros_and_total(model: nn.Module) -> Tuple[int, int]:
    zeros = 0
    total = 0
    for p in model.parameters():
        if p is None:
            continue
        total += p.numel()
        zeros += torch.count_nonzero(p == 0).item()
    return zeros, total


def _find_detect_layer_index(yolo_model: nn.Module) -> int | None:
    model_list = getattr(yolo_model, "model", None)
    if not isinstance(model_list, nn.ModuleList):
        return None
    for idx, m in enumerate(model_list):
        if m.__class__.__name__.lower() == "detect":
            return idx
    return None


def _collect_prunable_convs(
    yolo_model: nn.Module,
    include_head: bool,
    include_dfl: bool,
) -> List[Tuple[nn.Conv2d, str]]:
    detect_idx = _find_detect_layer_index(yolo_model)
    out: List[Tuple[nn.Conv2d, str]] = []

    for name, module in yolo_model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        lname = name.lower()
        if (not include_dfl) and ("dfl" in lname):
            continue
        if (not include_head) and detect_idx is not None and lname.startswith(f"model.{detect_idx}."):
            continue
        out.append((module, name))
    return out


def main() -> None:
    args = parse_args()
    if not (0.0 < args.amount < 1.0):
        raise ValueError("--amount must be in (0, 1)")

    YOLO = _get_yolo_cls()
    yolo = YOLO(args.weights)
    model = yolo.model

    zeros_before, total_before = _count_zeros_and_total(model)
    sparsity_before = zeros_before / max(total_before, 1)
    print(f"[INFO] Before pruning: zeros={zeros_before}, total={total_before}, sparsity={sparsity_before:.4f}")

    prunable = _collect_prunable_convs(
        yolo_model=model,
        include_head=args.include_head,
        include_dfl=args.include_dfl,
    )
    if not prunable:
        raise RuntimeError("No Conv2d layers selected for pruning")
    print(f"[INFO] Selected Conv2d layers: {len(prunable)}")

    parameters_to_prune = [(m, "weight") for m, _ in prunable]
    prune.global_unstructured(
        parameters=parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=args.amount,
    )

    # Remove re-parameterization so saved checkpoint is standard and reloadable.
    for m, _ in prunable:
        prune.remove(m, "weight")

    zeros_after, total_after = _count_zeros_and_total(model)
    sparsity_after = zeros_after / max(total_after, 1)
    print(f"[INFO] After pruning:  zeros={zeros_after}, total={total_after}, sparsity={sparsity_after:.4f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    yolo.save(str(out))
    print(f"[OK] Saved pruned checkpoint to: {out.resolve().as_posix()}")


if __name__ == "__main__":
    main()
