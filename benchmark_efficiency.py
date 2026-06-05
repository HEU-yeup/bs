import os
import time

import torch

from models.experimental import attempt_load

try:
    from thop import profile
except Exception:
    profile = None


WEIGHTS = {
    "single_baseline": "complete_trajectory_analysis/trajectory_models_single_baseline/best.pt",
    "single_kd": "complete_trajectory_analysis/trajectory_models_single_kd/best.pt",
    "multimodal_baseline": "complete_trajectory_analysis/trajectory_models_multimodal_baseline/best.pt",
    "multimodal_kd": "complete_trajectory_analysis/trajectory_models_multimodal_kd4/best.pt",
}

IMG = 640
WARMUP = 30
REPEAT = 200
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()


def build_input(model, img=640, device="cpu", use_half=False):
    ch_rgb = getattr(model, "ch_rgb", 3)
    ch_modal = getattr(model, "ch_modal", 0)
    c = ch_rgb + ch_modal if ch_modal > 0 else 3
    x = torch.randn(1, c, img, img, device=device)
    return x.half() if use_half else x.float()


def benchmark_one(name, weight_path):
    if not os.path.exists(weight_path):
        print(f"{name:20s} MISSING: {weight_path}")
        return

    model = attempt_load(weight_path, map_location=DEVICE)
    model.eval()
    if USE_HALF:
        model.half()

    x = build_input(model, IMG, DEVICE, USE_HALF)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    flops_g = None
    if profile is not None:
        try:
            flops_g = profile(model, inputs=(x,), verbose=False)[0] * 2 / 1e9
        except Exception:
            flops_g = None

    size_mb = os.path.getsize(weight_path) / (1024 * 1024)

    with torch.no_grad():
        for _ in range(WARMUP):
            _ = model(x)
        if "cuda" in DEVICE:
            torch.cuda.synchronize()

        t0 = time.time()
        for _ in range(REPEAT):
            _ = model(x)
        if "cuda" in DEVICE:
            torch.cuda.synchronize()
        t1 = time.time()

    infer_ms = (t1 - t0) * 1000 / REPEAT
    fps = 1000.0 / infer_ms

    flops_text = f"{flops_g:.2f}" if flops_g is not None else "NA"
    print(
        f"{name:20s} Params(M)={params_m:.2f}  FLOPs(G)={flops_text}  "
        f"Size(MB)={size_mb:.2f}  Infer(ms)={infer_ms:.2f}  FPS={fps:.2f}"
    )


def main():
    print(f"Device={DEVICE}, IMG={IMG}, Half={USE_HALF}, Warmup={WARMUP}, Repeat={REPEAT}")
    for name, weight in WEIGHTS.items():
        benchmark_one(name, weight)


if __name__ == "__main__":
    main()
