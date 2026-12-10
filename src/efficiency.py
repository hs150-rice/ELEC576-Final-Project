"""Parameters, compute and speed of every reader and of the clock detector, on this machine's GPU.

python src/efficiency.py
"""
from __future__ import annotations

import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from models import build, n_params
from utils import RESULTS, env_info, log, save_json

ARCHS = [("smallcnn", "two"), ("mobilenet_v3_large", "two"), ("resnet18", "two"), ("resnet50", "two"),
         ("convnext_tiny", "two"), ("iat", "joint")]


def gflops(model, x):
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def speed(model, bs, reps=30):
    x = torch.rand(bs, 3, 224, 224, device="cuda")
    for _ in range(5):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    med = ts[len(ts) // 2]
    return med * 1000, bs / med


@torch.no_grad()
def main():
    torch.backends.cudnn.benchmark = True
    out = {"env": env_info(), "readers": {}}
    for arch, head in ARCHS:
        m = build(arch, head, pretrained=False).cuda().eval() if arch != "iat" else build("iat").cuda().eval()
        g = gflops(m, torch.rand(1, 3, 224, 224, device="cuda"))
        lat, _ = speed(m, 1)
        _, thr = speed(m, 64)
        out["readers"][arch] = {"params": n_params(m), "gflops_per_image": g, "latency_ms_bs1": lat, "images_per_s_bs64": thr}
        log(f"{arch}: {n_params(m) / 1e6:.1f}M params, {g:.2f} GFLOPs, {lat:.1f} ms, {thr:.0f} img/s")
        del m
        torch.cuda.empty_cache()
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

    det = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None).cuda().eval()
    x = [torch.rand(3, 512, 512, device="cuda")]
    for _ in range(3):
        det(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        t = time.perf_counter(); det(x); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    ts.sort()
    with FlopCounterMode(display=False) as fc:
        det(x)
    out["detector"] = {"name": "fasterrcnn_resnet50_fpn_v2", "params": n_params(det), "gflops_per_512px_image": fc.get_total_flops() / 1e9,
                       "latency_ms_fp32_512px": ts[len(ts) // 2] * 1000}
    log(f"detector: {out['detector']}")
    save_json(out, RESULTS / "efficiency.json")


if __name__ == "__main__":
    main()
