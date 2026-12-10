"""Find clocks with a COCO trained Faster R-CNN and store every clock box.

python src/detect.py

TickTockVQA has no boxes; each image is labeled with the time on its most prominent clock.
The detector is torchvision's fasterrcnn_resnet50_fpn_v2 with COCO weights ("clock" is a COCO class).
All clock boxes with score >= 0.05 are stored, so the rule that picks one box per image can be chosen
later on validation images only.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image

from utils import DETECTIONS, IMAGES, META, RESULTS, Timer, ensure_dirs, log, save_json

MAX_SIDE = 1333  # the detector resizes to at most 1333 px anyway; shrinking first saves memory


def load(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(1.0, MAX_SIDE / max(w, h))
    if s < 1.0:
        im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
    return x, s


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    ensure_dirs()
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    clock_id = weights.meta["categories"].index("clock")
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05, box_detections_per_img=100).cuda().eval()

    meta = pd.read_parquet(META)
    if args.limit:
        meta = meta.iloc[: args.limit]
    rows, timer = [], Timer()
    files, idxs = meta["file"].tolist(), meta["idx"].tolist()
    for b in range(0, len(files), args.batch_size):
        batch = [load(IMAGES / f) for f in files[b: b + args.batch_size]]
        out = model([x.cuda() for x, _ in batch])
        for (x, s), o, i in zip(batch, out, idxs[b: b + args.batch_size]):
            keep = o["labels"] == clock_id
            boxes = (o["boxes"][keep] / s).cpu().numpy()
            scores = o["scores"][keep].cpu().numpy()
            for bx, sc in zip(boxes, scores):
                rows.append({"idx": i, "x1": float(bx[0]), "y1": float(bx[1]), "x2": float(bx[2]), "y2": float(bx[3]), "score": float(sc)})
        if (b // args.batch_size) % 250 == 0:
            log(f"{b + len(batch)}/{len(files)} images, {timer():.0f} s")
    det = pd.DataFrame(rows, columns=["idx", "x1", "y1", "x2", "y2", "score"])
    det.to_parquet(DETECTIONS, index=False)
    n_img = len(files)
    stats = {
        "detector": "torchvision fasterrcnn_resnet50_fpn_v2, COCO_V1 weights",
        "images": n_img,
        "seconds": timer(),
        "images_with_clock_box_score_ge_0.05": int(det["idx"].nunique()),
        "images_with_clock_box_score_ge_0.5": int(det.loc[det.score >= 0.5, "idx"].nunique()),
        "boxes": len(det),
    }
    save_json(stats, RESULTS / "detection_stats.json")
    log(str(stats))


if __name__ == "__main__":
    main()
