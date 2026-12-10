"""Turn each photograph into a 224 x 224 input: the whole photo, or a crop around the detected clock.

python src/views.py --view full
python src/views.py --view crop --rule top

Arrays are stored as uint8 memory maps in data_cache/arrays/full.npy and crop_<rule>.npy, one row
per image in meta order, so training reads batches straight from disk without worker processes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from utils import ARRAYS, DETECTIONS, IMAGES, META, RESULTS, Timer, crop_rule, ensure_dirs, log, save_json

SIZE = 224


def crop_with_context(img: np.ndarray, bbox_xywh, margin: float = 0.2) -> np.ndarray:
    """Square crop around a box with 20 percent context, copied from It's About Time (data.py)."""
    x1, y1, x2, y2 = bbox_xywh[0], bbox_xywh[1], bbox_xywh[0] + bbox_xywh[2], bbox_xywh[1] + bbox_xywh[3]
    H, W, _ = np.shape(img)
    h = y2 - y1
    w = x2 - x1
    X1 = int(max(0, x1 - margin * w))
    X2 = int(min(W, x2 + margin * h))
    Y1 = int(max(0, y1 - margin * w))
    Y2 = int(min(H, y2 + margin * h))
    hh = Y2 - Y1
    ww = X2 - X1
    XX1 = max(0, (X1 + X2) // 2 - max(hh, ww) // 2)
    XX2 = min(W, (X1 + X2) // 2 + max(hh, ww) // 2)
    YY1 = max(0, (Y1 + Y2) // 2 - max(hh, ww) // 2)
    YY2 = min(H, (Y1 + Y2) // 2 + max(hh, ww) // 2)
    return img[YY1:YY2, XX1:XX2, :]


# Rules that pick one clock box per image. Each returns (x1, y1, x2, y2, score) or None.
def _largest(d: pd.DataFrame, thr: float):
    strong = d[d.score >= thr]
    if len(strong):
        a = (strong.x2 - strong.x1) * (strong.y2 - strong.y1)
        return strong.loc[a.idxmax()]
    return d.loc[d.score.idxmax()] if len(d) else None


RULES = {
    "largest50": lambda d: _largest(d, 0.5),
    "largest30": lambda d: _largest(d, 0.3),
    "top": lambda d: d.loc[d.score.idxmax()] if len(d) else None,
}


def choose_boxes(rule: str, idxs) -> pd.DataFrame:
    det = pd.read_parquet(DETECTIONS)
    det = det[det.idx.isin(set(idxs))]
    groups = dict(tuple(det.groupby("idx")))
    rows = []
    for i in idxs:
        b = RULES[rule](groups[i].reset_index(drop=True)) if i in groups else None
        if b is None:
            rows.append({"idx": i, "has_box": False})
        else:
            rows.append({"idx": i, "has_box": True, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2, "score": b.score})
    return pd.DataFrame(rows)


def read_rgb(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def render(path, box=None, margin=0.2) -> np.ndarray:
    img = read_rgb(path)
    if box is not None:
        x1, y1, x2, y2 = box
        img = crop_with_context(img, [x1, y1, x2 - x1, y2 - y1], margin)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def build(view: str, rule: str | None, idxs, files, out=None, margin=0.2, threads=6):
    """Render the given images. Writes into `out` (an array or memmap) if given, else returns an array."""
    boxes = None
    if view == "crop":
        boxes = choose_boxes(rule, idxs).set_index("idx")
    arr = out if out is not None else np.zeros((len(idxs), SIZE, SIZE, 3), np.uint8)

    def job(k):
        i = idxs[k]
        box = None
        if boxes is not None and boxes.loc[i, "has_box"]:
            r = boxes.loc[i]
            box = (r.x1, r.y1, r.x2, r.y2)
        arr[k if out is None else i] = render(IMAGES / files[k], box, margin)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(job, range(len(idxs))))
    return arr, boxes


def array_path(view: str, rule: str | None = None, margin: float = 0.2):
    name = view if view == "full" else f"crop_{rule}" + ("" if margin == 0.2 else f"_m{int(margin * 100)}")
    return ARRAYS / f"{name}.npy"


def open_array(view: str, rule: str | None = None, margin: float = 0.2):
    return np.load(array_path(view, rule, margin), mmap_mode="r")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=["full", "crop"], required=True)
    ap.add_argument("--rule", default=crop_rule(), choices=list(RULES), help="box rule (default: the one rulecheck chose)")
    ap.add_argument("--margin", type=float, default=0.2)
    args = ap.parse_args()
    ensure_dirs()
    meta = pd.read_parquet(META)
    path = array_path(args.view, args.rule, args.margin)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(meta), SIZE, SIZE, 3))
    t = Timer()
    _, boxes = build(args.view, args.rule, meta["idx"].tolist(), meta["file"].tolist(), out=mm, margin=args.margin)
    mm.flush()
    del mm
    info = {"view": args.view, "rule": args.rule if args.view == "crop" else None, "margin": args.margin, "seconds": t(), "path": str(path.name)}
    if boxes is not None:
        boxes.reset_index().to_parquet(path.with_suffix(".boxes.parquet"), index=False)
        b = boxes.reset_index().merge(meta[["idx", "fold"]], on="idx")
        info["share_with_box_by_fold"] = b.groupby("fold")["has_box"].mean().round(4).to_dict()
    save_json(info, RESULTS / f"views_{path.stem}.json")
    log(str(info))


if __name__ == "__main__":
    main()
