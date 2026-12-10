"""Zero shot clock reading with an open vision language model, scored with the same metrics.

python src/vlm.py --model Qwen/Qwen2-VL-2B-Instruct --view full
python src/vlm.py --model Qwen/Qwen2-VL-2B-Instruct --view crop

The prompt is the one Molmo (Deitke et al., 2024) used for its clock benchmark. Inputs are taken
from the original photographs, not from the 224 x 224 arrays of the convolutional readers, so the
model gets the resolution it was built for: whole photos are scaled, at their own aspect ratio, to a longer
side of at most --full-side pixels (768, above the 640 pixel longer side of a COCO photo, so COCO
photos are used at full size); crops use the same detector
box and 20 percent context as the readers and are resized to --side x --side (448). Photos without
a box fall back to the whole photo, as for the readers. Answers without a time count as wrong.
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image

import metrics
from utils import IMAGES, META, PREDS, RESULTS, crop_rule, env_info, log, save_json
from views import array_path, crop_with_context, read_rgb

PROMPT = "What time is being shown? Please respond only with the time as hours and minutes in HH:MM format."
TIME_RE = re.compile(r"(\d{1,2})\s*[:.]\s*(\d{2})")


def parse(text: str):
    m = TIME_RE.search(text)
    if not m:
        return -1, -1
    h, mi = int(m.group(1)), int(m.group(2))
    if mi > 59 or h > 24:
        return -1, -1
    return h % 12, mi


def load_image(path, box, side: int, full_side: int) -> Image.Image:
    img = read_rgb(path)
    if box is not None:
        x1, y1, x2, y2 = box
        crop = crop_with_context(img, [x1, y1, x2 - x1, y2 - y1], 0.2)
        return Image.fromarray(crop).resize((side, side), Image.BICUBIC)
    im = Image.fromarray(img)
    scale = full_side / max(im.size)
    if scale < 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.BICUBIC)
    return im


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--view", default="full", choices=["full", "crop"])
    ap.add_argument("--rule", default=None)
    ap.add_argument("--folds", default="test")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--side", type=int, default=448, help="side of the square crop")
    ap.add_argument("--full-side", type=int, default=768, help="cap on the longer side of a whole photo")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor

    args.rule = args.rule or crop_rule()
    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    meta = pd.read_parquet(META)
    idxs = meta.index[meta.fold.isin(args.folds.split(","))].to_numpy()
    if args.limit:
        idxs = idxs[: args.limit]
    boxes = None
    if args.view == "crop":
        bpath = array_path("crop", args.rule).with_suffix(".boxes.parquet")
        boxes = pd.read_parquet(bpath).set_index("idx")

    def get(i):
        box = None
        if boxes is not None and bool(boxes.loc[i, "has_box"]):
            r = boxes.loc[i]
            box = (r.x1, r.y1, r.x2, r.y2)
        return load_image(IMAGES / meta.file[i], box, args.side, args.full_side)

    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    rows, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(6) as ex:
        for b in range(0, len(idxs), args.bs):
            ids = idxs[b: b + args.bs]
            ims = list(ex.map(get, ids))
            enc = proc(text=[text] * len(ims), images=ims, return_tensors="pt", padding=True).to("cuda")
            out = model.generate(**enc, max_new_tokens=12, do_sample=False)
            ans = proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, a in zip(ids, ans):
                h, m = parse(a)
                rows.append({"idx": int(i), "fold": meta.fold[i], "ph": h, "pm": m, "answer": a.strip()})
            if (b // args.bs) % 20 == 0:
                log(f"{b + len(ids)}/{len(idxs)} {time.perf_counter() - t0:.0f} s, last answer {ans[-1]!r}")
    secs = time.perf_counter() - t0
    pred = pd.DataFrame(rows)
    name = args.name or f"vlm_{args.model.split('/')[-1]}_{args.view}"
    pred.to_parquet(PREDS / f"{name}.parquet", index=False)
    te = pred[pred.fold == "test"]
    s = metrics.scores(te.ph, te.pm, meta.h.to_numpy()[te.idx], meta.m.to_numpy()[te.idx])
    s["unparsed_share"] = float((te.ph < 0).mean() * 100)
    params = sum(p.numel() for p in model.parameters())
    save_json({"name": name, "config": vars(args), "params": params, "prompt": PROMPT, "seconds": secs,
               "images_per_second": len(idxs) / secs, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
               "test": s, "env": env_info()}, RESULTS / "runs" / f"{name}.json")
    log(f"{name}: full {s['full']:.2f} hour {s['hour']:.2f} minute {s['minute']:.2f} unparsed {s['unparsed_share']:.1f}% "
        f"({len(idxs) / secs:.1f} img/s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
