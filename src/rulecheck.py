"""Choose the rule that picks one clock box per photo, using validation photos only.

python src/rulecheck.py

Each rule is scored by the full time accuracy of the released It's About Time model on the
validation crops it produces. The test fold is not touched.
"""
from __future__ import annotations

import pandas as pd
import torch

import metrics
from models import build
from train import predict
from utils import META, RESULTS, log, save_json
from views import RULES, build as build_view


def main():
    # exact float32, as for every run that only evaluates (see train.py --no-amp)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    meta = pd.read_parquet(META)
    val = meta[meta.fold == "val"]
    model = build("iat").cuda().eval()
    out = {}
    for rule in RULES:
        X, boxes = build_view("crop", rule, val["idx"].tolist(), val["file"].tolist())
        ph, pm, _ = predict(model, X, list(range(len(val))), amp=False)
        s = metrics.scores(ph, pm, val.h.to_numpy(), val.m.to_numpy())
        out[rule] = {"val_full": s["full"], "val_hour": s["hour"], "val_minute": s["minute"], "share_with_box": float(boxes["has_box"].mean())}
        log(f"{rule}: {out[rule]}")
    X, _ = build_view("full", None, val["idx"].tolist(), val["file"].tolist())
    ph, pm, _ = predict(model, X, list(range(len(val))), amp=False)
    out["full_photo"] = {"val_full": metrics.scores(ph, pm, val.h.to_numpy(), val.m.to_numpy())["full"]}
    best = max(RULES, key=lambda r: out[r]["val_full"])
    out["chosen"] = best
    save_json(out, RESULTS / "rulecheck.json")
    log(f"chosen rule: {best}")
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
