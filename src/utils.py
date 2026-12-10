"""Paths, constants and small helpers shared by every script."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_cache"
RAW = DATA / "raw"
IMAGES = DATA / "images"
ARRAYS = DATA / "arrays"
WEIGHTS = DATA / "weights"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
LOGS = RESULTS / "logs"
FIGURES = ROOT / "figures"
THIRD_PARTY = ROOT / "third_party"

# TickTockVQA on the Hugging Face Hub, pinned to the revision used for every number in this study.
REPO_ID = "Jaeha-Choi/TickTockVQA"
REVISION = "280a5e27f49fd7dc4313867300c886b5baafc33c"

META = DATA / "meta.parquet"          # one row per image, no pixels
DETECTIONS = DATA / "detections.parquet"  # every COCO "clock" box with its score

# It's About Time (Yang, Xie, Zisserman, CVPR 2022), MIT license, released weights from the authors'
# repository at commit ba60802, with their sizes in bytes.
IAT_REPO_RAW = "https://raw.githubusercontent.com/charigyang/itsabouttime/ba6080241fae58ee034fd305958f32c7fa5855fb/models"
IAT_FILES = {"full+++.pth": 100250049, "full+++_st.pth": 94414401}

VAL_FRACTION = 0.10
SPLIT_SEED = 0


def crop_rule() -> str:
    """The box rule chosen on validation photos by rulecheck.py (largest50 before it has run)."""
    p = RESULTS / "rulecheck.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["chosen"]
    return "largest50"


def ensure_dirs() -> None:
    for d in (DATA, RAW, IMAGES, ARRAYS, WEIGHTS, RESULTS, PREDS, LOGS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=False, default=float)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def env_info() -> dict:
    import platform

    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return info
