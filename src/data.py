"""Download TickTockVQA and unpack it into image files (JPEG, and PNG for the Clock Movies stills)
plus one metadata table, and download the released weights of the 2022 model.

python src/data.py            # download (3.6 GB and 195 MB of weights), unpack, check, split

The parquet shards are read one record batch at a time, so memory stays low.
Image bytes are written to disk unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from utils import (IAT_FILES, IAT_REPO_RAW, IMAGES, META, RAW, REPO_ID, REVISION, SPLIT_SEED, VAL_FRACTION,
                    WEIGHTS, ensure_dirs, log, save_json, RESULTS)


def download_weights() -> None:
    """Released It's About Time weights, checked against their sizes in bytes."""
    from urllib.parse import quote
    from urllib.request import urlretrieve

    for name, size in IAT_FILES.items():
        path = WEIGHTS / name
        if path.exists() and path.stat().st_size == size:
            continue
        urlretrieve(f"{IAT_REPO_RAW}/{quote(name)}", path)
        if path.stat().st_size != size:
            raise RuntimeError(f"{name}: {path.stat().st_size} bytes, expected {size}")
        log(f"downloaded {name} ({size / 1e6:.0f} MB)")


def download() -> list[Path]:
    from huggingface_hub import hf_hub_download, list_repo_files

    files = sorted(f for f in list_repo_files(REPO_ID, repo_type="dataset", revision=REVISION) if f.endswith(".parquet"))
    out = []
    for f in files:
        p = hf_hub_download(REPO_ID, f, repo_type="dataset", revision=REVISION, local_dir=RAW)
        log(f"downloaded {f} ({Path(p).stat().st_size / 1e6:.0f} MB)")
        out.append(Path(p))
    return out


def unpack(shards: list[Path]) -> pd.DataFrame:
    rows = []
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=128):
            d = batch.to_pydict()
            for i in range(batch.num_rows):
                img = d["image"][i]
                data = img["bytes"]
                split = d["split"][i]
                name = d["image_name"][i]
                sha = hashlib.sha256(data).hexdigest()
                # some original names contain characters Windows does not allow, so files are named by content hash
                fname = f"{sha[:20]}{Path(name).suffix.lower() or '.jpg'}"
                out = IMAGES / split / fname
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    out.write_bytes(data)
                with Image.open(out) as im:
                    w, h = im.size
                    fmt = im.format
                row = {k: d[k][i] for k in d if k != "image"}
                row["design"] = "|".join(row["design"]) if row["design"] else ""
                row.update(file=f"{split}/{fname}", sha256=sha, width=w, height=h, img_format=fmt, nbytes=len(data))
                rows.append(row)
        log(f"unpacked {shard.name}: {len(rows)} rows so far")
    return pd.DataFrame(rows)


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """Hold out 10 percent of the training split as validation, stratified by source."""
    rng = np.random.default_rng(SPLIT_SEED)
    df = df.drop(columns=[c for c in ("fold", "h", "m", "t", "idx") if c in df.columns])
    df = df.sort_values(["split", "image_name"]).reset_index(drop=True)
    df["fold"] = np.where(df["split"] == "test", "test", "train")
    for src, idx in df[df["split"] == "train"].groupby("source").groups.items():
        idx = np.array(sorted(idx))
        n_val = int(round(VAL_FRACTION * len(idx)))
        df.loc[rng.choice(idx, n_val, replace=False), "fold"] = "val"
    # a training image whose bytes also appear in the test split is not used for training
    in_test = set(df.loc[df.split == "test", "sha256"])
    df.loc[(df.split == "train") & df.sha256.isin(in_test), "fold"] = "excluded"
    # labels on a 12 hour dial: hour 12 becomes 0 (one label is written on a 24 hour clock, 15:07)
    df["h"] = df["hour"].astype(int) % 12
    df["m"] = df["minute"].astype(int) % 60
    df["t"] = df["h"] * 60 + df["m"]
    df["idx"] = np.arange(len(df))
    return df


def checks(df: pd.DataFrame) -> dict:
    out = {
        "n_rows": len(df),
        "by_split": df["split"].value_counts().to_dict(),
        "by_fold": df["fold"].value_counts().to_dict(),
        "by_source_split": df.groupby(["split", "source"]).size().unstack(0).fillna(0).astype(int).to_dict(),
        "hash_matches_sha256_of_bytes": float((df["image_hash"] == df["sha256"]).mean()),
        "duplicate_bytes_within_split": int(df.duplicated(["split", "sha256"]).sum()),
        "same_bytes_in_train_and_test": int(len(set(df.loc[df.split == "train", "sha256"]) & set(df.loc[df.split == "test", "sha256"]))),
        "duplicate_groups_with_different_times": int(df[df.duplicated(["split", "sha256"], keep=False)].groupby("sha256")["t"].nunique().gt(1).sum()),
        "hour_range": [int(df["hour"].min()), int(df["hour"].max())],
        "minute_range": [int(df["minute"].min()), int(df["minute"].max())],
        "transformation": df["transformation"].value_counts().to_dict(),
        "clock_type": df["clock_type"].value_counts().to_dict(),
        "environment": df["environment"].value_counts().to_dict(),
        "ampm": df["ampm"].value_counts().to_dict(),
        "img_format": df["img_format"].value_counts().to_dict(),
        "share_at_10_10": float(((df["h"] == 10) & (df["m"] == 10)).mean()),
        "median_size": [float(df["width"].median()), float(df["height"].median())],
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--resplit", action="store_true", help="recompute folds from the existing metadata table")
    args = ap.parse_args()
    ensure_dirs()
    download_weights()
    if args.resplit:
        df = add_split(pd.read_parquet(META))
        df.to_parquet(META, index=False)
        c = checks(df)
        save_json(c, RESULTS / "data_checks.json")
        log(str(c["by_fold"]))
        return
    shards = sorted(RAW.glob("*.parquet")) if args.skip_download else download()
    df = add_split(unpack(shards))
    df.to_parquet(META, index=False)
    c = checks(df)
    save_json(c, RESULTS / "data_checks.json")
    for k, v in c.items():
        log(f"{k}: {v}")


if __name__ == "__main__":
    main()
