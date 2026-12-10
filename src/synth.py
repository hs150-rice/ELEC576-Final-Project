"""Render synthetic clocks with a port of the SynClock generator of It's About Time (MIT license).

python src/synth.py --n 100000

See synclock.py for the port and its one labeling fix. The authors' training
augmentation (colour scaling, blur, noise, resolution loss) is applied once per image.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np

from utils import ARRAYS, RESULTS, Timer, ensure_dirs, log, save_json

CHUNK = 500


def _worker(args):
    from synclock import _R, augment, gen_clock

    seed, n = args
    R = _R(seed)
    imgs = np.zeros((n, 224, 224, 3), np.uint8)
    labels = np.zeros((n, 2), np.int64)
    for k in range(n):
        img, hour, minute = gen_clock(R, use_homography=True, use_artefacts=True)
        imgs[k] = augment(R, img)[:, :, ::-1]  # drawn in BGR order
        labels[k] = (hour, minute)
    return seed, imgs, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    ensure_dirs()
    name = f"synclock_{args.n // 1000}k"
    mm = np.lib.format.open_memmap(ARRAYS / f"{name}.npy", mode="w+", dtype=np.uint8, shape=(args.n, 224, 224, 3))
    labels = np.zeros((args.n, 2), np.int64)
    jobs = [(args.seed + j, min(CHUNK, args.n - j * CHUNK)) for j in range((args.n + CHUNK - 1) // CHUNK)]
    t = Timer()
    with Pool(args.workers) as pool:
        for seed, imgs, lab in pool.imap_unordered(_worker, jobs):
            j = seed - args.seed
            mm[j * CHUNK: j * CHUNK + len(imgs)] = imgs
            labels[j * CHUNK: j * CHUNK + len(imgs)] = lab
            if j % 20 == 0:
                log(f"chunk {j}/{len(jobs)} {t():.0f} s")
    mm.flush()
    del mm
    np.save(ARRAYS / f"{name}.labels.npy", labels)
    save_json({"name": name, "n": args.n, "seconds": t(), "seed": args.seed,
               "hour_counts": np.bincount(labels[:, 0], minlength=12).tolist()}, RESULTS / f"synth_{name}.json")
    log(f"done {name} in {t():.0f} s")


if __name__ == "__main__":
    main()
