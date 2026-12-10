"""Train or evaluate a clock reader on TickTockVQA.

python src/train.py --name r50_crop_s0 --arch resnet50 --view crop --seed 0
python src/train.py --name iat_released_full --arch iat --view full --steps 0 --no-amp   # evaluate only

Model selection uses the validation fold (10 percent of the training split, stratified by source).
The test fold is predicted once, with the selected checkpoint, at the end of the run.
Every run writes results/preds/<name>.parquet (one row per validation and test image) and
results/runs/<name>.json (configuration, validation curve, timings, parameter count).
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import metrics
from models import build, decode, n_params
from utils import DATA, META, PREDS, RESULTS, crop_rule, env_info, log, save_json, seed_everything
from views import open_array

RUNS = RESULTS / "runs"
CKPT = DATA / "ckpt"


def make_aug(view: str, strength: str):
    import kornia.augmentation as K

    if strength == "none":
        return nn.Identity()
    scale = (0.6, 1.0) if view == "crop" else (0.85, 1.0)
    return nn.Sequential(
        K.RandomResizedCrop((224, 224), scale=scale, ratio=(0.8, 1.25)),
        K.RandomRotation(15.0, p=0.5),
        K.ColorJiggle(0.3, 0.3, 0.3, 0.05, p=0.8),
        K.RandomGrayscale(p=0.1),
        K.RandomGaussianBlur((5, 5), (0.1, 2.0), p=0.2),
    )


def to_tensor(batch_uint8: np.ndarray, device="cuda"):
    x = torch.from_numpy(np.ascontiguousarray(batch_uint8)).to(device, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div_(255.0)


def real_batches(X, gh, gm, idx, bs, rng):
    """Batches of real photos: a fresh permutation of the training fold for every pass."""
    perm, ptr = rng.permutation(idx), 0
    while True:
        if ptr + bs > len(perm):
            perm, ptr = rng.permutation(idx), 0
        ids = np.sort(perm[ptr: ptr + bs]); ptr += bs
        yield X[ids], gh[ids], gm[ids]


def synth_batches(path, labels, bs, rng, block=4096):
    """Batches of synthetic clocks, read one block of `block` images at a time with plain file reads.

    The synthetic array is 15 GB. Random access through a memory map pulls the whole file into the
    working set over a run, which exhausted the RAM of the machine; plain reads of one block (about
    600 MB) at a time do not. Blocks are visited in random order and shuffled inside."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read_header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, _, dtype = read_header(f)
        offset = f.tell()
    per = int(np.prod(shape[1:]))
    starts = np.arange(0, shape[0], block)
    while True:
        for s in rng.permutation(starts):
            e = min(shape[0], s + block)
            with open(path, "rb") as f:
                f.seek(offset + int(s) * per * dtype.itemsize)
                arr = np.fromfile(f, dtype=dtype, count=(e - s) * per).reshape((e - s,) + tuple(shape[1:]))
            order = rng.permutation(e - s)
            for b in range(0, len(order) - bs + 1, bs):
                ids = np.sort(order[b: b + bs])
                yield arr[ids], labels[s + ids, 0], labels[s + ids, 1]
            del arr


def loss_fn(out, h, m, smoothing):
    if "t" in out:
        return F.cross_entropy(out["t"].float(), h * 60 + m, label_smoothing=smoothing)
    return F.cross_entropy(out["h"].float(), h, label_smoothing=smoothing) + F.cross_entropy(out["m"].float(), m, label_smoothing=smoothing)


@torch.no_grad()
def predict(model, X, idxs, bs=128, amp=True):
    model.eval()
    hs, ms, cs = [], [], []
    order = np.argsort(idxs)
    sidx = np.asarray(idxs)[order]
    for b in range(0, len(sidx), bs):
        x = to_tensor(X[sidx[b: b + bs]])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(x)
        h, m, c = decode(out)
        hs.append(h.cpu().numpy()); ms.append(m.cpu().numpy()); cs.append(c.cpu().numpy())
    h, m, c = np.concatenate(hs), np.concatenate(ms), np.concatenate(cs)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return h[inv], m[inv], c[inv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--head", default="two", choices=["two", "joint"])
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--view", default="crop", choices=["crop", "full"])
    ap.add_argument("--rule", default=None, help="box rule; default: the rule chosen by rulecheck.py")
    ap.add_argument("--data", default="real", choices=["real", "synth"])
    ap.add_argument("--synth-name", default="synclock_100k")
    ap.add_argument("--frac", type=float, default=1.0, help="share of the training fold to use")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000, help="optimizer steps; 0 evaluates without training")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "adam"])
    ap.add_argument("--smoothing", type=float, default=0.0)
    ap.add_argument("--aug", default="std", choices=["std", "none"])
    ap.add_argument("--select", default="best", choices=["best", "last"])
    ap.add_argument("--init", default="", help="checkpoint to start from (e.g. a synthetic pretraining run)")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    args.rule = args.rule or crop_rule()
    amp = not args.no_amp
    if args.no_amp:
        # exact float32 and fixed algorithms: the spatial transformer of It's About Time amplifies the
        # rounding differences of TF32 convolutions, which moved whole photo results by up to 2.5 points
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
    meta = pd.read_parquet(META)
    X_real = open_array(args.view, args.rule)
    gh, gm = meta["h"].to_numpy(), meta["m"].to_numpy()
    val_idx = meta.index[meta.fold == "val"].to_numpy()
    test_idx = meta.index[meta.fold == "test"].to_numpy()
    train_idx = meta.index[meta.fold == "train"].to_numpy()
    if args.frac < 1.0:
        rng = np.random.default_rng(1000 + args.seed)
        train_idx = np.sort(rng.choice(train_idx, int(round(args.frac * len(train_idx))), replace=False))
    if args.data == "synth":
        synth_path = DATA / "arrays" / f"{args.synth_name}.npy"
        lab = np.load(DATA / "arrays" / f"{args.synth_name}.labels.npy")
        train_idx = np.arange(len(lab))

    model = build(args.arch, args.head, pretrained=not args.no_pretrained).cuda()
    if args.init:
        sd = torch.load(args.init, map_location="cpu")
        model.load_state_dict(sd)
        log(f"initialized from {args.init}")
    model = model.to(memory_format=torch.channels_last)
    params = n_params(model)
    log(f"{args.name}: {args.arch}/{getattr(model, 'head', '')} {params / 1e6:.1f}M params, train n={len(train_idx)}, view={args.view}")

    curve, best = [], {"full": -1.0, "step": 0, "state": None}
    skipped = 0  # optimizer steps skipped because the loss or the gradient was not finite
    t_train = 0.0
    if args.steps > 0:
        aug = make_aug(args.view, args.aug).cuda()
        opt_cls = torch.optim.AdamW if args.opt == "adamw" else torch.optim.Adam
        opt = opt_cls(model.parameters(), lr=args.lr, weight_decay=args.wd if args.opt == "adamw" else 0.0)
        warm = max(1, args.steps // 30)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
        rng = np.random.default_rng(args.seed)
        if args.data == "synth":
            batches = synth_batches(synth_path, lab, args.bs, rng)
        else:
            batches = real_batches(X_real, gh, gm, train_idx, args.bs, rng)
        t0 = time.perf_counter()
        running = []
        # A forward pass with NaN or infinite values has already written NaN into the BatchNorm running statistics
        # before the loss can be checked. Skipping the optimizer step alone leaves those buffers
        # corrupted: training mode (batch statistics) still works, but every evaluation then
        # predicts one constant time. The buffers are therefore saved before each forward pass
        # and restored when the step is skipped.
        buffers = list(model.buffers())
        for step in range(1, args.steps + 1):
            model.train()
            xb, hb, mb = next(batches)
            x = to_tensor(xb).contiguous(memory_format=torch.channels_last)
            h = torch.from_numpy(hb).long().cuda(); m = torch.from_numpy(mb).long().cuda()
            with torch.no_grad():
                x = aug(x).clamp_(0, 1)
                saved = [b.clone() for b in buffers]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = model(x)
            loss = loss_fn(out, h, m, args.smoothing)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
                with torch.no_grad():
                    for b, s in zip(buffers, saved):
                        b.copy_(s)
                sched.step()
                if skipped > 20:
                    raise RuntimeError(f"{skipped} NaN or infinite losses by step {step}")
                continue
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(gnorm):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.step(); sched.step()
            running.append(loss.item())
            if step % args.eval_every == 0 or step == args.steps:
                ph, pm, _ = predict(model, X_real, val_idx, amp=amp)
                s = metrics.scores(ph, pm, gh[val_idx], gm[val_idx])
                curve.append({"step": step, "loss": float(np.mean(running)), "val_full": s["full"], "val_hour": s["hour"], "val_minute": s["minute"], "lr": sched.get_last_lr()[0]})
                running = []
                if s["full"] > best["full"]:
                    best = {"full": s["full"], "step": step, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                log(f"step {step}: loss {curve[-1]['loss']:.3f} val full {s['full']:.2f} hour {s['hour']:.2f} minute {s['minute']:.2f}")
        t_train = time.perf_counter() - t0
        if args.select == "best" and best["state"] is not None:
            model.load_state_dict(best["state"])

    if args.save_ckpt:
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT / f"{args.name}.pt")

    t1 = time.perf_counter()
    rows = []
    for fold, idxs in (("val", val_idx), ("test", test_idx)):
        ph, pm, conf = predict(model, X_real, idxs, amp=amp)
        rows.append(pd.DataFrame({"idx": idxs, "fold": fold, "ph": ph, "pm": pm, "conf": conf}))
    t_pred = time.perf_counter() - t1
    pred = pd.concat(rows, ignore_index=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(PREDS / f"{args.name}.parquet", index=False)
    te = pred[pred.fold == "test"]
    s_test = metrics.scores(te.ph, te.pm, gh[te.idx], gm[te.idx])
    va = pred[pred.fold == "val"]
    s_val = metrics.scores(va.ph, va.pm, gh[va.idx], gm[va.idx])
    out = {"name": args.name, "config": vars(args), "params": params, "n_train": int(len(train_idx)), "best_step": best["step"], "skipped_steps": skipped,
           "train_seconds": t_train, "predict_seconds_val_plus_test": t_pred, "val": s_val, "test": s_test, "curve": curve, "env": env_info()}
    save_json(out, RUNS / f"{args.name}.json")
    log(f"{args.name}: TEST full {s_test['full']:.2f} hour {s_test['hour']:.2f} minute {s_test['minute']:.2f} mae {s_test['mae_total']:.1f} | val full {s_val['full']:.2f}")


if __name__ == "__main__":
    main()
