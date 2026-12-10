"""Every figure of the report, from the files in results/.

python src/figures.py            # all figures
python src/figures.py --only localization size

Photos shown in figures are test photos whose license allows redistribution; their sources are
written to figures/photo_credits.csv.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import metrics
from evaluate import paper_table
from utils import FIGURES, IMAGES, META, PREDS, RESULTS, crop_rule, load_json, log
from views import open_array, read_rgb

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "figure.dpi": 120, "axes.titlesize": 9.5, "axes.titleweight": "bold"})
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#2166ac", "#e08214", "#1b7837", "#b2182b", "#8c8c8c", "#762a83"
NAMES = {
    "smallcnn_crop": "Small CNN (scratch)", "mbv3_crop": "MobileNetV3-L", "r18_crop": "ResNet-18", "r50_crop": "ResNet-50",
    "cnxt_crop": "ConvNeXt-T", "iatft_crop": "2022 clock reader, fine tuned", "iatin_crop": "2022 architecture (ImageNet weights)",
    "r50_full": "ResNet-50, whole photo", "iatft_full": "2022 clock reader, fine tuned, whole photo", "r50_crop_joint": "ResNet-50, 720 way head",
    "r50_synth2real": "ResNet-50, synthetic then real", "r50_synthonly": "ResNet-50, synthetic only",
}


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    log(f"wrote figures/{name}.pdf/png")


def configs() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "table_configs.csv").set_index("config")


def free_photos(meta: pd.DataFrame) -> pd.DataFrame:
    t = meta[(meta.fold == "test") & meta.redistribution_allowed.astype(bool) & meta.source.isin(["coco2017", "OpenImages"])]
    return t[t.license.str.contains("CC BY|Public Domain|CC0", case=False, na=False)]


def credits(meta, idxs, tag):
    rows = meta.loc[list(idxs), ["idx", "source", "image_name", "license", "license_url", "source_url"]].assign(figure=tag)
    path = FIGURES / "photo_credits.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[old.figure != tag]
    pd.concat([old, rows], ignore_index=True).to_csv(path, index=False)


def fmt(h, m):
    return f"{12 if h == 0 else h}:{m:02d}"


# ------------------------------------------------------------------ figure 0: the published numbers
def fig_motivation(meta):
    pt = paper_table()
    rows = [("GPT-4o, zero shot", 2.7, GRAY),
            ("Molmo-7B-D, synthetic clocks", 68.2, PURPLE),
            ("2022 clock reader (48.5M)", 78.9, ORANGE)]
    tick = [(f"{r.model}, zero shot", r.full, GRAY) for _, r in pt[pt.training == "none"].iterrows() if r.model != "It's About Time"]
    tick += [(f"{r.model}, fine tuned", r.full, RED) for _, r in pt[pt.training == "TickTockVQA"].iterrows()]
    tick += [("2022 clock reader (48.5M)", 18.54, ORANGE)]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1.4]})
    for a, data, title in ((ax[0], rows, "2022 benchmark, clock crops\n(reported in the Molmo paper)"), (ax[1], tick, "TickTockVQA test, whole photos\n(published)")):
        y = np.arange(len(data))
        a.barh(y, [d[1] for d in data], color=[d[2] for d in data], height=0.65)
        for k, d in enumerate(data):
            a.text(d[1] + 1, k, f"{d[1]:.1f}", va="center", fontsize=7)
        a.set_yticks(y, [d[0] for d in data], fontsize=7)
        a.set_xlim(0, 100)
        a.set_xlabel("full time accuracy (%)")
        a.set_title(title, fontsize=8.5)
        a.invert_yaxis()
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig0_motivation")


# ------------------------------------------------------------------ figure 1: pipeline with real photos
def fig_pipeline(meta):
    crop = open_array("crop", crop_rule())
    boxes = pd.read_parquet(RESULTS.parent / "data_cache" / "arrays" / f"crop_{crop_rule()}.boxes.parquet").set_index("idx")
    p = pd.read_parquet(PREDS / "r50_crop_s0.parquet").set_index("idx")
    cand = free_photos(meta)
    cand = cand[cand.idx.isin(boxes.index[boxes.has_box]) & cand.idx.isin(p.index)]
    ok = cand[(p.loc[cand.idx, "ph"].values == cand.h.values) & (metrics.circ(p.loc[cand.idx, "pm"].values, cand.m.values, 60) <= 1)]
    # small clocks make the point: the clock is a small part of the photo
    area = (boxes.loc[ok.idx, "x2"] - boxes.loc[ok.idx, "x1"]) * (boxes.loc[ok.idx, "y2"] - boxes.loc[ok.idx, "y1"]) / (ok.width * ok.height).values
    ok = ok.assign(area=area.values).query("0.01 < area < 0.08")
    pick = ok.sample(3, random_state=4).idx.tolist()[:2]  # the same two photos as the poster figure
    credits(meta, pick, "fig1_pipeline")
    fig, ax = plt.subplots(2, 3, figsize=(6.6, 4.1), gridspec_kw={"width_ratios": [1.5, 1, 0.75]})
    for r, i in enumerate(pick):
        img = read_rgb(IMAGES / meta.file[i])
        b = boxes.loc[i]
        ax[r, 0].imshow(img)
        ax[r, 0].add_patch(plt.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, ec="#ffdd00", lw=1.6))
        ax[r, 1].imshow(crop[i])
        ax[r, 2].text(0.5, 0.58, fmt(int(p.ph[i]), int(p.pm[i])), ha="center", va="center", fontsize=17, weight="bold", color=BLUE)
        ax[r, 2].text(0.5, 0.33, f"label {fmt(int(meta.h[i]), int(meta.m[i]))}", ha="center", va="center", fontsize=8, color=GRAY)
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
        ax[r, 2].axis("off")
    ax[0, 0].set_title("1. Photo and detector box")
    ax[0, 1].set_title("2. Crop, 224 px")
    ax[0, 2].set_title("3. Reader output")
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------ figure 2: the localization test
def fig_localization(meta):
    c = configs()
    vals = [("2022 benchmark\nclock crops\n(Molmo paper)", 78.9, None, GRAY),
            ("TickTockVQA\nwhole photos\n(published)", 18.54, None, GRAY),
            ("TickTockVQA\nwhole photos\n(reproduced)", c.loc["iat_released_full", "full"], c.loc["iat_released_full", ["full_ci_lo", "full_ci_hi"]].tolist(), ORANGE),
            ("TickTockVQA\ndetector crops\n(this work)", c.loc["iat_released_crop", "full"], c.loc["iat_released_crop", ["full_ci_lo", "full_ci_hi"]].tolist(), BLUE)]
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    for k, (lab, v, ci, col) in enumerate(vals):
        ax.bar(k, v, color=col, width=0.62)
        if ci:
            ax.errorbar(k, v, yerr=[[v - ci[0]], [ci[1] - v]], color="k", capsize=3, lw=1)
        ax.text(k, v + 2.5, f"{v:.1f}", ha="center", fontsize=8.5, weight="bold")
    ax.axhline(46.22, color=RED, ls="--", lw=1)
    ax.text(1.5, 47.5, "best fine tuned VLM (Choi et al.)\nLlama-3.2-11B: 46.2", color=RED, fontsize=6.8, ha="center", va="bottom")
    ax.set_xticks(range(len(vals)), [v[0] for v in vals], fontsize=7.2)
    ax.set_ylabel("full time accuracy (%)")
    ax.set_ylim(0, 92)
    ax.set_title("Released 2022 clock reader (48.5M parameters), no new training")
    save(fig, "fig2_localization")


# ------------------------------------------------------------------ figure 3: accuracy against size
def fig_size(meta):
    c = configs()
    pt = paper_table()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = {"none": ("o", "white", GRAY, "VLM, no clock training (published)"),
              "SynClock": ("s", "white", PURPLE, "VLM, synthetic clocks (published)"),
              "CtrlClock": ("s", "white", PURPLE, None),
              "TickTockVQA": ("o", RED, RED, "VLM, fine tuned on TickTockVQA (published)"),
              "TickTockVQA + Swap-DPO": ("D", RED, RED, "VLM, fine tuned with Swap-DPO (published)")}
    seen = set()
    for _, r in pt.iterrows():
        if r.model == "It's About Time":
            continue
        mk, fc, ec, lab = styles[r.training]
        ax.scatter(r.params, r.full, marker=mk, facecolor=fc, edgecolor=ec, s=38, lw=1.3, zorder=3,
                   label=lab if lab and lab not in seen else None)
        seen.add(lab)
        if r.training == "TickTockVQA + Swap-DPO":
            ax.annotate(r.model, (r.params, r.full), xytext=(-8, -3), textcoords="offset points", fontsize=7, color=RED, ha="right")
    vlm = "vlm_Qwen2-VL-2B-Instruct_full"
    if vlm in c.index:
        ax.scatter(c.loc[vlm, "params"], c.loc[vlm, "full"], marker="x", s=36, color="k", lw=1.2, zorder=4,
                   label="Qwen2-VL-2B, zero shot (this work)")
    # label offsets in points, chosen so that no two labels overlap
    offset = {"smallcnn_crop": (-6, -14, "left"), "mbv3_crop": (6, 4, "left"), "r18_crop": (6, 4, "left"),
              "r50_crop": (6, -11, "left"), "cnxt_crop": (6, 4, "left"), "iatft_crop": (-9, -2, "right"),
              "iatin_crop": (8, -3, "left")}
    first = True
    for k in [k for k in offset if k in c.index]:
        r = c.loc[k]
        ax.errorbar(r.params, r.full, yerr=[[r.full - r.full_ci_lo], [r.full_ci_hi - r.full]], fmt="*", ms=11, color=BLUE,
                    mec="k", mew=0.5, capsize=2, zorder=4, label="reader trained on TickTockVQA (this work)" if first else None)
        first = False
        dx, dy, ha = offset[k]
        ax.annotate(NAMES.get(k, k), (r.params, r.full), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=BLUE, ha=ha)
    if "iat_released_crop" in c.index:
        r = c.loc["iat_released_crop"]
        ax.scatter(r.params, r.full, marker="^", s=50, color=ORANGE, edgecolor="k", lw=0.5, zorder=4,
                   label="2022 clock reader, released, crops (this work)")
    ax.set_xscale("log")
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel("full time accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.25, which="both", lw=0.5)
    ax.legend(fontsize=6.2, loc="upper right", frameon=False)
    save(fig, "fig3_size")


# ------------------------------------------------------------------ figure 4: how many real photos
def fig_data(meta):
    runs = pd.read_csv(RESULTS / "table_runs.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for prefix, lab, col in (("r50_crop", "ResNet-50, ImageNet weights", BLUE), ("iatft_crop", "2022 clock reader, fine tuned", GREEN)):
        pts = []
        for f in (10, 25, 50, 100):
            cfg = prefix if f == 100 else f"{prefix}_f{f}"
            g = runs[runs.config == cfg]
            if len(g):
                pts.append((g.n_train.iloc[0], g.test_full.mean(), g.test_full.std(ddof=1) if len(g) > 1 else 0))
        if pts:
            x, y, e = map(np.array, zip(*pts))
            ax.errorbar(x, y, yerr=e, marker="o", color=col, capsize=3, label=lab)
    for v, lab in ((46.22, "Llama-3.2-11B + Swap-DPO"), (35.32, "Gemma3-12B + Swap-DPO"), (23.06, "Qwen2.5-VL-7B + Swap-DPO")):
        ax.axhline(v, color=RED, ls="--", lw=0.8, alpha=0.8)
        ax.text(640, v + 0.8, lab, fontsize=6.5, color=RED)
    c = configs()
    if "iat_released_crop" in c.index:
        ax.axhline(c.loc["iat_released_crop", "full"], color=ORANGE, ls=":", lw=1)
        ax.text(640, c.loc["iat_released_crop", "full"] - 3.6, "2022 clock reader, released, no TickTockVQA training", fontsize=6.5, color=ORANGE)
    ax.set_xscale("log")
    xs = sorted(runs[runs.config.isin(["r50_crop", "r50_crop_f10", "r50_crop_f25", "r50_crop_f50"])].n_train.unique())
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(xs))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{int(v):,}" for v in xs]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0, 80)
    ax.set_xlabel("TickTockVQA training photos (log scale)")
    ax.set_ylabel("full time accuracy (%)")
    ax.legend(fontsize=6.8, loc="lower right", frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    save(fig, "fig4_data")


# ------------------------------------------------------------------ figure 5: errors
def fig_errors(meta, best="iatft_crop_s0", ref="r50_crop_s0"):
    test = meta[meta.fold == "test"].set_index("idx")
    p = pd.read_parquet(PREDS / f"{best}.parquet").query("fold == 'test'").set_index("idx")
    gt = test.loc[p.index, "t"].to_numpy()
    pr = (p.ph * 60 + p.pm).to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1, 1.25]})
    ax[0].scatter(gt / 60, pr / 60, s=1.5, alpha=0.35, color=BLUE, rasterized=True)
    ax[0].plot([0, 12], [0, 12], color=GRAY, lw=0.6, ls="--")
    ax[0].set_xlabel("true time (hours on the dial)")
    ax[0].set_ylabel("predicted time")
    ax[0].set_xticks(range(0, 13, 3)); ax[0].set_yticks(range(0, 13, 3))
    ax[0].set_title(f"{NAMES.get(best.rsplit('_s', 1)[0], best)}: predictions")
    bd = pd.read_csv(RESULTS / "breakdown_clock_type.csv")
    cfgs = [best.rsplit("_s", 1)[0], ref.rsplit("_s", 1)[0], "iat_released_crop"]
    cols = [GREEN, BLUE, ORANGE]
    types = bd[bd.config == cfgs[0]].sort_values("full")["clock_type"].tolist()
    y = np.arange(len(types))
    for k, (cfg, col) in enumerate(zip(cfgs, cols)):
        d = bd[bd.config == cfg].set_index("clock_type").reindex(types)
        ax[1].barh(y + (k - 1) * 0.27, d.full, height=0.27, color=col, label=NAMES.get(cfg, "2022 clock reader, released"))
    n = bd[bd.config == cfgs[0]].set_index("clock_type").reindex(types)["n"]
    shown = [{"ETC": "Other"}.get(t, t) for t in types]
    ax[1].set_yticks(y, [f"{t} ({int(k)})" for t, k in zip(shown, n)], fontsize=7)
    ax[1].set_xlabel("full time accuracy (%), test photos")
    ax[1].legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.tight_layout()
    save(fig, "fig5_errors")


# ------------------------------------------------------------------ figure 6: Grad-CAM
def gradcam(model, x, head, layer):
    import torch

    acts = {}
    hook = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    out = model(x)
    hook.remove()
    logits = out[head]
    sel = logits.gather(1, logits.argmax(1, keepdim=True)).sum()
    g = torch.autograd.grad(sel, acts["a"])[0]
    cam = torch.relu((g.mean((2, 3), keepdim=True) * acts["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
    return cam.detach().cpu().numpy()


def fig_gradcam(meta, ckpt="r50_crop_s0"):
    import torch

    from models import build
    from train import to_tensor

    model = build("resnet50", "two", pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(RESULTS.parent / "data_cache" / "ckpt" / f"{ckpt}.pt", map_location="cuda"))
    crop = open_array("crop", crop_rule())
    p = pd.read_parquet(PREDS / f"{ckpt}.parquet").set_index("idx")
    cand = free_photos(meta)
    cand = cand[cand.idx.isin(p.index)]
    right = (p.loc[cand.idx, "ph"].values == cand.h.values) & (metrics.circ(p.loc[cand.idx, "pm"].values, cand.m.values, 60) <= 1)
    pick = cand[right].sample(4, random_state=11).idx.tolist()
    credits(meta, pick, "fig6_gradcam")
    x = to_tensor(crop[np.array(pick)]).requires_grad_(False)
    cams = {h: gradcam(model, x, h, model.backbone.layer4) for h in ("h", "m")}
    fig, ax = plt.subplots(3, len(pick), figsize=(6.4, 4.9))
    for j, i in enumerate(pick):
        ax[0, j].imshow(crop[i]); ax[0, j].set_title(f"read {fmt(int(p.ph[i]), int(p.pm[i]))}", fontsize=8.5)
        for r, h in ((1, "h"), (2, "m")):
            ax[r, j].imshow(crop[i]); ax[r, j].imshow(cams[h][j], cmap="jet", alpha=0.45)
        for r in range(3):
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
    ax[0, 0].set_ylabel("input crop"); ax[1, 0].set_ylabel("hour head"); ax[2, 0].set_ylabel("minute head")
    fig.tight_layout(w_pad=0.3, h_pad=0.3)
    save(fig, "fig6_gradcam")


FIGS = {"motivation": fig_motivation, "pipeline": fig_pipeline, "localization": fig_localization, "size": fig_size, "data": fig_data,
        "errors": fig_errors, "gradcam": fig_gradcam}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    args = ap.parse_args()
    meta = pd.read_parquet(META)
    for k in args.only:
        try:
            FIGS[k](meta)
        except FileNotFoundError as e:
            log(f"skipped {k}: missing {e.filename}")
        except KeyError as e:
            log(f"skipped {k}: missing result {e}")


if __name__ == "__main__":
    main()
