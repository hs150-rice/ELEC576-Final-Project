"""Collect every run into tables: seed averages, bootstrap intervals, breakdowns, paired comparisons.

python src/evaluate.py

Writes results/table_runs.csv (one row per run), results/table_configs.csv (one row per
configuration, averaged over seeds), results/table_paper_ticktockvqa.csv (the published numbers),
results/breakdown_<field>.csv, results/paired.csv, results/summary.json and results/extras.json.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import metrics
from utils import META, PREDS, RESULTS, load_json, log, save_json

RUNS = RESULTS / "runs"

# TickTockVQA test set, published numbers (Choi et al., CVPR 2026 Findings, arXiv 2603.08011).
# Baseline (B) setting. Zero shot rows of Llama, Gemma and Qwen and all fine tuned rows are from
# Table 3; SpatialVLM, InternVL3 and It's About Time are from Table 1. full_S is the swap equivalence
# full time accuracy where the paper reports it.
PAPER = [
    ("SpatialVLM-3B", 3.0e9, "none", 12.51, 6.44, 1.05, 161.68, None, "Table 1"),
    ("InternVL3-8B", 8.0e9, "none", 13.59, 9.08, 2.20, 159.92, None, "Table 1"),
    ("Qwen2.5-VL-7B", 7.0e9, "none", 17.65, 22.44, 6.04, 148.62, 7.26, "Table 3"),
    ("Llama-3.2-11B", 11.0e9, "none", 11.49, 8.58, 1.41, 156.96, 2.02, "Table 3"),
    ("Gemma3-12B", 12.0e9, "none", 13.00, 10.62, 2.12, 156.49, 3.05, "Table 3"),
    ("It's About Time", 48.5e6, "none", 28.95, 25.00, 18.54, 135.15, None, "Table 1"),
    ("Qwen2.5-VL-7B", 7.0e9, "SynClock", 28.11, 35.68, 16.12, 129.51, 18.28, "Table 3"),
    ("Qwen2.5-VL-7B", 7.0e9, "CtrlClock", 25.16, 37.45, 14.75, 131.14, 17.08, "Table 3"),
    ("Qwen2.5-VL-7B", 7.0e9, "TickTockVQA", 33.18, 41.51, 20.34, 104.31, 22.76, "Table 3"),
    ("Qwen2.5-VL-7B", 7.0e9, "TickTockVQA + Swap-DPO", 35.39, 46.16, 23.06, 96.42, 25.08, "Table 3"),
    ("Llama-3.2-11B", 11.0e9, "SynClock", 32.55, 39.24, 22.09, 126.77, 23.80, "Table 3"),
    ("Llama-3.2-11B", 11.0e9, "CtrlClock", 33.28, 40.10, 23.04, 128.10, 25.00, "Table 3"),
    ("Llama-3.2-11B", 11.0e9, "TickTockVQA", 56.05, 66.69, 45.78, 62.52, 48.10, "Table 3"),
    ("Llama-3.2-11B", 11.0e9, "TickTockVQA + Swap-DPO", 56.41, 66.69, 46.22, 61.93, 48.48, "Table 3"),
    ("Gemma3-12B", 12.0e9, "TickTockVQA", 46.37, 54.39, 34.21, 81.66, 37.11, "Table 3"),
    ("Gemma3-12B", 12.0e9, "TickTockVQA + Swap-DPO", 46.67, 57.54, 35.32, 81.86, 37.89, "Table 3"),
]
PAPER_COLS = ["model", "params", "training", "hour", "minute", "full", "mae_total", "full_S", "table"]


def paper_table() -> pd.DataFrame:
    return pd.DataFrame(PAPER, columns=PAPER_COLS)


def config_of(name: str) -> tuple[str, int]:
    m = re.match(r"(.*)_s(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def load_runs() -> pd.DataFrame:
    rows = []
    for p in sorted(RUNS.glob("*.json")):
        r = load_json(p)
        cfg, seed = config_of(r["name"])
        row = {"name": r["name"], "config": cfg, "seed": seed, "params": r.get("params"),
               "n_train": r.get("n_train"), "train_seconds": r.get("train_seconds"), "best_step": r.get("best_step")}
        row.update({f"test_{k}": v for k, v in r["test"].items()})
        if "val" in r:
            row.update({f"val_{k}": v for k, v in r["val"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def per_image(meta: pd.DataFrame, name: str, fold: str = "test") -> pd.DataFrame:
    p = pd.read_parquet(PREDS / f"{name}.parquet")
    p = p[p.fold == fold].sort_values("idx")
    gh, gm = meta.h.to_numpy()[p.idx], meta.m.to_numpy()[p.idx]
    hc, mc, fc, _ = metrics.correct(p.ph.to_numpy(), p.pm.to_numpy(), gh, gm)
    return pd.DataFrame({"idx": p.idx.to_numpy(), "full": fc.astype(float), "hour": hc.astype(float), "minute": mc.astype(float)})


def config_table(runs: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows, per_cfg = [], {}
    for cfg, g in runs.groupby("config"):
        imgs = [per_image(meta, n) for n in g["name"]]
        acc = np.mean([x["full"].to_numpy() for x in imgs], axis=0)  # per image, averaged over seeds
        per_cfg[cfg] = pd.Series(acc, index=imgs[0]["idx"].to_numpy())
        lo, hi = metrics.bootstrap_ci(acc)
        row = {"config": cfg, "seeds": len(g), "params": g["params"].iloc[0], "n_train": g["n_train"].iloc[0],
               "full_ci_lo": lo, "full_ci_hi": hi}
        for k in ["full", "hour", "minute", "mae_total", "full_S", "swap_errors", "full_tol2", "full_total", "minute_exact", "hour_off_by_one_with_minute_right"]:
            col = f"test_{k}"
            if col in g:
                row[k] = g[col].mean()
                row[f"{k}_std"] = g[col].std(ddof=1) if len(g) > 1 else np.nan
        if "val_full" in g:
            row["val_full"] = g["val_full"].mean()
        row["train_minutes"] = g["train_seconds"].mean() / 60 if g["train_seconds"].notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("full", ascending=False), per_cfg


def breakdown(meta: pd.DataFrame, per_cfg: dict, field: str, configs: list[str]) -> pd.DataFrame:
    test = meta[meta.fold == "test"].set_index("idx")
    out = []
    for cfg in configs:
        if cfg not in per_cfg:
            continue
        s = per_cfg[cfg]
        vals = test.loc[s.index, field]
        if field == "design":
            vals = vals.str.split("|").str[0].replace("", "none")
        for v, grp in s.groupby(vals.values):
            out.append({"config": cfg, field: v, "n": len(grp), "full": 100 * grp.mean()})
    return pd.DataFrame(out)


def extras(meta: pd.DataFrame, runs: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """Numbers quoted in the text that are not in the result tables: how often each configuration
    answers 10:10, accuracy per test source, and the paired differences the text relies on."""
    test = meta[meta.fold == "test"].set_index("idx")
    out = {"tenten_true_test": 100 * float(((test.h == 10) & (test.m == 10)).mean()), "tenten_pred": {}, "source": {}, "paired": {}}
    for cfg, g in runs.groupby("config"):
        shares, src = [], []
        for n in g["name"]:
            p = pd.read_parquet(PREDS / f"{n}.parquet").query("fold == 'test'").set_index("idx")
            shares.append(100 * float(((p.ph == 10) & (p.pm == 10)).mean()))
            _, _, fc, _ = metrics.correct(p.ph.to_numpy(), p.pm.to_numpy(), test.loc[p.index, "h"].to_numpy(), test.loc[p.index, "m"].to_numpy())
            src.append(pd.Series(fc.astype(float), index=p.index).groupby(test.loc[p.index, "source"]).mean() * 100)
        out["tenten_pred"][cfg] = float(np.mean(shares))
        out["source"][cfg] = pd.concat(src, axis=1).mean(axis=1).to_dict()
    # size of the chosen clock box, in percent of the photo area, by fold
    from utils import crop_rule
    from views import array_path
    b = pd.read_parquet(array_path("crop", crop_rule()).with_suffix(".boxes.parquet")).merge(meta[["idx", "fold", "width", "height"]], on="idx")
    b = b[b.has_box]
    area = 100 * (b.x2 - b.x1) * (b.y2 - b.y1) / (b.width * b.height)
    out["box_area_median"] = area.groupby(b.fold).median().to_dict()
    sb = b.merge(meta[["idx", "source"]], on="idx")
    out["box_area_median_source"] = (100 * (sb.x2 - sb.x1) * (sb.y2 - sb.y1) / (sb.width * sb.height)).groupby(sb.source).median().to_dict()
    # accuracy without COCO photos (the detector was trained on COCO), and on photos with several confident boxes
    from utils import DETECTIONS
    det = pd.read_parquet(DETECTIONS)
    strong = det[det.score >= 0.5].groupby("idx").size().reindex(test.index).fillna(0)
    out["multibox_share_test"] = 100 * float((strong >= 2).mean())
    out["noncoco"], out["multibox"], out["onebox"], out["best_step_max"], out["errors"] = {}, {}, {}, {}, {}
    for cfg, g in runs.groupby("config"):
        acc, kinds = [], []
        for n in g["name"]:
            p = pd.read_parquet(PREDS / f"{n}.parquet").query("fold == 'test'").set_index("idx")
            hc, mc, fc, _ = metrics.correct(p.ph.to_numpy(), p.pm.to_numpy(), test.loc[p.index, "h"].to_numpy(), test.loc[p.index, "m"].to_numpy())
            acc.append(pd.Series(fc.astype(float), index=p.index))
            err = max(1, int((~fc).sum()))
            kinds.append({"both_wrong": 100 * ((~hc) & (~mc)).sum() / err, "minute_only": 100 * (hc & ~mc).sum() / err,
                          "hour_only": 100 * ((~hc) & mc).sum() / err})
        out["errors"][cfg] = pd.DataFrame(kinds).mean().to_dict()
        a = pd.concat(acc, axis=1).mean(axis=1) * 100
        out["noncoco"][cfg] = float(a[test.loc[a.index, "source"] != "coco2017"].mean())
        out["multibox"][cfg] = float(a[strong.loc[a.index] >= 2].mean())
        out["onebox"][cfg] = float(a[strong.loc[a.index] == 1].mean())
        if g["best_step"].notna().any():
            out["best_step_max"][cfg] = int(g["best_step"].max())
    # the most frequent answers of each VLM run
    out["vlm_answers"] = {}
    for n in runs.loc[runs.name.str.startswith("vlm_"), "name"]:
        ans = pd.read_parquet(PREDS / f"{n}.parquet").query("fold == 'test'").answer.value_counts(normalize=True) * 100
        out["vlm_answers"][n] = {"top3_share": float(ans.head(3).sum()), **{a.replace(":", ""): float(v) for a, v in ans.head(3).items()}}
    for _, r in pairs.iterrows():
        out["paired"][f"{r.a}__{r.b}"] = {"diff": r.diff_pp, "lo": r.ci_lo, "hi": r.ci_hi}
        out["paired"][f"{r.b}__{r.a}"] = {"diff": -r.diff_pp, "lo": -r.ci_hi, "hi": -r.ci_lo}
    return out


def main():
    meta = pd.read_parquet(META)
    runs = load_runs()
    runs.to_csv(RESULTS / "table_runs.csv", index=False)
    cfg, per_cfg = config_table(runs[~runs.name.str.startswith("vlm_")], meta)
    vlm = runs[runs.name.str.startswith("vlm_")]
    for _, r in vlm.iterrows():
        a = per_image(meta, r["name"])["full"].to_numpy()
        per_cfg[r["name"]] = pd.Series(a, index=per_image(meta, r["name"])["idx"].to_numpy())
        lo, hi = metrics.bootstrap_ci(a)
        cfg = pd.concat([cfg, pd.DataFrame([{"config": r["name"], "seeds": 1, "params": r["params"], "full": r["test_full"], "hour": r["test_hour"],
                                             "minute": r["test_minute"], "mae_total": r["test_mae_total"], "full_S": r["test_full_S"],
                                             "full_ci_lo": lo, "full_ci_hi": hi}])], ignore_index=True)
    cfg.to_csv(RESULTS / "table_configs.csv", index=False)
    paper_table().to_csv(RESULTS / "table_paper_ticktockvqa.csv", index=False)
    top = cfg.sort_values("full", ascending=False)["config"].tolist()
    for field in ["source", "clock_type", "environment", "design", "transformation"]:
        breakdown(meta, per_cfg, field, top).to_csv(RESULTS / f"breakdown_{field}.csv", index=False)
    pairs = []
    keys = list(per_cfg)
    for a in keys:
        for b in keys:
            if a < b:
                lo, hi = metrics.paired_bootstrap_diff(per_cfg[a].to_numpy(), per_cfg[b].loc[per_cfg[a].index].to_numpy())
                pairs.append({"a": a, "b": b, "diff_pp": 100 * (per_cfg[a].mean() - per_cfg[b].mean()), "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(pairs).to_csv(RESULTS / "paired.csv", index=False)
    save_json({"n_runs": len(runs), "configs": cfg.set_index("config")[["full", "full_ci_lo", "full_ci_hi", "seeds"]].to_dict("index")},
              RESULTS / "summary.json")
    save_json(extras(meta, runs, pd.DataFrame(pairs)), RESULTS / "extras.json")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log("\n" + cfg[["config", "seeds", "params", "full", "full_std", "full_ci_lo", "full_ci_hi", "hour", "minute", "mae_total", "full_S", "val_full"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
