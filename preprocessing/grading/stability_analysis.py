"""
stability_analysis.py
---------------------
Is a crop pipeline config stable for the same embryo across nearby focal depths
and time points, and does it stay accurate on blurrier planes?

For each graded Scope2022 embryo, each neighbor frame (frames.build_stability_frames)
is compared with the graded frame, per config:
    box_shift      1 - IoU of the two crop boxes (label-free; 0 = same box)
    emb_cosine     cosine similarity of the FEMI patch-mean embeddings (label-free)
    abs_dp         |P(poor) neighbor - P(poor) graded frame|, per model and grade
    flip           the poor / good call differs from the graded frame's
    correct        the neighbor frame's call matches the truth (accuracy)
averaged per embryo within a neighbor group:
    near focus     focal depth -30, -15, +15, +30   (primary)
    far focus      focal depth -60, +60             (stress test)
    adjacent time  previous / next frame (~20 min) at focal depth 0
Configs are compared per embryo (first - second), with a 95% bootstrap CI over
patients. Lower is better for box_shift, abs_dp and flip; higher for emb_cosine
and correct.

Run from preprocessing/ with the FEMI environment, after grading.score_stability_frames:
    python -m grading.stability_analysis
    python -m grading.stability_analysis --pairs C-A

Outputs in {output_dir} (default outputs/stability_analysis):
    per_embryo.csv           embryo, group, config, metric, model, grade, value
    by_config.csv            mean of each metric per group and config
    paired.csv               first - second per metric, group (and model, grade): mean, 95% CI
    accuracy_by_depth.csv    accuracy per focal depth / time offset, model, grade and config
    stability_{box_overlap,embedding_cosine,abs_dp,flips,accuracy}.png
                             one figure per metric: the first --pairs pair (default C vs A) side
                             by side per neighbor group (columns) and model / grade (rows); violins
                             of per-embryo values (bars with 95% CI for flips and accuracy),
                             annotated with the paired difference and its 95% CI
    accuracy_by_depth.png    accuracy against focal depth, per model and grade
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUTPUTS_DIR, SCOPE_GRADE_DIR
from embeddings.extract_embedding import load_config_embeddings
from embeddings.neighbor_agreement import paired_bootstrap
from grading.flawed_crop_subset import box_iou
from grading.infer_grade_FEMI import MODEL_TITLES
from plot_style import CONFIG_COLORS, INK, INK_MUTED, SURFACE, style_axes
from segmentation.eval_segmenter import CONFIG_TYPES, crop_box

DEFAULT_STABILITY_DIR = OUTPUTS_DIR / "scope2022_stability"
DEFAULT_OUTPUT_DIR = OUTPUTS_DIR / "stability_analysis"
PRED_DIRS = {"probe": OUTPUTS_DIR / "grade_probe" / "scope2022",
             "resnet": OUTPUTS_DIR / "grade_resnet" / "scope2022"}
MODEL_NAMES = {"probe": "FEMI probe", "resnet": "ResNet-18"}
GROUPS = {"focal_m30": "near focus", "focal_m15": "near focus", "focal_p15": "near focus",
          "focal_p30": "near focus", "focal_m60": "far focus", "focal_p60": "far focus",
          "time_m1": "adjacent time", "time_p1": "adjacent time"}
GROUP_ORDER = ["near focus", "far focus", "adjacent time"]
METRICS = {"box_shift": "crop box shift (1 - IoU)", "emb_cosine": "embedding cosine",
           "abs_dp": "|Δ P(poor)|", "flip": "call flips (share)"}
GRADES = ("icm", "te", "bs")

log = logging.getLogger(__name__)


# ── Inputs ────────────────────────────────────────────────────────────────

def final_boxes(manifest: pd.DataFrame) -> pd.Series:
    """(dataset, image, config) -> the box each crop was cut from, recomputed from
    the raw box where the manifest predates its crop_box_xyxy column."""
    out = {}
    for r in manifest.itertuples(index=False):
        box = getattr(r, "crop_box_xyxy", np.nan)
        if not isinstance(box, str):
            ct = CONFIG_TYPES[r.config]
            raw = [float(v) for v in r.bbox_xyxy.split()]
            box = " ".join(str(int(v)) for v in crop_box(
                {"bbox": raw, "crop_style": ct["crop_style"]}, 224, 224))
        out[(r.dataset, r.image, r.config)] = box
    return pd.Series(out)


def load_predictions(stability_dir: Path, configs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Neighbor-frame and graded-frame P(poor), long: model, grade, config, image, p_poor."""
    nb = pd.read_csv(stability_dir / "stability_predictions.csv", dtype={"embryo_id": str})
    base = []
    for model, folder in PRED_DIRS.items():
        t = pd.read_csv(folder / "predictions.csv", dtype={"embryo_id": str})
        for c in configs:
            base.append(t[["model", "image", "embryo_id", "truth_poor", f"p_poor_{c}"]]
                        .rename(columns={"model": "grade", f"p_poor_{c}": "p_poor"})
                        .assign(model=model, config=c))
    return nb, pd.concat(base, ignore_index=True)


# ── Metrics ───────────────────────────────────────────────────────────────

def frame_metrics(frames: pd.DataFrame, configs: list[str], stability_dir: Path) -> pd.DataFrame:
    """One row per neighbor frame, config and metric (model / grade where relevant)."""
    nb_boxes = final_boxes(pd.read_csv(stability_dir / "crop_manifest.csv"))
    base_boxes = final_boxes(pd.read_csv(SCOPE_GRADE_DIR / "crop_manifest.csv"))
    base_dataset = pd.read_csv(SCOPE_GRADE_DIR / "crop_manifest.csv")["dataset"].iloc[0]
    rows = []
    for c in configs:
        nb_emb = load_config_embeddings(str(stability_dir / "femi_patchmean_embeddings"), c)
        base_emb = load_config_embeddings(str(SCOPE_GRADE_DIR / "femi_patchmean_embeddings"), c).droplevel("dataset")
        f = frames.copy()
        f["box_shift"] = [1 - box_iou(nb_boxes[(v, i, c)], base_boxes[(base_dataset, g, c)])
                          for v, i, g in zip(f["variant"], f["image"], f["graded_image"])]
        a = np.stack(nb_emb.loc[pd.MultiIndex.from_frame(f[["variant", "image"]])].to_numpy())
        b = np.stack(base_emb.loc[f["graded_image"]].to_numpy())
        f["emb_cosine"] = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        for m in ("box_shift", "emb_cosine"):
            rows.append(f[["variant", "group", "embryo_id", "patient_id"]].assign(
                config=c, metric=m, model="", grade="", value=f[m]))
    return pd.concat(rows, ignore_index=True)


def prediction_metrics(frames: pd.DataFrame, nb: pd.DataFrame, base: pd.DataFrame,
                       threshold: float) -> pd.DataFrame:
    nb = nb.rename(columns={"dataset": "variant"}).merge(
        frames[["variant", "image", "graded_image", "group", "patient_id"]], on=["variant", "image"])
    m = nb.merge(base.rename(columns={"image": "graded_image", "p_poor": "p_base"}),
                 on=["graded_image", "embryo_id", "model", "grade", "config"])
    m["abs_dp"] = (m["p_poor"] - m["p_base"]).abs()
    m["flip"] = ((m["p_poor"] >= threshold) != (m["p_base"] >= threshold)).astype(float)
    m["correct"] = np.where(m["truth_poor"].isna(), np.nan,
                            ((m["p_poor"] >= threshold) == (m["truth_poor"] == 1)).astype(float))
    keep = ["variant", "group", "embryo_id", "patient_id", "config", "model", "grade"]
    return pd.concat([m[keep].assign(metric=k, value=m[k]) for k in ("abs_dp", "flip", "correct")],
                     ignore_index=True).dropna(subset=["value"])


def per_embryo(long: pd.DataFrame) -> pd.DataFrame:
    return long.groupby(["embryo_id", "patient_id", "group", "config", "metric", "model", "grade"],
                        as_index=False)["value"].mean()


def paired(emb: pd.DataFrame, pairs: list[tuple[str, str]], n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for (group, metric, model, grade), g in emb.groupby(["group", "metric", "model", "grade"]):
        w = g.pivot_table(index=["embryo_id", "patient_id"], columns="config", values="value")
        for a, b in pairs:
            if a not in w or b not in w:
                continue
            d = (w[a] - w[b]).dropna()
            lo, hi = paired_bootstrap(d.to_numpy(), d.index.get_level_values("patient_id").to_numpy(), n_boot, seed)
            rows.append({"group": group, "metric": metric, "model": model, "grade": grade, "pair": f"{a}-{b}",
                         "n_embryos": len(d), "mean_first": w[a].mean(), "mean_second": w[b].mean(),
                         "diff": d.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


# ── Plots ─────────────────────────────────────────────────────────────────

# Figures comparing two configs side by side, one per metric:
#   name: (file, y label, direction note, per-embryo transform, scale for the annotation, unit, kind)
SIDE_METRICS = {
    "box_shift": ("stability_box_overlap.png", "crop box IoU with the graded frame's crop", "higher = more stable",
                  lambda v: 1 - v, 1, "", "violin"),
    "emb_cosine": ("stability_embedding_cosine.png", "FEMI embedding cosine with the graded frame",
                   "higher = more stable", lambda v: v, 1, "", "violin"),
    "abs_dp": ("stability_abs_dp.png", "|Δ P(poor)| vs the graded frame (points)", "lower = more stable",
               lambda v: 100 * v, 100, " pts", "violin"),
    "flip": ("stability_flips.png", "call flips vs the graded frame (% of frames)", "lower = more stable",
             lambda v: 100 * v, 100, " pp", "bar"),
    "correct": ("stability_accuracy.png", "accuracy on the neighbor frames (%)", "higher = more accurate",
                lambda v: 100 * v, 100, " pp", "bar"),
}
LOWER_IS_BETTER = {"abs_dp", "flip"}


def _annotate(ax, metric, t, scale, unit, first, second):
    """C - A of the plotted quantity with its paired 95% CI; bold and named when significant."""
    sign = -1 if metric == "box_shift" else 1            # box overlap = 1 - box_shift
    d, lo, hi = (sign * scale * t[k] for k in ("diff", "ci_low", "ci_high"))
    lo, hi = sorted((lo, hi))
    sig = lo > 0 or hi < 0
    digits = 3 if scale == 1 else 2
    text = f"{first} − {second} {d:+.{digits}f}{unit}\n[{lo:+.{digits}f}, {hi:+.{digits}f}]"
    if sig:
        first_better = (d < 0) if metric in LOWER_IS_BETTER else (d > 0)
        text += f"  ·  {first if first_better else second} better"
    ax.annotate(text, (0.5, 0.985), xycoords="axes fraction", ha="center", va="top", fontsize=8.5,
                color=INK if sig else INK_MUTED, fontweight="bold" if sig else "normal",
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9))


def plot_side_by_side(emb: pd.DataFrame, by_config: pd.DataFrame, pair_table: pd.DataFrame,
                      pair: tuple[str, str], plt, out_dir: Path) -> list[str]:
    """One figure per metric: the pair's configs side by side (second on the left), per neighbor
    group (columns) and, for prediction metrics, per model and grade (rows). Continuous metrics
    as violins of per-embryo values, flips and accuracy as bars of the mean with 95% CI."""
    first, second = pair
    configs = [second, first]
    colors = {c: CONFIG_COLORS["ABC".index(c)] for c in configs}
    pair_name = f"{first}-{second}"
    written = []
    for metric, (fname, ylabel, direction, transform, scale, unit, kind) in SIDE_METRICS.items():
        rows = [("", "")] if metric in ("box_shift", "emb_cosine") else [(m, g) for m in PRED_DIRS for g in GRADES]
        fig, axes = plt.subplots(len(rows), len(GROUP_ORDER),
                                 figsize=(4.0 * len(GROUP_ORDER), 2.7 * len(rows) + (1.3 if len(rows) > 1 else 1.6)),
                                 squeeze=False, sharey="row" if kind == "bar" else False, facecolor=SURFACE)
        for r, (model, grade) in enumerate(rows):
            for col, group in enumerate(GROUP_ORDER):
                ax = axes[r, col]
                style_axes(ax)
                sel = (emb["metric"] == metric) & (emb["group"] == group) & \
                      (emb["model"].fillna("") == model) & (emb["grade"].fillna("") == grade)
                if kind == "violin":
                    values = [transform(emb.loc[sel & (emb["config"] == c), "value"].to_numpy()) for c in configs]
                    parts = ax.violinplot(values, positions=[0, 1], widths=0.8, showextrema=False)
                    for body, c in zip(parts["bodies"], configs):
                        body.set_facecolor(colors[c]); body.set_edgecolor(colors[c]); body.set_alpha(0.35)
                    for x, v, c in zip((0, 1), values, configs):
                        q1, med, q3 = np.percentile(v, [25, 50, 75])
                        ax.plot([x, x], [q1, q3], color=colors[c], lw=5, solid_capstyle="butt")
                        ax.plot(x, med, "o", ms=6, color=SURFACE, mec=colors[c], mew=1.8)
                    lo, hi = np.percentile(np.concatenate(values), [0.5, 99.5])
                    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.32 * (hi - lo))
                else:
                    b = by_config[(by_config["metric"] == metric) & (by_config["group"] == group)
                                  & (by_config["model"].fillna("") == model)
                                  & (by_config["grade"].fillna("") == grade)].set_index("config")
                    m = [scale * b.loc[c, "mean"] for c in configs]
                    err = [[scale * (b.loc[c, "mean"] - b.loc[c, "ci_low"]) for c in configs],
                           [scale * (b.loc[c, "ci_high"] - b.loc[c, "mean"]) for c in configs]]
                    ax.bar([0, 1], m, width=0.6, color=[colors[c] for c in configs], edgecolor=SURFACE, lw=2)
                    ax.errorbar([0, 1], m, yerr=err, fmt="none", ecolor=INK, elinewidth=1.4, capsize=0)
                    # Shared across the row: the tallest bar (with CI) of any group, plus headroom.
                    row = by_config[(by_config["metric"] == metric) & (by_config["model"].fillna("") == model)
                                    & (by_config["grade"].fillna("") == grade)
                                    & by_config["config"].isin(configs)]
                    ax.set_ylim(0, (100 if metric == "correct" else scale * row["ci_high"].max()) * 1.32)
                t = pair_table[(pair_table["metric"] == metric) & (pair_table["group"] == group)
                               & (pair_table["pair"] == pair_name) & (pair_table["model"].fillna("") == model)
                               & (pair_table["grade"].fillna("") == grade)]
                if not t.empty:
                    _annotate(ax, metric, t.iloc[0], scale, unit, first, second)
                ax.set_xticks([0, 1])
                ax.set_xticklabels([f"pipeline {c}" for c in configs], fontsize=9)
                ax.set_xlim(-0.6, 1.6)
                ax.tick_params(axis="y", labelsize=8)
                # The headroom above the data holds the annotation: no ticks past the metric's maximum.
                cap = {"box_shift": 1, "emb_cosine": 1, "correct": 100, "flip": 100}.get(metric, np.inf)
                bottom, top = ax.get_ylim()
                ax.set_yticks([v for v in ax.get_yticks() if bottom <= v <= min(cap, top)])
                ax.set_ylim(bottom, top)
                if r == 0:
                    ax.set_title(group, fontsize=11, color=INK, loc="left")
            axes[r, 0].set_ylabel(f"{MODEL_NAMES[model]} {grade.upper()}" if model else ylabel,
                                  color=INK, fontsize=9)
        n = int(pair_table["n_embryos"].max())
        shape = ("violins = per-embryo values (mean over the group's neighbor frames), dot = median, "
                 "bar = interquartile range; axis clipped to the middle 99%" if kind == "violin"
                 else "bars = mean over embryos with 95% CI (bootstrap over patients)")
        fig.suptitle(f"{ylabel[0].upper() + ylabel[1:]}: pipeline {second} vs {first} ({direction}) · "
                     f"Scope2022, {n:,} embryos\n{shape}\nAbove each pair: paired {first} − {second} with "
                     "95% CI (bootstrap over patients); bold = CI excludes 0", color=INK, x=0.01, ha="left",
                     fontsize=10.5)
        fig.tight_layout()
        fig.subplots_adjust(top=1 - 1.3 / fig.get_figheight())   # room for the 3-line title
        fig.savefig(out_dir / fname, dpi=150, facecolor=SURFACE)
        plt.close(fig)
        written.append(fname)
    return written


def plot_accuracy_by_depth(acc: pd.DataFrame, configs: list[str], plt, out_path: Path) -> None:
    depths = sorted(acc["focal"].dropna().unique())
    fig, axes = plt.subplots(len(PRED_DIRS), len(GRADES), figsize=(4.4 * len(GRADES), 3.4 * len(PRED_DIRS)),
                             squeeze=False, sharex=True, facecolor=SURFACE)
    for r, model in enumerate(PRED_DIRS):
        for col, grade in enumerate(GRADES):
            ax = axes[r, col]
            style_axes(ax)
            for c in configs:
                s = acc[(acc["model"] == model) & (acc["grade"] == grade) & (acc["config"] == c)
                        & acc["focal"].notna()].set_index("focal").reindex(depths)
                ax.plot(depths, s["accuracy"], "-o", color=CONFIG_COLORS[configs.index(c)], lw=2, ms=5, label=c)
            ax.set_title(f"{MODEL_NAMES[model]} · {MODEL_TITLES[grade]}", fontsize=10, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel("accuracy (%)", color=INK)
            if r == len(PRED_DIRS) - 1:
                ax.set_xlabel("focal depth (0 = graded plane)", color=INK)
            ax.set_xticks(depths)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, title="Pipeline", frameon=False, fontsize=9, title_fontsize=9,
               labelcolor=INK, loc="upper right", ncol=len(configs))
    fig.suptitle("Accuracy on blurrier planes: the grade applies to every focal depth of the graded time point",
                 color=INK, x=0.02, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stability_dir", default=str(DEFAULT_STABILITY_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--configs", default="A,B,C")
    parser.add_argument("--pairs", default="C-A,C-B")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stability_dir, out = Path(args.stability_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    configs = args.configs.split(",")
    pairs = [tuple(p.split("-")) for p in args.pairs.split(",")]

    frames = pd.read_csv(stability_dir / "stability_frames.csv", dtype={"embryo_id": str})
    frames["group"] = frames["variant"].map(GROUPS)
    patients = pd.read_csv(OUTPUTS_DIR / "grade_probe" / "folds.csv", dtype=str).set_index("embryo_id")["patient_id"]
    frames["patient_id"] = frames["embryo_id"].map(patients)

    nb, base = load_predictions(stability_dir, configs)
    long = pd.concat([frame_metrics(frames, configs, stability_dir),
                      prediction_metrics(frames, nb, base, args.threshold)], ignore_index=True)
    emb = per_embryo(long)
    emb.to_csv(out / "per_embryo.csv", index=False)

    by_config = []
    for (group, metric, model, grade, config), g in emb.groupby(["group", "metric", "model", "grade", "config"]):
        mean = g["value"].mean()
        lo, hi = paired_bootstrap(g["value"].to_numpy(), g["patient_id"].to_numpy(), args.n_boot, args.seed)
        by_config.append({"group": group, "metric": metric, "model": model, "grade": grade, "config": config,
                          "n_embryos": len(g), "mean": mean, "ci_low": lo, "ci_high": hi})
    by_config = pd.DataFrame(by_config)
    by_config.to_csv(out / "by_config.csv", index=False)
    pair_table = paired(emb, pairs, args.n_boot, args.seed)
    pair_table.to_csv(out / "paired.csv", index=False)

    # Accuracy per focal depth (graded plane = 0 from the out-of-fold predictions) and time offset.
    acc_rows = long[long["metric"] == "correct"].merge(frames[["variant", "focal", "index_offset"]].drop_duplicates(),
                                                       on="variant")
    acc_rows.loc[acc_rows["index_offset"] != 0, "focal"] = np.nan
    acc = acc_rows.groupby(["variant", "focal", "model", "grade", "config"], dropna=False, as_index=False)["value"] \
        .mean().rename(columns={"value": "accuracy"})
    base_acc = base.dropna(subset=["truth_poor"]).assign(
        accuracy=lambda d: ((d["p_poor"] >= args.threshold) == (d["truth_poor"] == 1)).astype(float)) \
        .groupby(["model", "grade", "config"], as_index=False)["accuracy"].mean().assign(variant="graded", focal=0.0)
    acc = pd.concat([acc, base_acc], ignore_index=True)
    acc["accuracy"] = (100 * acc["accuracy"]).round(2)
    acc.to_csv(out / "accuracy_by_depth.csv", index=False)

    plot_side_by_side(emb, by_config, pair_table, pairs[0], plt, out)
    plot_accuracy_by_depth(acc, configs, plt, out / "accuracy_by_depth.png")
    log.info(f"Written to {out}")
