"""
plot_grade_errors.py
--------------------
A closer look at the embryos a grade model got wrong, for one model, dataset and
pipeline config: where every embryo's P(poor) falls relative to the cutoff, and
the misclassified crops themselves with what the model said.

Reads the predictions.csv written by infer_grade_FEMI.py (original FEMI models),
train_grade_probe_FEMI.py (FEMI probe) or train_grade_resnet.py (ResNet-18), the
crops they ran on, and the Gardner grade from the dataset's annotation file.

Run from preprocessing/ with the FEMI environment:
    python plot_grade_errors.py                                  # FEMI probe, Scope2022, A
    python plot_grade_errors.py --model original --dataset wcm2019 --config C
    python plot_grade_errors.py --pick random --n_per_type 18
    python plot_grade_errors.py --all                            # every model and dataset

Outputs in {report folder}/errors_{config}/:
    grade_prob_hist.png      per grade: P(poor) of the embryos labeled good and labeled
                             poor, overlaid as % of each label; the misclassified part of
                             each (wrong side of the cutoff) has a stronger fill
    errors_{grade}.png       misclassified crops, good called poor and poor called good,
                             each with a P(poor) bar (in its label's color), the true grade
                             and the other configs' P
    wrong.csv                every misclassified embryo, most confident first
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from infer_grade_FEMI import (GRADE_LABELS, GRID, INK, INK_MUTED, MODEL_TITLES, SURFACE, _style)
from train_grade_probe_FEMI import DATASETS

SCRIPT_DIR = Path(__file__).resolve().parent
REPORTS = {
    ("original", "scope2022"): SCRIPT_DIR / "scope2022_grade_output" / "femi_grade_predictions",
    ("original", "wcm2019"):   SCRIPT_DIR / "segmenter_grade_output" / "femi_grade_predictions",
    ("probe", "scope2022"):    SCRIPT_DIR / "grade_probe_output" / "scope2022",
    ("probe", "wcm2019"):      SCRIPT_DIR / "grade_probe_output" / "wcm2019",
    ("resnet", "scope2022"):   SCRIPT_DIR / "grade_resnet_output" / "scope2022",
    ("resnet", "wcm2019"):     SCRIPT_DIR / "grade_resnet_output" / "wcm2019",
}
MODEL_NAMES = {"original": "Original FEMI", "probe": "FEMI probe", "resnet": "ResNet-18"}
DATASET_NAMES = {"scope2022": "Scope2022", "wcm2019": "WCM 2019"}
SCORE_NAMES = {"icm": "ICM score", "te": "TE score", "bs": "BS"}
# Embryologist's label; slots 7 and 4 of the dataviz palette, since slots 1-3 mean
# pipelines A-C in the other plots (validated pair: CVD dE 38; amber is low contrast,
# so every panel also names the groups and counts in text).
GOOD, POOR = "#6250d6", "#eda100"
N_BINS = 20

log = logging.getLogger(__name__)


def load_errors(model: str, dataset: str, config: str, threshold: float) -> pd.DataFrame:
    """Graded rows of the report's predictions.csv, with p for `config`, the
    error type, the Gardner grade / day and the crop path."""
    table = pd.read_csv(REPORTS[model, dataset] / "predictions.csv", dtype={"embryo_id": str})
    table = table.dropna(subset=["truth_poor"]).copy()
    table["p"] = table[f"p_poor_{config}"]
    called_poor = table["p"] >= threshold
    table["error"] = np.select([called_poor & (table["truth_poor"] == 0),
                                ~called_poor & (table["truth_poor"] == 1)],
                               ["good called poor", "poor called good"], "")

    spec = DATASETS[dataset]
    read = pd.read_csv if str(spec["annotation_file"]).endswith(".csv") else pd.read_excel
    notes = read(spec["annotation_file"], usecols=[spec["id_col"], spec["grade_col"], spec["day_col"]],
                 dtype={spec["id_col"]: str}).drop_duplicates(spec["id_col"]).set_index(spec["id_col"])
    table["grade"] = table["embryo_id"].map(notes[spec["grade_col"]]).astype(str).str.strip()
    day = notes[spec["day_col"]].astype(str).str.extract(r"(\d+)")[0]
    table["day"] = table["embryo_id"].map(day)
    table["filepath"] = [str(Path(spec["crops_dir"]) / config / d / i)
                         for d, i in zip(table["dataset"], table["image"])]
    return table


def pick(wrong: pd.DataFrame, error: str, n: int, how: str, seed: int) -> pd.DataFrame:
    """n errors of one type: the most confidently wrong (furthest from the cutoff) or random."""
    rows = wrong[wrong["error"] == error]
    if how == "random":
        return rows.sample(min(n, len(rows)), random_state=seed)
    return rows.sort_values("p", ascending=(error == "poor called good")).head(n)


# ── Plots ─────────────────────────────────────────────────────────────────

def plot_histograms(table: pd.DataFrame, threshold: float, title: str, plt, out_path: Path) -> None:
    """One panel per grade: P(poor) of the embryos labeled good and those labeled
    poor, overlaid, each as % of its own label so the shapes compare despite the
    different group sizes. The part of each histogram on the wrong side of the
    cutoff (the misclassified embryos) has a stronger fill."""
    grades = [g for g in GRADE_LABELS if g in set(table["model"])]
    edges = np.linspace(0, 1, N_BINS + 1)
    fig, axes = plt.subplots(1, len(grades), figsize=(4.6 * len(grades), 4.6), squeeze=False,
                             facecolor=SURFACE)
    for ax, grade in zip(axes[0], grades):
        _style(ax)
        t = table[table["model"] == grade]
        lines, errors = [], []
        # label, color, error type, bins on the wrong side of the cutoff
        groups = [(0, GOOD, "good called poor", edges[:-1] >= threshold),
                  (1, POOR, "poor called good", edges[1:] <= threshold)]
        for truth, color, error, wrong_side in groups:
            sub = t[t["truth_poor"] == truth]
            pct = 100 * np.histogram(sub["p"], bins=edges)[0] / max(len(sub), 1)
            ax.bar(edges[:-1][~wrong_side], pct[~wrong_side], width=np.diff(edges)[~wrong_side],
                   align="edge", color=color, alpha=0.15, lw=0)
            # misclassified: stronger fill plus hatching, visible even where it is thin
            ax.bar(edges[:-1][wrong_side], pct[wrong_side], width=np.diff(edges)[wrong_side],
                   align="edge", facecolor=color, alpha=0.6, hatch="////", edgecolor=SURFACE, lw=0)
            lines.append((pct, color))
            n_wrong = int((sub["error"] == error).sum())
            label = "poor" if truth else "good"
            errors.append(f"labeled {label} (n = {len(sub)}): {n_wrong} called "
                          f"{'good' if truth else 'poor'} ({100 * n_wrong / max(len(sub), 1):.1f}%)")
        # outlines on top of both fills, so each shape stays visible where they overlap
        for pct, color in lines:
            ax.stairs(pct, edges, color=color, lw=2)
        ax.axvline(threshold, color=INK, lw=1, ls="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, max(pct.max() for pct, _ in lines) * 1.05)
        ax.set_xlabel("model's P(poor)", color=INK)
        if ax is axes[0, 0]:
            ax.set_ylabel(f"% of embryos with that label (bins of {1 / N_BINS:g})", color=INK)
        ax.set_title(f"{MODEL_TITLES[grade]}\n" + "\n".join(errors), fontsize=10, color=INK, loc="left")
    fig.legend([plt.Line2D([0], [0], color=GOOD, lw=2), plt.Line2D([0], [0], color=POOR, lw=2),
                plt.Rectangle((0, 0), 1, 1, color=INK_MUTED, alpha=0.15),
                plt.Rectangle((0, 0), 1, 1, facecolor=INK_MUTED, alpha=0.6, hatch="////",
                              edgecolor=SURFACE, lw=0),
                plt.Line2D([0], [0], color=INK, lw=1, ls="--")],
               ["labeled good", "labeled poor", "light fill: called correctly",
                "hatched fill: misclassified (wrong side of cutoff)", f"cutoff {threshold:g}"],
               frameon=False, fontsize=9, labelcolor=INK, loc="lower center",
               ncol=5 if len(grades) >= 3 else 3)   # two rows when the figure is narrow
    fig.suptitle(f"Where the model's P(poor) falls, by the embryologist's label\n{title}",
                 color=INK, x=0.02, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.06 if len(grades) >= 3 else 0.1, 1, 0.97))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def _caption(r: pd.Series, grade: str, config: str, configs: list[str]) -> str:
    score = f"{SCORE_NAMES[grade]} {r['truth_score']:.0f}"
    if grade == "bs" and isinstance(r["day"], str):
        score += f", D{r['day']}"
    others = "  ".join(f"{c} {r[f'p_poor_{c}']:.2f}" for c in configs if c != config)
    return f"{r['embryo_id']}\ntrue {r['grade']}  ({score})\nother: {others}"


def plot_gallery(table: pd.DataFrame, grade: str, config: str, configs: list[str], n: int,
                 how: str, seed: int, threshold: float, title: str, plt, out_path: Path) -> None:
    """Misclassified crops: good called poor (top) and poor called good (bottom).
    Under each crop, a bar shows P(poor) with the cutoff tick. Laid out in inches:
    each tile is a square crop over a fixed-height caption."""
    t = table[table["model"] == grade]
    n_cols, img, cap, gap, head, top = 6, 1.9, 0.95, 0.12, 0.45, 0.75
    groups = [(e, pick(t, e, n, how, seed)) for e in ("good called poor", "poor called good")]
    n_rows = [max(1, -(-len(rows) // n_cols)) for _, rows in groups]
    width = n_cols * img + (n_cols + 1) * gap
    height = top + sum(head + r * (img + cap) for r in n_rows)
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    order = "most confident first" if how == "confident" else "random sample"

    y = height - top    # inches from the bottom, moving down
    for block_rows, (error, rows) in zip(n_rows, groups):
        n_total = int((t["error"] == error).sum())
        fig.text(gap / width, (y - 0.1) / height,
                 f"{error.capitalize()}: {len(rows)} of {n_total} shown ({order})",
                 ha="left", va="top", fontsize=11, color=INK)
        y -= head
        for i, (_, r) in enumerate(rows.iterrows()):
            row, col = divmod(i, n_cols)
            left = gap + col * (img + gap)
            bottom = y - (row + 1) * img - row * cap
            ax = fig.add_axes((left / width, bottom / height, img / width, img / height))
            ax.axis("off")
            with Image.open(r["filepath"]) as im:
                ax.imshow(im.convert("RGB"))
            # P(poor) bar: track, fill up to p, tick at the cutoff
            for x, w, color in ((0, 1, GRID), (0, r["p"], POOR if r["truth_poor"] else GOOD)):
                ax.add_patch(plt.Rectangle((x, -0.08), w, 0.05, transform=ax.transAxes,
                                           color=color, clip_on=False))
            ax.plot([threshold, threshold], [-0.095, -0.015], transform=ax.transAxes, color=INK,
                    lw=1, clip_on=False)
            ax.text(0, -0.11, f"P(poor) = {r['p']:.2f}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, color=INK, fontweight="bold")
            ax.text(0, -0.2, _caption(r, grade, config, configs), transform=ax.transAxes,
                    ha="left", va="top", fontsize=7, color=INK_MUTED, linespacing=1.3)
        y -= block_rows * (img + cap)
    fig.text(gap / width, (height - 0.1) / height,
             f"Misclassified embryos · {MODEL_TITLES[grade]}\n{title}",
             ha="left", va="top", fontsize=12, color=INK)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def run(model: str, dataset: str, config: str, args, plt) -> None:
    table = load_errors(model, dataset, config, args.threshold)
    configs = sorted(c.removeprefix("p_poor_") for c in table if c.startswith("p_poor_"))
    out = REPORTS[model, dataset] / f"errors_{config}"
    out.mkdir(exist_ok=True)
    title = f"{MODEL_NAMES[model]} · {DATASET_NAMES[dataset]} · pipeline {config}"

    wrong = table[table["error"] != ""].assign(confidence=lambda d: (d["p"] - args.threshold).abs())
    wrong.sort_values(["model", "confidence"], ascending=[True, False])[
        ["model", "error", "embryo_id", "image", "p"] + [f"p_poor_{c}" for c in configs]
        + ["truth_score", "grade", "day", "filepath"]].to_csv(out / "wrong.csv", index=False)

    plot_histograms(table, args.threshold, title, plt, out / "grade_prob_hist.png")
    for grade in [g for g in GRADE_LABELS if g in set(table["model"])]:
        plot_gallery(table, grade, config, configs, args.n_per_type, args.pick, args.seed,
                     args.threshold, title, plt, out / f"errors_{grade}.png")
    log.info(f"[{title}] {len(wrong)} misclassified grade calls -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_NAMES), default="probe")
    parser.add_argument("--dataset", choices=list(DATASET_NAMES), default="scope2022")
    parser.add_argument("--config", default="A", help="Pipeline config whose errors to show")
    parser.add_argument("--all", action="store_true", help="Every model and dataset with a report")
    parser.add_argument("--pick", choices=["confident", "random"], default="confident",
                        help="Which errors the galleries show: furthest from the cutoff, or random")
    parser.add_argument("--n_per_type", type=int, default=12, help="Crops per error type")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Cutoff the reports used (p_poor at or above = poor)")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [k for k, f in REPORTS.items() if (f / "predictions.csv").exists()] if args.all \
        else [(args.model, args.dataset)]
    for model, dataset in runs:
        run(model, dataset, args.config, args, plt)
