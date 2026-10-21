"""
plot_grade_pca.py
-----------------
2D PCA of one pipeline's embeddings of the grade-hour frames, colored by
grade, by the frame's development stage and by the frame's hour, to see whether
embryos of the same grade share a neighborhood. The stage is the code before the
focal suffix in the image name (10080161_0394_135.3_SB_0.jpg -> SB).

Grade figures color each embryo by its grade group on an ordered ramp, earliest
or best grade lightest; ungraded embryos are gray. The hour figure colors every
embryo on a single-hue ramp.

Run from preprocessing/ after extract_embedding_FEMI.py / _DINO.py:
    python plot_grade_pca.py
    python plot_grade_pca.py --embeddings_dir segmenter_grade_output/dino_embeddings --config C

Outputs in {output_dir} (default segmenter_grade_output/pca_plots):
    {model}_{config}_pca_by_expansion.png, _by_icm.png, _by_te.png, _by_stage.png, _by_hour.png
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
GRADE_DIR = SCRIPT_DIR / "segmenter_grade_output"

BACKGROUND = "#d6d5d0"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
# Blue ramp, steps 250 -> 700: the lightest end still shows on white.
HOUR_CMAP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])

# Grade ramp, light -> dark; plot_groups trims both ends, since pure yellow barely shows on white.
GRADE_CMAP = plt.get_cmap("viridis_r")

# (label, values) in grade order. Rare values share a group with their neighbors.
EXP_GROUPS = [
    ("MOR / CAV", ["MOR", "CAVM", "CM", "CAV", "VAC"]),
    ("1", ["1"]), ("1-2", ["1-2"]), ("2", ["2"]), ("2-3", ["2-3"]), ("3", ["3"]),
    ("4-5", ["4", "5"]), ("6", ["6"]),
]
ICM_GROUPS = [(v, [v]) for v in ["A", "A-", "B", "B-", "B-/C", "C"]]
TE_GROUPS = [(v, [v]) for v in ["A", "A-", "B", "B-", "B-/C"]] + [("C, C-/C", ["C", "C-/C"])]
# Cell counts (5-9+) are cleavage-stage frames.
STAGE_GROUPS = [
    ("Cleavage (5-9+ cells)", ["5", "6", "7", "8", "9+"]), ("Morula (M)", ["M"]),
    ("Start blastocyst (SB)", ["SB"]), ("Blastocyst (B)", ["B"]),
    ("Expanded (EB)", ["EB"]), ("Hatching (HB)", ["HB"]),
]


def stage_from_image(image: str) -> str:
    return image.rsplit("_", 2)[1]


def pca_2d(emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = emb - emb.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T, (s[:2] ** 2) / np.sum(s ** 2)


def style_axes(ax, explained: np.ndarray, show_x: bool, show_y: bool) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(BACKGROUND)
    if show_x:
        ax.set_xlabel(f"PC1 ({explained[0]:.0%} of variance)", color=TEXT_MUTED, fontsize=9)
    if show_y:
        ax.set_ylabel(f"PC2 ({explained[1]:.0%} of variance)", color=TEXT_MUTED, fontsize=9)


def plot_groups(coords, explained, values: pd.Series, groups, title: str, out_path: Path) -> None:
    """Every embryo colored by its group's position on the grade ramp."""
    level = np.full(len(values), -1)
    for i, (_, members) in enumerate(groups):
        level[values.isin(members).to_numpy()] = i
    n = len(groups)
    cmap = ListedColormap(GRADE_CMAP(np.linspace(0.08, 0.85, n)))
    norm = BoundaryNorm(np.arange(-0.5, n), n)

    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    ungraded = level < 0
    ax.scatter(coords[ungraded, 0], coords[ungraded, 1], s=8, color=BACKGROUND,
               linewidths=0, zorder=1, label=f"Not graded (n = {ungraded.sum()})")
    # Random draw order, so no grade is systematically painted over the others.
    graded = np.random.default_rng(0).permutation(np.flatnonzero(~ungraded))
    sc = ax.scatter(coords[graded, 0], coords[graded, 1], c=level[graded], cmap=cmap,
                    norm=norm, s=10, linewidths=0, alpha=0.85, zorder=2)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02, ticks=np.arange(n))
    cbar.ax.set_yticklabels([f"{name} (n = {(level == i).sum()})"
                             for i, (name, _) in enumerate(groups)])
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    cbar.outline.set_visible(False)
    if ungraded.any():
        ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=TEXT_MUTED)
    style_axes(ax, explained, show_x=True, show_y=True)
    ax.set_title(title, color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    log.info(f"Wrote {out_path}")


def plot_hour(coords, explained, hours: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.8))
    order = np.argsort(hours)   # later frames on top
    # A few far-off frames (late-graded embryos, D4/D7) would stretch the ramp
    # over the two main clusters; clip to the 2nd-98th percentile instead.
    vmin, vmax = np.percentile(hours, [2, 98])
    sc = ax.scatter(coords[order, 0], coords[order, 1], c=hours[order], cmap=HOUR_CMAP,
                    vmin=vmin, vmax=vmax, s=10, linewidths=0, alpha=0.9)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02, extend="both")
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    cbar.set_label("Frame time (hours post insemination)", color=TEXT_MUTED, fontsize=9)
    cbar.outline.set_visible(False)
    style_axes(ax, explained, show_x=True, show_y=True)
    ax.set_title(title, color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    log.info(f"Wrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings_dir", default=str(GRADE_DIR / "femi_embeddings"),
                        help="extract_embedding_*.py output dir ({dir}/{config}/embeddings.npy)")
    parser.add_argument("--config", default="C")
    parser.add_argument("--labels_csv", default=str(GRADE_DIR / "grade_labels.csv"))
    parser.add_argument("--output_dir", default=str(GRADE_DIR / "pca_plots"))
    args = parser.parse_args()

    config_dir = Path(args.embeddings_dir) / args.config
    emb = np.load(config_dir / "embeddings.npy")
    meta = pd.read_csv(config_dir / "index.csv")[["image"]].merge(
        pd.read_csv(args.labels_csv, dtype=str, keep_default_na=False),
        on="image", how="left", validate="one_to_one")
    if meta["embryo_id"].isna().any():
        raise SystemExit(f"ERROR: {config_dir} has images missing from {args.labels_csv}")

    coords, explained = pca_2d(emb)
    model = Path(args.embeddings_dir).name.replace("_embeddings", "").upper()
    model = {"FEMI": "FEMI", "DINO": "DINOv2"}.get(model, model)
    prefix = f"{model.lower()}_{args.config}_pca"
    where = f"{model}, pipeline {args.config}, frames at grade hour (n = {len(meta)})"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    plot_groups(coords, explained, meta["exp"], EXP_GROUPS,
                f"Blastocyst expansion grade\n{where}", out / f"{prefix}_by_expansion.png")
    plot_groups(coords, explained, meta["icm"], ICM_GROUPS,
                f"Inner cell mass grade\n{where}", out / f"{prefix}_by_icm.png")
    plot_groups(coords, explained, meta["te"], TE_GROUPS,
                f"Trophectoderm grade\n{where}", out / f"{prefix}_by_te.png")
    plot_groups(coords, explained, meta["image"].map(stage_from_image), STAGE_GROUPS,
                f"Development stage\n{where}", out / f"{prefix}_by_stage.png")
    plot_hour(coords, explained, meta["frame_hpi"].astype(float).to_numpy(),
              f"Frame time\n{where}", out / f"{prefix}_by_hour.png")
