"""
plot_grade_pca.py
-----------------
2D PCA and UMAP of a pipeline's embeddings for the labeled embryos at grade-hour, by:
    - expansion grade
    - inner cell mass grade
    - trophectoderm grade
    - development stage (PCA only)
    - frame time
    - ICM / TE grade within one expansion grade

Ungraded embryos are gray.

PCA is linear: distances and explained variance are meaningful. UMAP keeps
each embryo's nearest neighbors together, so it shows local grouping more
clearly, but cluster sizes and the gaps between clusters are not meaningful,
and the layout shifts with --umap_n_neighbors / --umap_min_dist.

Run from preprocessing/ after extract_embedding_FEMI.py / _DINO.py:
    python plot_grade_pca.py
    python plot_grade_pca.py --embeddings_dir segmenter_grade_output/femi_embeddings --config C
    python plot_grade_pca.py --skip_umap

Outputs in {output_dir} (default segmenter_grade_output/pca_plots), for {proj} in pca, umap:
    {model}_{config}_{proj}_by_expansion.png, _by_icm.png, _by_te.png, _by_hour.png,
    _by_icm_te_within_exp{N}.png, and {model}_{config}_pca_by_stage.png
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

import matplotlib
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

# (label, values) in grade order. 
# Rare values share a group with their neighbors
EXP_GROUPS = [
    ("MOR / CAV", ["MOR", "CAVM", "CM", "CAV", "VAC"]),
    ("1", ["1"]), 
    ("1-2", ["1-2"]), 
    ("2", ["2"]), 
    ("2-3", ["2-3"]), 
    ("3", ["3"]),
    ("4-5", ["4", "5"]), 
    ("6", ["6"]),
]
ICM_GROUPS = [(v, [v]) for v in ["A", "A-", "B", "B-", "B-/C", "C"]]
TE_GROUPS = [(v, [v]) for v in ["A", "A-", "B", "B-", "B-/C"]] + [("C, C-/C", ["C", "C-/C"])]
# Cell counts (5-9+) are cleavage-stage frames.
STAGE_GROUPS = [
    ("Cleavage (5-9+ cells)", ["5", "6", "7", "8", "9+"]), 
    ("Morula (M)", ["M"]),
    ("Start blastocyst (SB)", 
    ["SB"]), ("Blastocyst (B)", ["B"]),
    ("Expanded (EB)", ["EB"]), 
    ("Hatching (HB)", ["HB"]),
]


def stage_from_image(image: str) -> str:
    return image.rsplit("_", 2)[1]


def load_grade_data(embeddings_dir, config: str, labels_csv) -> tuple[np.ndarray, pd.DataFrame, str]:
    """A pipeline's embeddings, its index merged with grade_labels.csv (same
    row order), and the model name (FEMI / DINOv2) from the folder name."""
    config_dir = Path(embeddings_dir) / config
    emb = np.load(config_dir / "embeddings.npy")
    meta = pd.read_csv(config_dir / "index.csv")[["image"]].merge(
        pd.read_csv(labels_csv, dtype=str, keep_default_na=False),
        on="image", how="left", validate="one_to_one")
    if meta["embryo_id"].isna().any():
        raise SystemExit(f"ERROR: {config_dir} has images missing from {labels_csv}")
    model = Path(embeddings_dir).name.replace("_embeddings", "").upper()
    model = {"FEMI": "FEMI", "DINO": "DINOv2"}.get(model, model)
    return emb, meta, model


def finish(fig, out_path: Path | None, **savefig_kwargs):
    """Save and close `fig` (the scripts), or return it to be displayed
    inline when there is no `out_path` (explore_plots.py)."""
    if out_path is None:
        return fig
    fig.savefig(out_path, **savefig_kwargs)
    plt.close(fig)
    log.info(f"Wrote {out_path}")


def pca_2d(emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = emb - emb.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T, (s[:2] ** 2) / np.sum(s ** 2)


def umap_2d(emb: np.ndarray, n_neighbors: int, min_dist: float) -> np.ndarray:
    import umap
    # A fixed random_state keeps the layout identical between runs (at the cost of
    # UMAP running single-threaded, which is fine for a few thousand embryos).
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric="cosine",
                        random_state=0, n_jobs=1)
    return reducer.fit_transform(emb)


def style_axes(ax, axis_labels: tuple[str, str], show_x: bool, show_y: bool) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(BACKGROUND)
    if show_x:
        ax.set_xlabel(axis_labels[0], color=TEXT_MUTED, fontsize=9)
    if show_y:
        ax.set_ylabel(axis_labels[1], color=TEXT_MUTED, fontsize=9)


def _scatter_graded(ax, fig, coords, level: np.ndarray, groups, ungraded_label: str) -> None:
    """Scatter `coords` colored by `level` (an index into `groups`; -1 = gray,
    drawn behind everything else), with a discrete colorbar listing each
    group's name and count. Shared by `plot_groups` (color by grade, every
    embryo eligible) and `plot_quality_within_expansion` (color by ICM/TE,
    only within one expansion - everything else is also `level = -1`)."""
    n = len(groups)
    cmap = ListedColormap(GRADE_CMAP(np.linspace(0.08, 0.85, n)))
    norm = BoundaryNorm(np.arange(-0.5, n), n)

    ungraded = level < 0
    ax.scatter(coords[ungraded, 0], coords[ungraded, 1], s=8, color=BACKGROUND,
               linewidths=0, zorder=1, label=f"{ungraded_label} (n = {ungraded.sum()})")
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


def plot_groups(coords, axis_labels, values: pd.Series, groups, title: str,
                out_path: Path | None = None):
    """Every embryo colored by its group's position on the grade ramp."""
    level = np.full(len(values), -1)
    for i, (_, members) in enumerate(groups):
        level[values.isin(members).to_numpy()] = i
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    _scatter_graded(ax, fig, coords, level, groups, "Not graded")
    style_axes(ax, axis_labels, show_x=True, show_y=True)
    ax.set_title(title, color=TEXT, fontsize=12)
    fig.tight_layout()
    return finish(fig, out_path, dpi=150, facecolor="white")


def plot_quality_within_expansion(coords, axis_labels, exp_values: pd.Series, icm_values: pd.Series,
                                   te_values: pd.Series, exp_filter: str, where: str,
                                   out_path: Path | None = None):
    """
    ICM and TE grade, colored ONLY for embryos at expansion == exp_filter;
    everything else (wrong expansion, or missing ICM/TE) is gray - isolates
    whether quality (not expansion stage) separates in embedding space.

    Two panels, one per grade axis, each with its own discrete colorbar -
    NOT one combined color scale. ICM and TE are independent axes in
    Gardner grading (a B embryo can have any TE and vice versa), so merging
    them into a single ordinal score would mean inventing a weighting
    (e.g. is B-/C better or worse than a plain C? how much does an ICM
    grade differ from a TE grade at the same letter?) that the grading
    system itself doesn't define. Two panels keep both axes exact and
    directly comparable to plot_groups' by_icm/by_te figures, just
    restricted to one expansion. If you still want a single combined
    scale after looking at these, the cheapest well-defined one is
    `ICM_GROUPS`/`TE_GROUPS` INDEX SUM (0 = best+best ... per-group length
    - 2 = worst+worst) plotted with a continuous colormap - ask and I'll
    add it as a third option.
    """
    in_exp = (exp_values == exp_filter).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, values, groups, label in ((axes[0], icm_values, ICM_GROUPS, "ICM"),
                                      (axes[1], te_values, TE_GROUPS, "TE")):
        level = np.full(len(values), -1)
        for i, (_, members) in enumerate(groups):
            level[values.isin(members).to_numpy() & in_exp] = i
        _scatter_graded(ax, fig, coords, level, groups, f"Expansion != {exp_filter} / ungraded")
        style_axes(ax, axis_labels, show_x=True, show_y=(ax is axes[0]))
        ax.set_title(f"{label} grade", color=TEXT, fontsize=11)
    fig.suptitle(f"Quality (ICM / TE) within expansion {exp_filter}\n{where}",
                color=TEXT, fontsize=12, y=1.02)
    fig.tight_layout()
    return finish(fig, out_path, dpi=150, facecolor="white", bbox_inches="tight")


def plot_hour(coords, axis_labels, hours: np.ndarray, title: str, out_path: Path | None = None):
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
    style_axes(ax, axis_labels, show_x=True, show_y=True)
    ax.set_title(title, color=TEXT, fontsize=12)
    fig.tight_layout()
    return finish(fig, out_path, dpi=150, facecolor="white")


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings_dir", default=str(GRADE_DIR / "femi_embeddings"),
                        help="extract_embedding_*.py output dir ({dir}/{config}/embeddings.npy)")
    parser.add_argument("--config", default="C")
    parser.add_argument("--labels_csv", default=str(GRADE_DIR / "grade_labels.csv"))
    parser.add_argument("--output_dir", default=str(GRADE_DIR / "pca_plots"))
    parser.add_argument("--quality_within_expansion", default="3",
                        help="Comma-separated expansion value(s) (as they appear in 'exp', "
                             "e.g. 3,4-5) to additionally plot ICM/TE grade for, with every "
                             "other embryo grayed out - see plot_quality_within_expansion(). "
                             "Pass '' to skip.")
    parser.add_argument("--skip_umap", action="store_true",
                        help="Only write the PCA plots (UMAP needs umap-learn).")
    parser.add_argument("--umap_n_neighbors", type=int, default=15,
                        help="UMAP neighborhood size: smaller = finer local clusters, "
                             "larger = more global structure.")
    parser.add_argument("--umap_min_dist", type=float, default=0.1,
                        help="UMAP minimum spacing between points in the layout: "
                             "smaller = tighter clumps.")
    args = parser.parse_args()

    emb, meta, model = load_grade_data(args.embeddings_dir, args.config, args.labels_csv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 2D projections: (file tag, title tag, coords, axis labels)
    pca_coords, explained = pca_2d(emb)
    projections = [("pca", "PCA", pca_coords,
                    tuple(f"PC{i + 1} ({v:.0%} of variance)" for i, v in enumerate(explained)))]
    if not args.skip_umap:
        log.info(f"Fitting UMAP (n_neighbors={args.umap_n_neighbors}, "
                 f"min_dist={args.umap_min_dist}, cosine) on {emb.shape}")
        projections.append((
            "umap", "UMAP", umap_2d(emb, args.umap_n_neighbors, args.umap_min_dist),
            (f"UMAP 1  (n_neighbors = {args.umap_n_neighbors}, min_dist = {args.umap_min_dist})",
             "UMAP 2")))

    # Plot different features
    for tag, method, coords, axis_labels in projections:
        prefix = f"{model.lower()}_{args.config}_{tag}"
        where = f"{model} {method}, pipeline {args.config}, frames at grade hour (n = {len(meta)})"

        plot_groups(coords, axis_labels, meta["exp"], EXP_GROUPS,
                    f"Blastocyst expansion grade\n{where}", out / f"{prefix}_by_expansion.png")
        plot_groups(coords, axis_labels, meta["icm"], ICM_GROUPS,
                    f"Inner cell mass grade\n{where}", out / f"{prefix}_by_icm.png")
        plot_groups(coords, axis_labels, meta["te"], TE_GROUPS,
                    f"Trophectoderm grade\n{where}", out / f"{prefix}_by_te.png")
        if tag == "pca":
            plot_groups(coords, axis_labels, meta["image"].map(stage_from_image), STAGE_GROUPS,
                        f"Development stage\n{where}", out / f"{prefix}_by_stage.png")
        plot_hour(coords, axis_labels, meta["frame_hpi"].astype(float).to_numpy(),
                  f"Frame time\n{where}", out / f"{prefix}_by_hour.png")

        for exp_filter in filter(None, args.quality_within_expansion.split(",")):
            plot_quality_within_expansion(
                coords, axis_labels, meta["exp"], meta["icm"], meta["te"], exp_filter, where,
                out / f"{prefix}_by_icm_te_within_exp{exp_filter.replace('/', '-')}.png")
