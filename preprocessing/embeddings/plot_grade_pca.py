"""
2D PCA and UMAP of a pipeline's embeddings for the WCM 2019 grade-hour embryos,
colored by expansion, ICM, TE, stage (PCA only), frame time, and ICM / TE within
one expansion grade. Ungraded embryos are gray.

PCA is linear, so distances and explained variance mean something. UMAP keeps
nearest neighbors together but not cluster sizes or gaps, and its layout shifts
with --umap_n_neighbors / --umap_min_dist.

Writes {model}_{config}_{pca,umap}_by_*.png to {output_dir}.

Run from preprocessing/ after embeddings.extract_embedding:
    python -m embeddings.plot_grade_pca
    python -m embeddings.plot_grade_pca --embeddings_dir outputs/wcm2019_grade/dino_embeddings
    python -m embeddings.plot_grade_pca --skip_umap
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

from config import WCM_GRADE_DIR
from plot_style import BLUE_RAMP, DIMMED, INK, INK_MUTED

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

HOUR_CMAP = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)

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


def style_projection_axes(ax, axis_labels: tuple[str, str], show_x: bool, show_y: bool) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(DIMMED)
    if show_x:
        ax.set_xlabel(axis_labels[0], color=INK_MUTED, fontsize=9)
    if show_y:
        ax.set_ylabel(axis_labels[1], color=INK_MUTED, fontsize=9)


def _scatter_graded(ax, fig, coords, level: np.ndarray, groups, ungraded_label: str) -> None:
    """Scatter `coords` colored by `level` (an index into `groups`; -1 = gray,
    drawn behind everything else), with a discrete colorbar listing each
    group's name and count."""
    n = len(groups)
    cmap = ListedColormap(GRADE_CMAP(np.linspace(0.08, 0.85, n)))
    norm = BoundaryNorm(np.arange(-0.5, n), n)

    ungraded = level < 0
    ax.scatter(coords[ungraded, 0], coords[ungraded, 1], s=8, color=DIMMED,
               linewidths=0, zorder=1, label=f"{ungraded_label} (n = {ungraded.sum()})")
    # Random draw order, so no grade is systematically painted over the others.
    graded = np.random.default_rng(0).permutation(np.flatnonzero(~ungraded))
    sc = ax.scatter(coords[graded, 0], coords[graded, 1], c=level[graded], cmap=cmap,
                    norm=norm, s=10, linewidths=0, alpha=0.85, zorder=2)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02, ticks=np.arange(n))
    cbar.ax.set_yticklabels([f"{name} (n = {(level == i).sum()})"
                             for i, (name, _) in enumerate(groups)])
    cbar.ax.tick_params(colors=INK_MUTED, labelsize=8)
    cbar.outline.set_visible(False)
    if ungraded.any():
        ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=INK_MUTED)


def plot_groups(coords, axis_labels, values: pd.Series, groups, title: str,
                out_path: Path | None = None):
    """Every embryo colored by its group's position on the grade ramp."""
    level = np.full(len(values), -1)
    for i, (_, members) in enumerate(groups):
        level[values.isin(members).to_numpy()] = i
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    _scatter_graded(ax, fig, coords, level, groups, "Not graded")
    style_projection_axes(ax, axis_labels, show_x=True, show_y=True)
    ax.set_title(title, color=INK, fontsize=12)
    fig.tight_layout()
    return finish(fig, out_path, dpi=150, facecolor="white")


def plot_quality_within_expansion(coords, axis_labels, exp_values: pd.Series, icm_values: pd.Series,
                                   te_values: pd.Series, exp_filter: str, where: str,
                                   out_path: Path | None = None):
    """ICM and TE grade, colored only for embryos at expansion == exp_filter
    (everything else gray), to see whether quality separates within one stage.
    One panel per grade rather than a combined scale: ICM and TE are independent
    Gardner axes, and the grading defines no way to weigh one against the other."""
    in_exp = (exp_values == exp_filter).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, values, groups, label in ((axes[0], icm_values, ICM_GROUPS, "ICM"),
                                      (axes[1], te_values, TE_GROUPS, "TE")):
        level = np.full(len(values), -1)
        for i, (_, members) in enumerate(groups):
            level[values.isin(members).to_numpy() & in_exp] = i
        _scatter_graded(ax, fig, coords, level, groups, f"Expansion != {exp_filter} / ungraded")
        style_projection_axes(ax, axis_labels, show_x=True, show_y=(ax is axes[0]))
        ax.set_title(f"{label} grade", color=INK, fontsize=11)
    fig.suptitle(f"Quality (ICM / TE) within expansion {exp_filter}\n{where}",
                color=INK, fontsize=12, y=1.02)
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
    cbar.ax.tick_params(colors=INK_MUTED, labelsize=8)
    cbar.set_label("Frame time (hours post insemination)", color=INK_MUTED, fontsize=9)
    cbar.outline.set_visible(False)
    style_projection_axes(ax, axis_labels, show_x=True, show_y=True)
    ax.set_title(title, color=INK, fontsize=12)
    fig.tight_layout()
    return finish(fig, out_path, dpi=150, facecolor="white")


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings_dir", default=str(WCM_GRADE_DIR / "femi_embeddings"),
                        help="extract_embedding output dir ({dir}/{config}/embeddings.npy)")
    parser.add_argument("--config", default="C")
    parser.add_argument("--labels_csv", default=str(WCM_GRADE_DIR / "grade_labels.csv"))
    parser.add_argument("--output_dir", default=str(WCM_GRADE_DIR / "pca_plots"))
    parser.add_argument("--quality_within_expansion", default="3",
                        help="Comma-separated expansion value(s) (as in 'exp', e.g. 3,4-5) to "
                             "plot ICM/TE grade within, everything else gray. Pass '' to skip.")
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
