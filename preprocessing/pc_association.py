"""
pc_association.py
-----------------
Which principal components of a pipeline's embeddings track hour, stage,
expansion, ICM and TE grade? Spearman correlation between each of the first
--n_pcs PC scores and each variable, for the labeled embryos at grade-hour.

ICM/TE quality drifts with development, so a PC that tracks expansion also
correlates with ICM/TE. Two adjustments isolate quality from development:
    partial          rank-based partial Spearman, controlling for expansion and hour
    within exp {N}   plain Spearman inside one expansion grade (--within_expansion)

PCA is fit twice (--fit_sets):
    all          every frame; top PCs are expected to be mostly development
    blastocyst   only embryos with ICM/TE grades, so morula/cavitation
                 variance doesn't take up the top PCs

Variables are coded by their position in plot_grade_pca.py's group lists:
    hour        frame_hpi
    stage       M < SB < B < EB < HB (cleavage-stage frames dropped)
    expansion   MOR/CAV < 1 < 1-2 < 2 < 2-3 < 3 < 4-5 < 6
    ICM, TE     A < A- < B < B- < B-/C < C   (higher = worse)
A PC's sign is arbitrary, so only |rho| and which variables share a PC carry
meaning - not the sign or the PC number across models.

Run from preprocessing/ after extract_embedding_FEMI.py / _DINO.py:
    python pc_association.py
    python pc_association.py --embeddings_dir segmenter_grade_output/dino_embeddings
    python pc_association.py --fit_sets blastocyst --n_pcs 30

Outputs in {output_dir} (default segmenter_grade_output/pc_association):
    {model}_{config}_pc_association.csv      one row per fit set x PC x variable x adjustment
    {model}_{config}_variable_correlation.csv/.png   Spearman between the variables
    {model}_{config}_{fit}_pc_heatmap.png    rho per PC (columns) and variable (rows)
    {model}_{config}_{fit}_{icm,te}_pc{a}_pc{b}.png  the two PCs with the strongest
                                             partial rho, colored by grade
"""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy import stats

from plot_grade_pca import (BACKGROUND, EXP_GROUPS, ICM_GROUPS, STAGE_GROUPS, TE_GROUPS, TEXT,
                            TEXT_MUTED, GRADE_DIR, finish, load_grade_data, plot_groups,
                            stage_from_image)

log = logging.getLogger(__name__)

# Diverging blue <-> red with a neutral gray midpoint (rho = 0).
RHO_CMAP = LinearSegmentedColormap.from_list(
    "rho", ["#0d366b", "#2a78d6", "#f0efec", "#e34948", "#8f1f1e"])

VARIABLES = [   # (column, row label)
    ("hour", "Hour"),
    ("stage", "Stage (M→HB)"),
    ("exp", "Expansion (MOR→6)"),
    ("icm", "ICM (A→C)"),
    ("te", "TE (A→C)"),
]
QUALITY = [("icm", "ICM"), ("te", "TE")]
COVARIATES = ["exp", "hour"]


# ── Variables ─────────────────────────────────────────────────────────────

def group_rank(values: pd.Series, groups) -> pd.Series:
    """Position of each value's group in `groups`; NaN when it is in none."""
    rank = pd.Series(np.nan, index=values.index)
    for i, (_, members) in enumerate(groups):
        rank[values.isin(members)] = i
    return rank


def encode_variables(meta: pd.DataFrame) -> pd.DataFrame:
    stage = meta["image"].map(stage_from_image)
    return pd.DataFrame({
        "hour": meta["frame_hpi"].astype(float),
        "stage": group_rank(stage, STAGE_GROUPS[1:]),   # cleavage frames -> NaN
        "exp": group_rank(meta["exp"], EXP_GROUPS),
        "icm": group_rank(meta["icm"], ICM_GROUPS),
        "te": group_rank(meta["te"], TE_GROUPS),
    })


# ── Statistics ────────────────────────────────────────────────────────────

def pca(emb: np.ndarray, n_pcs: int) -> tuple[np.ndarray, np.ndarray]:
    centered = emb - emb.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:n_pcs].T, (s[:n_pcs] ** 2) / np.sum(s ** 2)


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    ok = ~(np.isnan(x) | np.isnan(y))
    rho, p = stats.spearmanr(x[ok], y[ok])
    return float(rho), float(p), int(ok.sum())


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray) -> tuple[float, float, int]:
    """Spearman of x and y with the covariates' ranks regressed out of both
    ranks (Pearson of the residuals; t-test with n - 2 - k df)."""
    ok = ~(np.isnan(x) | np.isnan(y) | np.isnan(covariates).any(axis=1))
    rx, ry = stats.rankdata(x[ok]), stats.rankdata(y[ok])
    design = np.column_stack([np.ones(ok.sum())] +
                             [stats.rankdata(c) for c in covariates[ok].T])
    res_x = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    res_y = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    rho = float(np.corrcoef(res_x, res_y)[0, 1])
    df = ok.sum() - 2 - covariates.shape[1]
    t = rho * np.sqrt(df / max(1e-12, 1 - rho ** 2))
    return rho, float(2 * stats.t.sf(abs(t), df)), int(ok.sum())


def associate(scores: np.ndarray, explained: np.ndarray, var: pd.DataFrame, meta: pd.DataFrame,
              fit_set: str, within_expansion: list[str]) -> list[dict]:
    """Every (PC, variable, adjustment) test for one PCA fit."""
    rows = []
    covariates = var[COVARIATES].to_numpy()

    def add(pc, variable, adjustment, result):
        rho, p, n = result
        rows.append({"fit_set": fit_set, "pc": pc + 1,
                     "pc_variance": round(float(explained[pc]), 5),
                     "variable": variable, "adjustment": adjustment,
                     "n": n, "rho": rho, "p": p})

    for pc in range(scores.shape[1]):
        x = scores[:, pc]
        for col, _ in VARIABLES:
            add(pc, col, "raw", spearman(x, var[col].to_numpy()))
        for col, _ in QUALITY:
            add(pc, col, "partial", partial_spearman(x, var[col].to_numpy(), covariates))
            for exp in within_expansion:
                in_exp = (meta["exp"] == exp).to_numpy()
                add(pc, col, f"within exp {exp}", spearman(x[in_exp], var[col].to_numpy()[in_exp]))
    return rows


FIT_SETS = ("all", "blastocyst")


def run_association(emb: np.ndarray, var: pd.DataFrame, meta: pd.DataFrame, fit_sets: list[str],
                    n_pcs: int, within_expansion: list[str]) -> tuple[pd.DataFrame, dict]:
    """PCA per fit set and every test. Returns the results (q = Benjamini-
    Hochberg over all of them) and {fit: (row mask, PC scores, explained)}."""
    graded = (var["icm"].notna() & var["te"].notna()).to_numpy()
    fit_masks = {"all": np.ones(len(meta), dtype=bool), "blastocyst": graded}
    for fit in fit_sets:
        if fit not in fit_masks:
            raise SystemExit(f"ERROR: unknown fit set {fit!r} (choose from {list(fit_masks)})")

    fits, results = {}, []
    for fit in fit_sets:
        mask = fit_masks[fit]
        scores, explained = pca(emb[mask], n_pcs)
        fits[fit] = (mask, scores, explained)
        results += associate(scores, explained, var[mask].reset_index(drop=True),
                             meta[mask].reset_index(drop=True), fit, within_expansion)
        log.info(f"[{fit}] PCA on {mask.sum()} embryos: PC1-{n_pcs} explain "
                 f"{explained.sum():.0%} of variance")

    results = pd.DataFrame(results)
    results["q"] = stats.false_discovery_control(results["p"].to_numpy())
    return results, fits


def top_partial_pcs(results: pd.DataFrame, fit: str, variable: str, n: int = 2) -> list[int]:
    """The n PCs with the strongest development-adjusted |rho| for a quality grade."""
    partial = results[(results["fit_set"] == fit) & (results["variable"] == variable)
                      & (results["adjustment"] == "partial")]
    return sorted(partial.loc[partial["rho"].abs().nlargest(n).index, "pc"].to_list())


# ── Plots ─────────────────────────────────────────────────────────────────

def heatmap_rows(within_expansion: list[str]) -> list[tuple[str, str, str]]:
    """(variable, adjustment, row label), top to bottom."""
    rows = [(col, "raw", label) for col, label in VARIABLES]
    rows += [(col, "partial", f"{name} | expansion + hour") for col, name in QUALITY]
    for exp in within_expansion:
        rows += [(col, f"within exp {exp}", f"{name} within exp {exp}") for col, name in QUALITY]
    return rows


def plot_heatmap(results: pd.DataFrame, rows, min_rho: float, title: str,
                 out_path: Path | None = None):
    """rho per PC, with % variance explained above. Outlined cells pass both
    q < 0.05 and |rho| >= min_rho; with n in the thousands, q alone is
    reached by rho values too small to matter."""
    n_pcs = results["pc"].max()
    rho = np.full((len(rows), n_pcs), np.nan)
    strong = np.zeros_like(rho, dtype=bool)
    labels = []
    for r, (variable, adjustment, label) in enumerate(rows):
        sel = results[(results["variable"] == variable) & (results["adjustment"] == adjustment)]
        rho[r, sel["pc"] - 1] = sel["rho"]
        strong[r, sel["pc"] - 1] = (sel["q"] < 0.05) & (sel["rho"].abs() >= min_rho)
        labels.append(f"{label}  (n = {sel['n'].max()})")
    variance = results.groupby("pc")["pc_variance"].first().to_numpy()

    fig, (ax_var, ax) = plt.subplots(
        2, 1, figsize=(1.1 + 0.55 * n_pcs, 1.9 + 0.42 * len(rows)), sharex=True,
        gridspec_kw={"height_ratios": [1.1, 0.42 * len(rows)], "hspace": 0.05})

    ax_var.bar(np.arange(n_pcs), variance * 100, width=0.7, color="#86b6ef")
    for i, v in enumerate(variance):
        ax_var.text(i, v * 100, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=TEXT_MUTED)
    ax_var.set_ylabel("% variance", color=TEXT_MUTED, fontsize=8)
    ax_var.set_ylim(0, variance.max() * 125)
    ax_var.tick_params(colors=TEXT_MUTED, labelsize=7, bottom=False)
    for side in ("top", "right"):
        ax_var.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_var.spines[side].set_color(BACKGROUND)
    ax_var.set_title(title, color=TEXT, fontsize=11)

    im = ax.imshow(rho, cmap=RHO_CMAP, vmin=-1, vmax=1, aspect="auto")
    for r in range(rho.shape[0]):
        for c in range(rho.shape[1]):
            v = rho[r, c]
            ax.text(c, r, f"{v:.2f}".replace("0.", ".").replace("-.", "−."),
                    ha="center", va="center", fontsize=7,
                    color="white" if abs(v) >= 0.55 else (TEXT if strong[r, c] else TEXT_MUTED),
                    fontweight="bold" if strong[r, c] else "normal")
            if strong[r, c]:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                       edgecolor=TEXT, linewidth=1.2))
    # Separate the raw rows from the quality-adjusted rows.
    n_raw = sum(1 for _, adjustment, _ in rows if adjustment == "raw")
    ax.axhline(n_raw - 0.5, color="white", linewidth=3)
    ax.set_xticks(range(n_pcs))
    ax.set_xticklabels([f"PC{i + 1}" for i in range(n_pcs)], fontsize=7, rotation=90)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=[ax_var, ax], fraction=0.025, pad=0.01)
    cbar.set_label("Spearman ρ", color=TEXT_MUTED, fontsize=8)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=7)
    cbar.outline.set_visible(False)
    fig.text(0.01, 0.005, f"Outlined: q < 0.05 (Benjamini-Hochberg) and |ρ| ≥ {min_rho}. "
             "PC signs are arbitrary.", fontsize=7, color=TEXT_MUTED)
    return finish(fig, out_path, dpi=150, facecolor="white", bbox_inches="tight")


def variable_correlation(var: pd.DataFrame) -> pd.DataFrame:
    """Spearman between the variables (pairwise complete), with row labels."""
    labels = [label for _, label in VARIABLES]
    corr = var[[col for col, _ in VARIABLES]].corr(method="spearman")
    return corr.set_axis(labels, axis=0).set_axis(labels, axis=1)


def plot_variable_correlation(var: pd.DataFrame, title: str, out_path: Path | None = None):
    corr = variable_correlation(var)
    labels = list(corr.index)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(corr.to_numpy(), cmap=RHO_CMAP, vmin=-1, vmax=1)
    for r in range(len(labels)):
        for c in range(len(labels)):
            v = corr.iat[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) >= 0.55 else TEXT)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Spearman ρ (pairwise complete)", color=TEXT_MUTED, fontsize=8)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=7)
    cbar.outline.set_visible(False)
    ax.set_title(title, color=TEXT, fontsize=11)
    fig.tight_layout()
    return finish(fig, out_path, dpi=150, facecolor="white")


def plot_quality_pcs(scores: np.ndarray, explained: np.ndarray, meta_fit: pd.DataFrame, col: str,
                     pcs: tuple[int, int], title: str, out_path: Path | None = None):
    """Any two PCs (1-based) of one fit, colored by ICM or TE grade."""
    a, b = pcs
    axis_labels = tuple(f"PC{pc} ({explained[pc - 1]:.0%} of variance)" for pc in (a, b))
    return plot_groups(scores[:, [a - 1, b - 1]], axis_labels, meta_fit[col],
                       ICM_GROUPS if col == "icm" else TE_GROUPS, title, out_path)


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings_dir", default=str(GRADE_DIR / "femi_embeddings"),
                        help="extract_embedding_*.py output dir ({dir}/{config}/embeddings.npy)")
    parser.add_argument("--config", default="C")
    parser.add_argument("--labels_csv", default=str(GRADE_DIR / "grade_labels.csv"))
    parser.add_argument("--output_dir", default=str(GRADE_DIR / "pc_association"))
    parser.add_argument("--n_pcs", type=int, default=20)
    parser.add_argument("--fit_sets", default="all,blastocyst",
                        help="Comma-separated PCA fits: all (every frame) and/or "
                             "blastocyst (only embryos with ICM/TE grades)")
    parser.add_argument("--within_expansion", default="3,6",
                        help="Comma-separated expansion values (as in 'exp') to test ICM/TE "
                             "within. Pass '' to skip.")
    parser.add_argument("--min_rho", type=float, default=0.1,
                        help="|rho| a cell needs (with q < 0.05) to be outlined in the heatmap")
    args = parser.parse_args()

    emb, meta, model = load_grade_data(args.embeddings_dir, args.config, args.labels_csv)
    prefix = f"{model.lower()}_{args.config}"
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    var = encode_variables(meta)
    within_expansion = [e for e in args.within_expansion.split(",") if e]
    fit_sets = [f.strip() for f in args.fit_sets.split(",") if f.strip()]

    plot_variable_correlation(
        var, f"How the variables relate\n{model}, pipeline {args.config}, n = {len(meta)} embryos",
        out / f"{prefix}_variable_correlation.png")
    variable_correlation(var).round(3).to_csv(out / f"{prefix}_variable_correlation.csv")

    results, fits = run_association(emb, var, meta, fit_sets, args.n_pcs, within_expansion)
    results.insert(0, "model", model)
    results.insert(1, "config", args.config)
    results.round({"rho": 4}).to_csv(out / f"{prefix}_pc_association.csv", index=False)
    log.info(f"Wrote {out / f'{prefix}_pc_association.csv'} ({len(results)} tests, "
             "q = Benjamini-Hochberg over all of them)")

    rows = heatmap_rows(within_expansion)
    for fit, (mask, scores, explained) in fits.items():
        where = f"{model}, pipeline {args.config}, PCA fit on {fit} (n = {mask.sum()})"
        sel = results[results["fit_set"] == fit]
        plot_heatmap(sel, rows, args.min_rho, f"Spearman ρ between PC scores and labels\n{where}",
                     out / f"{prefix}_{fit}_pc_heatmap.png")