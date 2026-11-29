"""
neighbor_agreement.py
---------------------
Do embryos with the same grade sit closer together in FEMI's embedding space
when the crops come from one pipeline config rather than another?

For every graded blastocyst and config, finds its k nearest neighbors (cosine
similarity of the z-scored FEMI patch-mean embeddings, as fed to the grade
probe) among the other embryos, and records the share of neighbors with the
same expansion, ICM and TE grade (exact Gardner category). Neighbors from the
same patient are excluded (Scope2022; WCM 2019 has no patient column, so only
the same embryo is excluded - one frame per embryo).

The images are the same in every config, so configs are compared per image:
difference in agreement (C - A, C - B, ...), its mean with a 95% bootstrap CI
resampling patients (Scope2022) or embryos (WCM 2019), and the share of images
where the first config agrees more / less / the same.

Run from preprocessing/ with the FEMI environment, after the probe has cached
the embeddings (grading.train_grade_probe_FEMI):
    python -m embeddings.neighbor_agreement
    python -m embeddings.neighbor_agreement --k 10,50 --pairs C-A,C-B,B-A

Outputs in {output_dir} (default outputs/neighbor_agreement):
    per_image_agreement.csv     dataset, image, embryo, group, config, label, k, agreement
    agreement_by_config.csv     mean agreement per dataset, label, k and config, with the
                                agreement expected from random neighbors
    paired_differences.csv      per dataset, label, k and config pair: mean difference,
                                95% CI, % of images higher / lower / tied
    neighbor_agreement_{dataset}_k{k}.png   histogram of the per-image difference,
                                            one panel per pair (rows) and label (columns)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUTPUTS_DIR, SCOPE_ANNOTATION_FILE, SCOPE_GRADE_DIR, WCM_GRADE_DIR
from embeddings.extract_embedding import load_config_embeddings
from plot_style import INK, INK_MUTED, SURFACE, config_color, style_axes

DEFAULT_OUTPUT_DIR = OUTPUTS_DIR / "neighbor_agreement"
# dataset -> (grade folder, annotation file with a patient column or None)
DATASETS = {
    "scope2022": (SCOPE_GRADE_DIR, SCOPE_ANNOTATION_FILE),
    "wcm2019":   (WCM_GRADE_DIR, None),
}
PATIENT_COL, SCOPE_ID_COL = "Patient Id", "Subject No"
LABELS = {"exp": "Expansion", "icm": "ICM", "te": "TE"}
DATASET_NAMES = {"scope2022": "Scope2022", "wcm2019": "WCM 2019"}
TIE_COLOR = "#b4b3ae"

log = logging.getLogger(__name__)


# ── Data ──────────────────────────────────────────────────────────────────

def load_dataset(dataset: str, configs: list[str]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Graded blastocysts present in every config: labels and grouping (patient or
    embryo), and each config's embeddings in the same row order."""
    grade_dir, annotation_file = DATASETS[dataset]
    labels = pd.read_csv(grade_dir / "grade_labels.csv", dtype={"embryo_id": str})
    labels = labels[(labels[list(LABELS)] != "NA").all(axis=1) & labels[list(LABELS)].notna().all(axis=1)]

    emb = {c: load_config_embeddings(str(grade_dir / "femi_patchmean_embeddings"), c) for c in configs}
    images = set(labels["image"])
    for e in emb.values():
        images &= set(e.index.get_level_values("image"))
    rows = labels[labels["image"].isin(images)].sort_values("image").reset_index(drop=True)

    if annotation_file is not None:
        patients = pd.read_csv(annotation_file, usecols=[SCOPE_ID_COL, PATIENT_COL], dtype=str) \
            .drop_duplicates(SCOPE_ID_COL).set_index(SCOPE_ID_COL)[PATIENT_COL]
        rows["group"] = rows["embryo_id"].map(patients)
        if rows["group"].isna().any():
            raise SystemExit(f"ERROR: {rows['group'].isna().sum()} {dataset} embryos have no {PATIENT_COL}")
    else:
        rows["group"] = rows["embryo_id"]

    vectors = {}
    for c, e in emb.items():
        e = e.droplevel("dataset")
        vectors[c] = np.stack(e.loc[rows["image"]].to_numpy()).astype(np.float32)
    log.info(f"{dataset}: {len(rows)} graded blastocysts from {rows['group'].nunique()} "
             f"{'patients' if annotation_file is not None else 'embryos'}, configs {configs}")
    return rows, vectors


# ── Neighbors and agreement ───────────────────────────────────────────────

def nearest_neighbors(x: np.ndarray, groups: np.ndarray, k: int, chunk: int = 1024) -> np.ndarray:
    """(n, k) indices of each row's k most cosine-similar rows of z-scored x,
    excluding rows of the same group (patient / embryo)."""
    z = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    codes = pd.factorize(groups)[0]
    out = np.empty((len(z), k), dtype=np.int64)
    for start in range(0, len(z), chunk):
        sim = z[start:start + chunk] @ z.T
        sim[codes[start:start + chunk, None] == codes[None, :]] = -np.inf
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sim, top, axis=1), axis=1)
        out[start:start + chunk] = np.take_along_axis(top, order, axis=1)
    return out


def chance_agreement(labels: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per image: share of the other-group images with the same label, i.e. the
    agreement expected from random neighbors."""
    df = pd.DataFrame({"label": labels, "group": groups})
    same_label = df.groupby("label")["label"].transform("size")
    same_label_group = df.groupby(["label", "group"])["label"].transform("size")
    other = len(df) - df.groupby("group")["group"].transform("size")
    return ((same_label - same_label_group) / other).to_numpy()


def paired_bootstrap(diff: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """95% CI of mean(diff), resampling groups with replacement."""
    codes = pd.factorize(groups)[0]
    sums = np.bincount(codes, weights=diff)
    counts = np.bincount(codes)
    draws = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


# ── Plot ──────────────────────────────────────────────────────────────────

def plot_differences(paired_rows: pd.DataFrame, per_image: pd.DataFrame, dataset: str, k: int,
                     pairs: list[tuple[str, str]], configs: list[str], plt, out_path: Path) -> None:
    """Rows = config pairs, columns = labels: histogram of the per-image agreement
    difference; bars where the first config agrees more take its color."""
    step = 100 / k
    edges = np.arange(-100 - step / 2, 100 + step, step)
    fig, axes = plt.subplots(len(pairs), len(LABELS), figsize=(4.4 * len(LABELS), 3.3 * len(pairs)),
                             squeeze=False, sharex=True, facecolor=SURFACE)
    wide = per_image[per_image["k"] == k].pivot_table(index=["image", "label"], columns="config",
                                                     values="agreement")
    span = 0
    for row, (a, b) in enumerate(pairs):
        for col, label in enumerate(LABELS):
            ax = axes[row, col]
            style_axes(ax)
            d = 100 * (wide.xs(label, level="label")[a] - wide.xs(label, level="label")[b]).to_numpy()
            counts, _ = np.histogram(d, bins=edges)
            pct = 100 * counts / len(d)
            centers = (edges[:-1] + edges[1:]) / 2
            colors = np.where(centers > 0, config_color(a),
                              np.where(centers < 0, config_color(b), TIE_COLOR))
            ax.bar(centers, pct, width=step * 0.9, color=colors, edgecolor=SURFACE, lw=1)
            ax.axvline(0, color=INK, lw=1)
            span = max(span, np.percentile(np.abs(d), 99.9))
            r = paired_rows[(paired_rows["label"] == label) & (paired_rows["pair"] == f"{a}-{b}")].iloc[0]
            ax.set_title(f"{LABELS[label]}:  {a} − {b}\n"
                         f"mean {r['mean_diff_pp']:+.2f} pp  [95% CI {r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}]\n"
                         f"{a} higher {r['pct_first_higher']:.0f}% · {b} higher {r['pct_second_higher']:.0f}% · "
                         f"tied {r['pct_tied']:.0f}%",
                         fontsize=9.5, color=INK, loc="left")
            if col == 0:
                ax.set_ylabel("% of images", color=INK)
    lim = min(100, step * (np.ceil(span / step) + 1))
    for ax in axes.flat:
        ax.set_xlim(-lim, lim)
    fig.suptitle(f"Do same-grade embryos sit closer together with one pipeline's crops?\n"
                 f"{DATASET_NAMES[dataset]} · {len(wide.xs('exp', level='label'))} graded blastocysts · "
                 f"per-image difference in the share of k = {k} nearest neighbors with the same grade",
                 color=INK, x=0.02, ha="left", fontsize=11)
    fig.supxlabel(f"per-image difference in neighbor agreement (percentage points; k = {k}, so steps of {step:g})",
                  color=INK, fontsize=10, y=0.035)
    fig.text(0.02, 0.005, "Bar color: the pipeline whose crops gave more same-grade neighbors for that image "
             "(gray = tied). CI: bootstrap over "
             f"{'patients' if DATASETS[dataset][1] is not None else 'embryos'}; neighbors from the same "
             f"{'patient' if DATASETS[dataset][1] is not None else 'embryo'} excluded.",
             fontsize=8, color=INK_MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="scope2022,wcm2019")
    parser.add_argument("--configs", default="A,B,C")
    parser.add_argument("--pairs", default="C-A,C-B", help="Comma-separated first-second pairs")
    parser.add_argument("--k", default="10,50", help="Comma-separated neighbor counts")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = args.configs.split(",")
    pairs = [tuple(p.split("-")) for p in args.pairs.split(",")]
    ks = sorted(int(k) for k in args.k.split(","))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    per_image, by_config, paired = [], [], []
    for dataset in args.datasets.split(","):
        rows, vectors = load_dataset(dataset, configs)
        groups = rows["group"].to_numpy()
        neighbors = {c: nearest_neighbors(v, groups, max(ks)) for c, v in vectors.items()}
        for label in LABELS:
            y = rows[label].to_numpy()
            chance = chance_agreement(y, groups)
            for k in ks:
                agree = {c: (y[nb[:, :k]] == y[:, None]).mean(axis=1) for c, nb in neighbors.items()}
                for c in configs:
                    per_image.append(pd.DataFrame({"dataset": dataset, "image": rows["image"],
                                                   "embryo_id": rows["embryo_id"], "group": groups,
                                                   "config": c, "label": label, "k": k,
                                                   "agreement": agree[c]}))
                    by_config.append({"dataset": dataset, "label": label, "k": k, "config": c,
                                      "n_images": len(rows),
                                      "mean_agreement_pct": round(100 * agree[c].mean(), 2),
                                      "chance_pct": round(100 * chance.mean(), 2)})
                for a, b in pairs:
                    d = agree[a] - agree[b]
                    lo, hi = paired_bootstrap(d, groups, args.n_boot, args.seed)
                    paired.append({"dataset": dataset, "label": label, "k": k, "pair": f"{a}-{b}",
                                   "n_images": len(d), "mean_diff_pp": round(100 * d.mean(), 3),
                                   "ci_low_pp": round(100 * lo, 3), "ci_high_pp": round(100 * hi, 3),
                                   "pct_first_higher": round(100 * (d > 0).mean(), 1),
                                   "pct_second_higher": round(100 * (d < 0).mean(), 1),
                                   "pct_tied": round(100 * (d == 0).mean(), 1)})

    per_image = pd.concat(per_image, ignore_index=True)
    by_config, paired = pd.DataFrame(by_config), pd.DataFrame(paired)
    per_image.to_csv(out / "per_image_agreement.csv", index=False)
    by_config.to_csv(out / "agreement_by_config.csv", index=False)
    paired.to_csv(out / "paired_differences.csv", index=False)
    for dataset in paired["dataset"].unique():
        for k in ks:
            plot_differences(paired[(paired["dataset"] == dataset) & (paired["k"] == k)],
                             per_image[per_image["dataset"] == dataset], dataset, k, pairs, configs, plt,
                             out / f"neighbor_agreement_{dataset}_k{k}.png")
    log.info(f"Written to {out}:\n{paired.to_string(index=False)}")
