"""
flawed_crop_subset.py
---------------------
Does pipeline C grade better on the frames where pipeline A's crop is flawed?

Subsets, fixed before looking at the results:
    A flagged      A's crop has a full-image fallback, a likely visible distortion or a
                   possible background false positive (eval_segmenter.py crop manifest)
    disagreement   A vs C crop box IoU < 0.71, or A vs C cosine similarity of the FEMI
                   patch-mean embeddings in the dataset's lowest 5%
    primary        A flagged AND disagreement
    C flagged      the same flags on C's crop (C's own problems)
    C alone        C's box differs from both others (B vs C and A vs C IoU < 0.71) while
                   A and B agree (IoU >= 0.71) - where C, not A, is the odd one out
Plus every frame, split by expansion grade (early 1 / 1-2, mid 2 / 2-3, full 3,
hatching 4-6), to test whether C helps on large, hatching embryos.

For the FEMI probe and ResNet-18 (each trained on its config's own crops; the
original FEMI models favor A by construction and are left out), compares accuracy
of C and A on the same frames: C - A with a 95% bootstrap CI resampling patients
(Scope2022) or embryos (WCM 2019, no patient column), and McNemar's exact p.

Also writes a blinded visual audit of the primary subset (plus controls and C's
flagged frames): a self-contained HTML page showing each frame with two boxes and
the two crops in random order, to rate "1 better / 2 better / both fine / both bad".
The key that unblinds it is a separate CSV; score the exported ratings with
--score_audit.

Run from preprocessing/ with the FEMI environment:
    python -m grading.flawed_crop_subset
    python -m grading.flawed_crop_subset --plot_only
    python -m grading.flawed_crop_subset --score_audit outputs/flawed_crops/audit/audit_ratings_*.csv

Outputs in {output_dir} (default outputs/flawed_crops):
    frames.csv                  per frame: flags per config, box IoUs, embedding cosine,
                                expansion group, subset membership
    flaw_rates.csv              % of frames flagged per config and in each subset
    accuracy_by_subset.csv      per dataset, model, grade, config pair (C-A) and subset: n, accuracy of both, first - second with 95% CI,
                                only-first-wrong / only-second-wrong, McNemar p
    accuracy_by_subset_{dataset}.png   accuracy of A and C on all frames vs. A flagged,
                                crops differ and primary (rows = models, columns = grades)
    audit/audit.html            blinded audit page (open in a browser; Export CSV when done)
    audit/audit_key.csv         which side is A / C - do not open before rating
    audit/rater_key.csv         after --score_audit: private map of ratings file -> rater number
                                (the only link to names; do not share)
    audit/audit_unblinded.csv   after --score_audit: each rater x frame with its verdict (A / C better)
    audit/audit_results.csv     after --score_audit: verdict counts and sign tests per rater and
                                audit set, frame-level test over all raters
    audit/audit_agreement.{csv,png}  after --score_audit: pairwise agreement and Cohen's kappa
    audit/audit_verdicts_by_rater.png  each rater's verdicts per audit set
    audit/audit_frames_by_rater.png    every frame x rater, sorted by net preference
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import binomtest

from config import OUTPUTS_DIR, SCOPE_ANNOTATION_FILE, SCOPE_GRADE_DIR, WCM_GRADE_DIR
from embeddings.extract_embedding import load_config_embeddings
from embeddings.neighbor_agreement import paired_bootstrap
from grading.infer_grade_FEMI import MODEL_TITLES, wilson_ci
from plot_style import CONFIG_COLORS, GRID, INK, INK_MUTED, SURFACE, style_axes

DEFAULT_OUTPUT_DIR = OUTPUTS_DIR / "flawed_crops"
DATASETS = {"scope2022": SCOPE_GRADE_DIR, "wcm2019": WCM_GRADE_DIR}
DATASET_NAMES = {"scope2022": "Scope2022", "wcm2019": "WCM 2019"}
MODELS = {"probe": ("FEMI probe", OUTPUTS_DIR / "grade_probe"),
          "resnet": ("ResNet-18", OUTPUTS_DIR / "grade_resnet")}
GRADES = ("icm", "te", "bs")
FLAGS = ("full_image_fallback_triggered", "likely_visible_distortion", "possible_background_false_positive")
IOU_CUT, COSINE_QUANTILE = 0.71, 0.05
EXPANSION_GROUPS = {"1": "early (1, 1-2)", "1-2": "early (1, 1-2)", "2": "mid (2, 2-3)",
                    "2-3": "mid (2, 2-3)", "3": "full (3)", "4": "hatching (4-6)",
                    "5": "hatching (4-6)", "6": "hatching (4-6)"}
SUBSETS = ["all", "A flagged", "disagreement", "primary", "C flagged", "C alone"] + \
    [f"exp: {g}" for g in dict.fromkeys(EXPANSION_GROUPS.values())]
# (first, second): accuracy of first - second.
PAIRS = [("C", "A")]
BOX_COLORS = ("#e87ba4", "#eda100")   # audit boxes 1 and 2: not the pipeline colors, so nothing unblinds
AUDIT_N, AUDIT_CONTROLS, AUDIT_C_FLAGGED = 100, 20, 10

log = logging.getLogger(__name__)


# ── Frames ────────────────────────────────────────────────────────────────

def box_iou(a: str, b: str) -> float:
    a, b = np.array(a.split(), float), np.array(b.split(), float)
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def load_frames(dataset: str) -> pd.DataFrame:
    """One row per frame: flags and box per config, box IoUs, A vs C embedding
    cosine, expansion group, patient / embryo group and subset membership."""
    grade_dir = DATASETS[dataset]
    man = pd.read_csv(grade_dir / "crop_manifest.csv")
    frames = man.pivot_table(index=["dataset", "image"], columns="config",
                             values=["bbox_xyxy", *FLAGS], aggfunc="first")
    frames.columns = [f"{v}_{c}" for v, c in frames.columns]
    frames = frames.reset_index()
    for c in "ABC":
        frames[f"flagged_{c}"] = frames[[f"{f}_{c}" for f in FLAGS]].astype(bool).any(axis=1)
    for a, b in (("A", "C"), ("A", "B"), ("B", "C")):
        frames[f"iou_{a}{b}"] = [box_iou(x, y) for x, y in zip(frames[f"bbox_xyxy_{a}"], frames[f"bbox_xyxy_{b}"])]

    emb = {c: load_config_embeddings(str(grade_dir / "femi_patchmean_embeddings"), c) for c in "AC"}
    keys = pd.MultiIndex.from_frame(frames[["dataset", "image"]])
    a, c = (np.stack(emb[x].loc[keys].to_numpy()) for x in "AC")
    frames["cosine_AC"] = (a * c).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(c, axis=1))

    labels = pd.read_csv(grade_dir / "grade_labels.csv", dtype={"embryo_id": str})
    frames = frames.merge(labels[["image", "embryo_id", "exp"]], on="image", how="left")
    frames["exp_group"] = frames["exp"].astype(str).map(EXPANSION_GROUPS)
    if dataset == "scope2022":
        patients = pd.read_csv(SCOPE_ANNOTATION_FILE, usecols=["Subject No", "Patient Id"], dtype=str) \
            .drop_duplicates("Subject No").set_index("Subject No")["Patient Id"]
        frames["group"] = frames["embryo_id"].map(patients)
    else:
        frames["group"] = frames["embryo_id"]

    cosine_cut = frames["cosine_AC"].quantile(COSINE_QUANTILE)
    frames["disagreement"] = (frames["iou_AC"] < IOU_CUT) | (frames["cosine_AC"] <= cosine_cut)
    frames["primary"] = frames["flagged_A"] & frames["disagreement"]
    frames["c_alone"] = (frames["iou_BC"] < IOU_CUT) & (frames["iou_AC"] < IOU_CUT) & (frames["iou_AB"] >= IOU_CUT)
    log.info(f"{dataset}: {len(frames)} frames; A vs C cosine 5% cut {cosine_cut:.4f}; "
             f"primary subset {frames['primary'].sum()}")
    return frames


def subset_mask(frames: pd.DataFrame, subset: str) -> pd.Series:
    if subset.startswith("exp: "):
        return frames["exp_group"] == subset.removeprefix("exp: ")
    return {"all": pd.Series(True, index=frames.index), "A flagged": frames["flagged_A"],
            "disagreement": frames["disagreement"], "primary": frames["primary"],
            "C flagged": frames["flagged_C"], "C alone": frames["c_alone"]}[subset]


def flaw_rates(frames: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = [{"dataset": dataset, "what": f"{c} flagged (any)", "pct": 100 * frames[f"flagged_{c}"].mean()}
            for c in "ABC"]
    rows += [{"dataset": dataset, "what": f"{c} {f}", "pct": 100 * frames[f"{f}_{c}"].astype(bool).mean()}
             for c in "ABC" for f in FLAGS]
    subsets = {"A vs C box IoU < 0.71": frames["iou_AC"] < IOU_CUT,
               "A vs C embedding cosine in lowest 5%": frames["cosine_AC"] <= frames["cosine_AC"].quantile(COSINE_QUANTILE),
               "disagreement (either)": frames["disagreement"],
               "primary (A flagged and disagreement)": frames["primary"],
               "C alone differs": frames["c_alone"]}
    rows += [{"dataset": dataset, "what": w, "pct": 100 * m.mean()} for w, m in subsets.items()]
    out = pd.DataFrame(rows)
    out["n"] = (out["pct"] * len(frames) / 100).round().astype(int)
    out["pct"] = out["pct"].round(2)
    return out


# ── Accuracy ──────────────────────────────────────────────────────────────

def compare_accuracy(frames: pd.DataFrame, dataset: str, n_boot: int, seed: int) -> pd.DataFrame:
    """Accuracy of each PAIRS (first, second) config pair on every subset; pairs
    whose configs a model's predictions lack are skipped."""
    rows = []
    for model, (_, folder) in MODELS.items():
        preds = pd.read_csv(folder / dataset / "predictions.csv").dropna(subset=["truth_poor"])
        for grade in GRADES:
            t = preds[preds["model"] == grade].merge(frames, on=["dataset", "image"])
            for first, second in PAIRS:
                if f"wrong_{first}" not in t or f"wrong_{second}" not in t:
                    continue
                for subset in SUBSETS:
                    s = t[subset_mask(t, subset)]
                    if len(s) == 0:
                        continue
                    d = (s[f"wrong_{second}"] - s[f"wrong_{first}"]).to_numpy()   # +1 where only first is right
                    only_second, only_first = int((d > 0).sum()), int((d < 0).sum())
                    lo, hi = paired_bootstrap(d, s["group"].to_numpy(), n_boot, seed) if len(s) > 1 else (np.nan, np.nan)
                    rows.append({"dataset": dataset, "model": model, "grade": grade, "pair": f"{first}-{second}",
                                 "subset": subset, "n": len(s),
                                 "acc_first": round(100 * (1 - s[f"wrong_{first}"].mean()), 2),
                                 "acc_second": round(100 * (1 - s[f"wrong_{second}"].mean()), 2),
                                 "diff": round(100 * d.mean(), 2),
                                 "ci_low": round(100 * lo, 2), "ci_high": round(100 * hi, 2),
                                 "only_second_wrong": only_second, "only_first_wrong": only_first,
                                 "mcnemar_p": round(binomtest(only_second, only_second + only_first).pvalue, 4)
                                 if only_second + only_first else np.nan})
    return pd.DataFrame(rows)


PLOT_SUBSETS = {"all": "All frames", "A flagged": "A's crop\nflagged", "disagreement": "A and C\ncrops differ",
                "primary": "Both\n(primary)"}


def plot_accuracy(acc: pd.DataFrame, dataset: str, plt, out_path: Path) -> None:
    """Accuracy of A and C on all frames and on the problem subsets: rows = models,
    columns = grades; each group shows both accuracies (95% Wilson CI) and the paired
    C - A difference (95% bootstrap CI) above them."""
    acc = acc[(acc["pair"] == "C-A") & acc["subset"].isin(PLOT_SUBSETS)]
    subsets = list(PLOT_SUBSETS)
    colors = {"A": CONFIG_COLORS[0], "C": CONFIG_COLORS[2]}
    unit = "patients" if dataset == "scope2022" else "embryos"
    fig, axes = plt.subplots(len(MODELS), len(GRADES), figsize=(4.9 * len(GRADES), 4.3 * len(MODELS)),
                             squeeze=False, facecolor=SURFACE)
    x = np.arange(len(subsets), dtype=float)
    x[1:] += 0.35                                   # gap after "All frames"
    for row, model in enumerate(MODELS):
        for ax, grade in zip(axes[row], GRADES):
            style_axes(ax, grid_axis="y")
            a = acc[(acc["model"] == model) & (acc["grade"] == grade)].set_index("subset").reindex(subsets)
            lows, highs = [], []
            for config, col, dx in (("A", "acc_second", -0.13), ("C", "acc_first", 0.13)):
                k = (a[col] / 100 * a["n"]).round()
                ci = np.array([wilson_ci(int(kk), int(nn)) for kk, nn in zip(k, a["n"])]) * 100
                ax.errorbar(x + dx, a[col], yerr=[a[col] - ci[:, 0], ci[:, 1] - a[col]], fmt="o", ms=7,
                            color=colors[config], mec=SURFACE, mew=1.2, elinewidth=1.8, capsize=0,
                            label=f"pipeline {config}", zorder=3)
                lows.append(ci[:, 0].min()); highs.append(ci[:, 1].max())
            for xi, (_, r) in zip(x, a.iterrows()):
                ax.plot([xi - 0.13, xi + 0.13], [r["acc_second"], r["acc_first"]], color=GRID, lw=1.5, zorder=2)
            lo, hi = min(lows), max(highs)
            span = hi - lo
            ax.set_ylim(lo - 0.08 * span, hi + 0.42 * span)
            for xi, (_, r) in zip(x, a.iterrows()):
                sig = r["ci_low"] > 0 or r["ci_high"] < 0
                ax.annotate(f"C\u2212A {r['diff']:+.1f}\n[{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]",
                            (xi, 0.985), xycoords=("data", "axes fraction"), ha="center", va="top",
                            fontsize=8.5, color=INK if sig else INK_MUTED,
                            fontweight="bold" if sig else "normal")
            ax.axvline((x[0] + x[1]) / 2, color=GRID, lw=1, ls="--")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{PLOT_SUBSETS[s]}\nn={n:,}" for s, n in zip(subsets, a["n"])], fontsize=8.5)
            ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
            ax.set_title(f"{MODELS[model][0]} \u00b7 {MODEL_TITLES[grade]}", fontsize=10, color=INK, loc="left")
            if grade == GRADES[0]:
                ax.set_ylabel("accuracy (%)", color=INK)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=10, labelcolor=INK, loc="upper right", ncol=2)
    fig.suptitle(f"Accuracy of A and C on all frames vs. on frames where A's crop is flawed or the crops differ "
                 f"\u00b7 {DATASET_NAMES[dataset]}\n"
                 "Dots = accuracy with 95% CI.  Above each pair: C \u2212 A in percentage points, paired 95% CI "
                 f"(bootstrap over {unit}); bold = CI excludes 0.",
                 color=INK, x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ── Share of problem frames ───────────────────────────────────────────────

# Mutually exclusive, most severe first; one violet ramp (dark = worse), so the
# segments never read as the pipeline colors.
FLAG_CATEGORIES = [("flagged, and crops differ", "#3d2f9e"), ("flagged only", "#6250d6"),
                   ("crops differ only", "#a99ff0"), ("neither", GRID)]


def plot_flag_proportions(frames_all: pd.DataFrame, plt, out_dir: Path) -> None:
    """100% stacked bar per dataset and pipeline: share of graded frames (one per embryo)
    whose crop is flagged and / or differs between A and C. Writes flagged_proportions.{csv,png}."""
    rows = []
    for source in DATASETS:
        g = frames_all[frames_all["source"] == source]
        d = g["disagreement"].astype(bool)
        for c in "AC":
            f = g[f"flagged_{c}"].astype(bool)
            for (name, _), m in zip(FLAG_CATEGORIES, (f & d, f & ~d, ~f & d, ~f & ~d)):
                rows.append({"dataset": source, "pipeline": c, "category": name, "n": int(m.sum()),
                             "n_total": len(g), "pct": round(100 * m.mean(), 2)})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "flagged_proportions.csv", index=False)

    bars = [(s, c) for s in DATASETS for c in "AC"]
    y = np.array([3.6, 2.8, 1.0, 0.2])[:len(bars)]
    xmax = 5 * np.ceil(table[table["category"] != "neither"].groupby(["dataset", "pipeline"])["pct"].sum().max() / 5 + 0.4)
    fig, ax = plt.subplots(figsize=(10.5, 3.9), facecolor=SURFACE)
    style_axes(ax, grid_axis="x")
    for yi, (source, c) in zip(y, bars):
        t = table[(table["dataset"] == source) & (table["pipeline"] == c)].set_index("category")
        left = 0.0
        for k, (name, color) in enumerate(FLAG_CATEGORIES[:-1]):
            pct = t.loc[name, "pct"]
            ax.barh(yi, pct, left=left, height=0.62, color=color, edgecolor=SURFACE, lw=1.5,
                    label=name if (source, c) == bars[0] else None)
            if pct >= 0.06 * xmax:
                ax.text(left + pct / 2, yi, f"{pct:.1f}%", ha="center", va="center", fontsize=8.5,
                        color=SURFACE if k < 2 else INK)
            left += pct
        problem = t.drop(index="neither")
        ax.text(left + 0.012 * xmax, yi, f"{problem['pct'].sum():.1f}%  ({problem['n'].sum():,} of "
                f"{int(t['n_total'].iloc[0]):,})  \u00b7  {t.loc['neither', 'pct']:.1f}% neither",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{DATASET_NAMES[s]} \u00b7 {c}'s crop" for s, c in bars], fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(f"% of all embryos (one graded frame each; axis shows 0\u2013{xmax:.0f}%)", color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.22))
    ax.set_title("How many embryos have a flagged crop, or crops that differ between A and C?\n"
                 "Flagged = the pipeline's own segmenter warnings: full-image fallback, likely distortion, or "
                 "possible background picked up.\nCrops differ = A vs C box IoU < 0.71 or the least similar 5% "
                 "of FEMI embeddings (the same embryos in both bars of a dataset).", color=INK, fontsize=10,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out_dir / "flagged_proportions.png", dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ── Visual audit ──────────────────────────────────────────────────────────

def _jpeg_b64(img: Image.Image, size: int) -> str:
    buf = io.BytesIO()
    img.resize((size, size), Image.LANCZOS).save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def build_audit(frames_all: pd.DataFrame, out_dir: Path, seed: int) -> None:
    """Blinded side-by-side audit: the primary subset (up to AUDIT_N), random controls
    outside it, and C-flagged frames, shuffled, with A / C randomly on side 1 or 2."""
    rng = np.random.default_rng(seed)
    primary = frames_all[frames_all["primary"]]
    picks = [primary.sample(min(AUDIT_N, len(primary)), random_state=seed).assign(audit_set="primary")]
    rest = frames_all[~frames_all["disagreement"] & ~frames_all["flagged_A"] & ~frames_all["flagged_C"]]
    picks.append(rest.sample(AUDIT_CONTROLS, random_state=seed).assign(audit_set="control"))
    c_flag = frames_all[frames_all["flagged_C"] & ~frames_all["primary"]]
    picks.append(c_flag.sample(min(AUDIT_C_FLAGGED, len(c_flag)), random_state=seed).assign(audit_set="C flagged"))
    items = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    items["item"] = np.arange(1, len(items) + 1)
    items["side1"] = np.where(rng.random(len(items)) < 0.5, "A", "C")
    items["side2"] = np.where(items["side1"] == "A", "C", "A")

    cards = []
    for r in items.itertuples():
        grade_dir = DATASETS[r.source]
        frame = Image.open(grade_dir / "uncropped_224" / r.dataset / r.image).convert("RGB")
        draw = ImageDraw.Draw(frame)
        crops = []
        for side, color in zip((r.side1, r.side2), BOX_COLORS):
            box = [float(v) for v in getattr(r, f"bbox_xyxy_{side}").split()]
            draw.rectangle(box, outline=color, width=2)
            crops.append(_jpeg_b64(Image.open(grade_dir / "crops" / side / r.dataset / r.image).convert("RGB"), 300))
        cards.append({"item": int(r.item), "frame": _jpeg_b64(frame, 300), "crop1": crops[0], "crop2": crops[1]})

    out_dir.mkdir(parents=True, exist_ok=True)
    items[["item", "audit_set", "source", "dataset", "image", "side1", "side2", "iou_AC", "cosine_AC",
           "flagged_A", "flagged_C", "exp"]].to_csv(out_dir / "audit_key.csv", index=False)
    html = AUDIT_HTML.replace("__CARDS__", json.dumps(cards)) \
        .replace("__C1__", BOX_COLORS[0]).replace("__C2__", BOX_COLORS[1])
    (out_dir / "audit.html").write_text(html)
    log.info(f"Audit: {len(items)} frames -> {out_dir / 'audit.html'} (key: audit_key.csv - do not open first)")


AUDIT_SETS = {"primary": "Primary: A flagged and A, C crops differ", "control": "Controls: A and C agree, neither flagged",
              "C flagged": "C's own crop flagged"}
VERDICTS = ["C better", "both fine", "both bad", "A better"]
VERDICT_COLORS = {"C better": CONFIG_COLORS[2], "both fine": GRID, "both bad": INK_MUTED, "A better": CONFIG_COLORS[0],
                  "not rated": SURFACE}


def rater_numbers(paths: list[Path], key_path: Path) -> dict[Path, int]:
    """Rater 1..n per ratings file, from the private rater_key.csv (file -> number). Files not
    in the key yet get the next numbers in random order, so names never set the numbering."""
    key = pd.read_csv(key_path) if key_path.exists() else pd.DataFrame(columns=["rater", "file"])
    known = dict(zip(key["file"], key["rater"]))
    new = [p.name for p in paths if p.name not in known]
    for i, name in enumerate(np.random.default_rng().permutation(new) if new else []):
        known[name] = len(key) + i + 1
    if new:
        pd.DataFrame({"rater": list(known.values()), "file": list(known.keys())}).sort_values("rater") \
            .to_csv(key_path, index=False)
    return {p: int(known[p.name]) for p in paths}


def fleiss_kappa(wide: pd.DataFrame, categories: list[str]) -> float:
    counts = np.stack([(wide == c).sum(axis=1) for c in categories], axis=1)
    counts = counts[counts.sum(axis=1) == wide.shape[1]]             # frames every rater rated
    n = wide.shape[1]
    p_frame = (counts * (counts - 1)).sum(axis=1) / (n * (n - 1))
    p_cat = counts.sum(axis=0) / counts.sum()
    return (p_frame.mean() - (p_cat ** 2).sum()) / (1 - (p_cat ** 2).sum())


def score_audit(ratings_paths: list[Path], out_dir: Path) -> None:
    """Unblind one or more raters' exported ratings with audit_key.csv. Raters are de-identified
    as rater 1..n (rater_key.csv, the private file -> number map, is the only link to names).
    Writes audit_unblinded.csv (rater x frame), audit_results.csv (counts and sign tests per
    rater and audit set, plus a frame-level test over all raters), audit_agreement.csv (pairwise)
    and three figures: audit_verdicts_by_rater.png, audit_frames_by_rater.png, audit_agreement.png."""
    from sklearn.metrics import cohen_kappa_score

    key = pd.read_csv(out_dir / "audit_key.csv")
    numbers = rater_numbers(ratings_paths, out_dir / "rater_key.csv")
    long = []
    for path, rater in sorted(numbers.items(), key=lambda kv: kv[1]):
        r = key.merge(pd.read_csv(path), on="item", how="left")
        rating = r["rating"].fillna("").astype(str)
        r["verdict"] = np.select([rating == "1 better", rating == "2 better", rating == ""],
                                 [r["side1"] + " better", r["side2"] + " better", "not rated"], rating)
        long.append(r.assign(rater=rater))
    long = pd.concat(long, ignore_index=True)
    long.to_csv(out_dir / "audit_unblinded.csv", index=False)
    raters = sorted(long["rater"].unique())
    wide = long.pivot(index="item", columns="rater", values="verdict")
    frames = key.set_index("item").assign(n_c=(wide == "C better").sum(axis=1), n_a=(wide == "A better").sum(axis=1))

    # Counts and sign tests: per rater and audit set, then frame level (net C - A over raters).
    rows = []
    for s in AUDIT_SETS:
        for rater in raters:
            g = long[(long["audit_set"] == s) & (long["rater"] == rater)]
            c, a = int((g["verdict"] == "C better").sum()), int((g["verdict"] == "A better").sum())
            rows.append({"audit_set": s, "rater": f"rater {rater}", "n": int((g["verdict"] != "not rated").sum()),
                         **{v: int((g["verdict"] == v).sum()) for v in VERDICTS},
                         "sign_test_p": binomtest(c, a + c).pvalue if a + c else np.nan})
        f = frames[frames["audit_set"] == s]
        net = f["n_c"] - f["n_a"]
        rows.append({"audit_set": s, "rater": "frames (all raters)", "n": len(f),
                     "frames_more_C": int((net > 0).sum()), "frames_tied": int((net == 0).sum()),
                     "frames_more_A": int((net < 0).sum()), "frames_majority_C": int((f["n_c"] > len(raters) / 2).sum()),
                     "sign_test_p": binomtest(int((net > 0).sum()), int((net != 0).sum())).pvalue
                     if (net != 0).any() else np.nan})
    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "audit_results.csv", index=False)

    agreement = []
    for i, a in enumerate(raters):
        for b in raters[i + 1:]:
            m = (wide[a] != "not rated") & (wide[b] != "not rated")
            sided = m & wide[a].isin(["A better", "C better"]) & wide[b].isin(["A better", "C better"])
            agreement.append({"rater_a": a, "rater_b": b, "n_both_rated": int(m.sum()),
                              "exact_agreement": (wide.loc[m, a] == wide.loc[m, b]).mean(),
                              "cohen_kappa": cohen_kappa_score(wide.loc[m, a], wide.loc[m, b]),
                              "n_both_chose_a_side": int(sided.sum()),
                              "same_side": (wide.loc[sided, a] == wide.loc[sided, b]).mean()})
    agreement = pd.DataFrame(agreement)
    agreement.to_csv(out_dir / "audit_agreement.csv", index=False)
    fleiss = fleiss_kappa(wide.replace("not rated", np.nan).dropna(), VERDICTS)
    log.info(f"{len(raters)} raters; Fleiss' kappa (4 categories) = {fleiss:.3f}\n{results.to_string()}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch

    short = {"primary": "Primary", "control": "Controls", "C flagged": "C flagged"}
    blinding = "Crop order randomized per frame, unblinded afterwards"
    handles = [Patch(facecolor=VERDICT_COLORS[v], edgecolor=INK_MUTED if v == "not rated" else VERDICT_COLORS[v],
                     label=v) for v in VERDICTS + ["not rated"]]

    # 1. Each rater's verdicts, one panel per audit set.
    fig, axes = plt.subplots(1, len(AUDIT_SETS), figsize=(14.5, 3.9), facecolor=SURFACE)
    for ax, (s, label) in zip(axes, AUDIT_SETS.items()):
        style_axes(ax, grid_axis="x")
        y = np.arange(len(raters))[::-1]
        for yi, rater in zip(y, raters):
            g = long[(long["audit_set"] == s) & (long["rater"] == rater) & (long["verdict"] != "not rated")]
            left = 0.0
            for v in VERDICTS:
                pct = 100 * (g["verdict"] == v).mean()
                ax.barh(yi, pct, left=left, height=0.66, color=VERDICT_COLORS[v], edgecolor=SURFACE, lw=1.5)
                left += pct
            row = results[(results["audit_set"] == s) & (results["rater"] == f"rater {rater}")].iloc[0]
            p = row["sign_test_p"]
            ax.text(103, yi, f"C {int(row['C better'])} : A {int(row['A better'])}\n"
                    f"p {'< 0.001' if p < 0.001 else f'= {p:.2f}'}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([f"rater {r}" for r in raters] if ax is axes[0] else [], fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("% of the rater's frames", color=INK, fontsize=9)
        ax.set_title(f"{label}  (n = {int((key['audit_set'] == s).sum())})", fontsize=10, color=INK, loc="left")
    fig.legend(handles=handles[:-1], frameon=False, fontsize=9, labelcolor=INK, ncol=4, loc="lower left",
               bbox_to_anchor=(0.06, -0.02))
    fig.suptitle(f"Blinded visual audit, {len(raters)} raters: each rater's verdicts per audit set\n"
                 f"{blinding} · right of each bar: frames where the rater preferred C : A, and the sign test",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_dir / "audit_verdicts_by_rater.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # 2. Every frame (columns) by every rater (rows), sorted by net preference within each set.
    fig, ax = plt.subplots(figsize=(14.5, 3.4), facecolor=SURFACE)
    order, bounds, x0 = [], [], 0
    for s in AUDIT_SETS:
        f = frames[frames["audit_set"] == s]
        f = f.assign(net=f["n_c"] - f["n_a"]).sort_values(["net", "n_c"], ascending=False)
        order += list(f.index)
        bounds.append((x0, x0 + len(f), s))
        x0 += len(f) + 3
    xs = [x for a, b, _ in bounds for x in range(a, b)]
    for x, item in zip(xs, order):
        for yi, rater in enumerate(raters[::-1]):
            v = wide.loc[item, rater]
            ax.add_patch(plt.Rectangle((x, yi), 1, 0.92, facecolor=VERDICT_COLORS[v],
                                       edgecolor=INK_MUTED if v == "not rated" else SURFACE,
                                       lw=0.6 if v == "not rated" else 0.3))
    tot = results[results["rater"] == "frames (all raters)"].set_index("audit_set")
    for a, b, s in bounds:
        ax.text(a, len(raters) + 0.15, f"{short[s]} (n = {b - a})", ha="left", fontsize=9, color=INK)
    ax.set_xlim(-1, x0 - 2)
    ax.set_ylim(0, len(raters) + 0.75)
    ax.set_yticks(np.arange(len(raters)) + 0.46)
    ax.set_yticklabels([f"rater {r}" for r in raters[::-1]], fontsize=9)
    ax.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_facecolor(SURFACE)
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK, ncol=5, loc="upper left",
              bbox_to_anchor=(0, -0.02))
    summary = " · ".join(f"{short[s]}: {int(t['frames_more_C'])} lean C, {int(t['frames_more_A'])} lean A"
                              for s, t in tot.iterrows())
    fig.suptitle("Blinded visual audit: every frame (one column) by every rater (rows), sorted within each set "
                 f"from most raters preferring C to most preferring A\n{summary}  (lean = more raters chose that "
                 "crop)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_dir / "audit_frames_by_rater.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # 3. Pairwise agreement: same side when both chose a side, exact verdict, Cohen's kappa.
    cmap = LinearSegmentedColormap.from_list("agree", ["#f1effb", "#3d2f9e"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor=SURFACE)
    for ax, (metric, title, fmt) in zip(axes, [
            ("same_side", "Same side when both picked a crop (%)", lambda v: f"{100 * v:.0f}"),
            ("exact_agreement", "Exact same verdict, 4 categories (%)", lambda v: f"{100 * v:.0f}"),
            ("cohen_kappa", "Cohen's κ, 4 categories (chance-corrected)", lambda v: f"{v:.2f}")]):
        m = np.full((len(raters), len(raters)), np.nan)
        for _, r in agreement.iterrows():
            i, j = raters.index(r["rater_a"]), raters.index(r["rater_b"])
            m[i, j] = m[j, i] = r[metric]
        vmin, vmax = (0, 1) if metric != "cohen_kappa" else (-0.2, 1)
        ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
        for i in range(len(raters)):
            for j in range(len(raters)):
                if i != j:
                    dark = (m[i, j] - vmin) / (vmax - vmin) > 0.55
                    ax.text(j, i, fmt(m[i, j]), ha="center", va="center", fontsize=10, color=SURFACE if dark else INK)
                else:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=10, color=INK_MUTED)
        ax.set_xticks(range(len(raters)))
        ax.set_yticks(range(len(raters)))
        ax.set_xticklabels([f"rater {r}" for r in raters], fontsize=8.5, color=INK)
        ax.set_yticklabels([f"rater {r}" for r in raters], fontsize=8.5, color=INK)
        ax.tick_params(length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.suptitle(f"Blinded visual audit: agreement between the {len(raters)} raters · Fleiss' κ over all "
                 f"raters = {fleiss:.2f}\nLow κ with high raw agreement: one verdict (C better) dominates, and "
                 "raters used \"both fine\" / \"both bad\" very differently", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_dir / "audit_agreement.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    (out_dir / "audit_results.png").unlink(missing_ok=True)   # the former single combined figure
    log.info(f"Written {out_dir}: audit_unblinded.csv, audit_results.csv, audit_agreement.csv, "
             "audit_verdicts_by_rater.png, audit_frames_by_rater.png, audit_agreement.png")


AUDIT_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Crop audit</title>
<style>
:root{--surface:#fcfcfb;--ink:#0b0b0b;--muted:#52514e;--grid:#e4e3df}
body{margin:0;background:var(--surface);color:var(--ink);font:15px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--surface);border-bottom:1px solid var(--grid);padding:10px 16px;
display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:1}
main{max-width:980px;margin:0 auto;padding:16px}
.card{border:1px solid var(--grid);border-radius:8px;padding:12px;margin-bottom:16px}
.imgs{display:flex;gap:10px;flex-wrap:wrap}.imgs figure{margin:0;flex:1;min-width:200px}
.imgs img{width:100%;border-radius:4px}figcaption{font-size:13px;color:var(--muted)}
.k1{border-bottom:3px solid __C1__}.k2{border-bottom:3px solid __C2__}
.opts{display:flex;gap:14px;flex-wrap:wrap;margin-top:8px}input[type=text]{flex:1;min-width:200px}
button{font:inherit;padding:6px 12px}.done{color:var(--muted)}
</style></head><body>
<header><strong>Crop audit</strong><span id="progress"></span>
<span class="done">For each frame: which crop captures the whole embryo correctly (and nothing else)?</span>
<button onclick="exportCsv()">Export CSV</button></header>
<main id="list"></main>
<script>
const CARDS = __CARDS__;
const OPTS = ["1 better", "2 better", "both fine", "both bad"];
let saved = {};
try { saved = JSON.parse(localStorage.getItem("crop_audit") || "{}"); } catch (e) {}
function store() { try { localStorage.setItem("crop_audit", JSON.stringify(saved)); } catch (e) {} progress(); }
function progress() {
  const n = Object.values(saved).filter(v => v.rating).length;
  document.getElementById("progress").textContent = n + " / " + CARDS.length + " rated";
}
const list = document.getElementById("list");
for (const c of CARDS) {
  const s = saved[c.item] || {};
  const div = document.createElement("div"); div.className = "card";
  div.innerHTML = `<strong>Frame ${c.item}</strong><div class="imgs">
    <figure><img src="data:image/jpeg;base64,${c.frame}"><figcaption>Frame with box 1 and box 2</figcaption></figure>
    <figure><img src="data:image/jpeg;base64,${c.crop1}"><figcaption class="k1">Crop 1</figcaption></figure>
    <figure><img src="data:image/jpeg;base64,${c.crop2}"><figcaption class="k2">Crop 2</figcaption></figure></div>
    <div class="opts">${OPTS.map(o => `<label><input type="radio" name="r${c.item}" value="${o}"
      ${s.rating === o ? "checked" : ""}> ${o}</label>`).join("")}
    <input type="text" placeholder="note (optional)" value="${(s.note || "").replace(/"/g, "&quot;")}"></div>`;
  div.querySelectorAll("input[type=radio]").forEach(el => el.onchange = () => {
    saved[c.item] = {...(saved[c.item] || {}), rating: el.value}; store(); });
  div.querySelector("input[type=text]").oninput = e => {
    saved[c.item] = {...(saved[c.item] || {}), note: e.target.value}; store(); };
  list.appendChild(div);
}
progress();
function exportCsv() {
  const q = v => '"' + String(v || "").replace(/"/g, '""') + '"';
  const rows = ["item,rating,note"].concat(CARDS.map(c => [c.item, q((saved[c.item] || {}).rating),
    q((saved[c.item] || {}).note)].join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n")], {type: "text/csv"}));
  a.download = "audit_ratings.csv"; a.click();
}
</script></body></html>
"""


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score_audit", nargs="+", default=None,
                        help="One or more raters' exported audit ratings CSVs to unblind and score")
    parser.add_argument("--plot_only", action="store_true", help="Redraw the figures from accuracy_by_subset.csv")
    args = parser.parse_args()
    out = Path(args.output_dir)

    if args.plot_only:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        acc = pd.read_csv(out / "accuracy_by_subset.csv")
        for dataset in DATASETS:
            plot_accuracy(acc[acc["dataset"] == dataset], dataset, plt, out / f"accuracy_by_subset_{dataset}.png")
        plot_flag_proportions(pd.read_csv(out / "frames.csv", low_memory=False), plt, out)
        raise SystemExit(0)

    if args.score_audit:
        score_audit([Path(p) for p in args.score_audit], out / "audit")
        raise SystemExit(0)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    all_frames, rates, acc = [], [], []
    for dataset in DATASETS:
        frames = load_frames(dataset)
        all_frames.append(frames.assign(source=dataset))
        rates.append(flaw_rates(frames, dataset))
        acc.append(compare_accuracy(frames, dataset, args.n_boot, args.seed))
        plot_accuracy(acc[-1], dataset, plt, out / f"accuracy_by_subset_{dataset}.png")
    frames = pd.concat(all_frames, ignore_index=True)
    frames.to_csv(out / "frames.csv", index=False)
    plot_flag_proportions(frames, plt, out)
    pd.concat(rates).to_csv(out / "flaw_rates.csv", index=False)
    acc = pd.concat(acc)
    acc.to_csv(out / "accuracy_by_subset.csv", index=False)
    build_audit(frames, out / "audit", args.seed)
    log.info(f"Written to {out}")
