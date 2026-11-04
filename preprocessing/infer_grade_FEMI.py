"""
FEMI ICM / BS grade inference across crop pipelines
---------------------------------------------------
Runs the fine-tuned FEMI downstream classifiers (pt_ivf_vit_{icm,bs}_classification.pth,
trained by sur4002's pytorch-downstream-prediction-models.py) on the cropped images
written by `eval_segmenter.py --mode pipeline --save-crops`, then flags images whose
predicted class differs between pipeline configs. Inference only.

Each model outputs P(label = 1), and label 1 is the POOR grade, as in training:
    icm  ICM_Score >= 3   ICM B- or worse (ICM_Score 1 = A ... 4 = C)
    bs   BS >= 9          blastocyst score, higher = worse
GRADE_LABELS also defines te (TE_Score >= 3, TE B- or worse), which has no downstream
model here; train_grade_probe_FEMI.py and train_grade_resnet.py train it.

Input layout: {crops_dir}/{config}/{dataset}/{image}

Run from preprocessing/ with the FEMI environment:
    python infer_grade_FEMI.py
    python infer_grade_FEMI.py --configs A,C --models icm
    python infer_grade_FEMI.py --extra_dirs segmenter_grade_output/uncropped_224
    python infer_grade_FEMI.py --crops_dir segmenter_crops_output/crops \
        --output_dir segmenter_crops_output/femi_grade_predictions
    python infer_grade_FEMI.py --crops_dir scope2022_grade_output/crops \
        --output_dir scope2022_grade_output/femi_grade_predictions \
        --annotation_file /workdir/sur4002/IVF/Data/annotations/Scope2022_Ploidy_Grades.csv \
        --id_col "Subject No" --grade_col GRADE_D5 --day_col CRYO_DAY --missing_day none

Outputs in {output_dir}:
    {model}/{config}.csv     per-image probability (reused on rerun; --overwrite to redo)
    predictions.csv          one row per image and model: p_poor_<config>, poor_<config>,
                             max_prob_diff, disagree, truth_poor, wrong_<config>,
                             n_configs_wrong, correct_configs
    disagreements.csv        rows of predictions.csv whose predicted class differs between configs
    summary.csv              per model and config pair (plus "all"): images whose class flipped,
                             mean / max |probability difference|, and on graded images how often
                             only one config of the pair is wrong, with McNemar's exact p-value
                             (raw and Holm-adjusted over the pairs)
    per_config.csv           per model and config: share predicted poor, AUC, accuracy with
                             95% Wilson CI, images wrong overall and among the images where
                             the configs disagree
    grade_accuracy.png          accuracy per config with 95% CI, and which config is more
                                accurate (McNemar, Holm-adjusted over the config pairs)
    grade_roc.png               ROC curve and AUC per config
                             (the plots need truth, i.e. --annotation_file)

Truth is the GRADE (and CRYO day) in --annotation_file, turned into the ICM_Score / BS the
models were trained on. Embryos without a Gardner grade (CAV M, MOR, ...) have no truth.
The Weill 2019 embryos there were probably in the models' training data, so AUC and error
rates are optimistic; use them only to compare configs.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import logging
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from build_grade_frames import parse_grade
from config import ANNOTATION_FILE
from extract_embedding_FEMI import FEMIEncoder, FrameDataset, _finish, discover_crops

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CROPS_DIR = SCRIPT_DIR / "segmenter_grade_output" / "crops"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "segmenter_grade_output" / "femi_grade_predictions"
DEFAULT_FEMI_CKPT = SCRIPT_DIR.parent / "torch_model_maskRatio075_18mill"
DEFAULT_MODELS_DIR = SCRIPT_DIR.parent

# grade -> (score column, score at or above which the grade is poor, i.e. label 1)
GRADE_LABELS = {
    "icm": ("ICM_Score", 3),
    "te":  ("TE_Score", 3),
    "bs":  ("BS", 9),
}
# Grades with a fine-tuned downstream model, pt_ivf_vit_{grade}_classification.pth;
# te is only trained by train_grade_probe_FEMI.py / train_grade_resnet.py.
GRADE_MODELS = ("icm", "bs")

# WCM scoring system (FEMI paper): Expansion, ICM and TE scores of 1-4 each (lower is
# better), and BS = their sum + a day addend of 0 for Day 5 and 2 for Day 6 biopsies,
# so 3-14. The paper does not give the GRADE -> score lookups; these are the ones in the
# training labels (Embryos20190701-ES+Blastocyst_Scores.xlsx, matched on all 1820 of its
# embryos). GRADE parts and days not listed get no score.
EXPANSION_SCORE = {"1": 4, "1-2": 4, "2": 3, "2-3": 2, "3": 1, "4": 1, "5": 2, "6": 1}
ICM_SCORE       = {"A": 1, "A-": 1, "B": 2, "B-": 3, "B-/C": 4, "C": 4}
TE_SCORE        = {"A": 1, "A-": 2, "B": 2, "B-": 3, "B-/C": 4, "C": 4}
DAY_ADDEND      = {5: 0, 6: 2}
COMPONENT_RANGE = (1, 4)
BS_RANGE        = (3, 14)

log = logging.getLogger(__name__)


# ── Model ─────────────────────────────────────────────────────────────────

class FEMIGradeClassifier(FEMIEncoder):
    """LinearProbeModel from pytorch-downstream-prediction-models.py: FEMI encoder,
    mean of the patch tokens (no [CLS]), Linear(1024, 1), sigmoid. Uses
    FEMIEncoder.preprocess, which matches the training transform."""

    def __init__(self, checkpoint_path: str, femi_ckpt: str, device: str = "cuda"):
        from transformers import ViTMAEConfig, ViTMAEModel

        self.device = device
        config = ViTMAEConfig.from_pretrained(femi_ckpt, mask_ratio=0.0)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)

        # The checkpoint holds the whole ViTMAEForPreTraining; the decoder is unused.
        self.model = ViTMAEModel(config)
        self.model.load_state_dict({k.removeprefix("model.vit."): v for k, v in state.items()
                                    if k.startswith("model.vit.")})
        self.head = torch.nn.Linear(config.hidden_size, 1)
        self.head.load_state_dict({"weight": state["output_layer.weight"],
                                   "bias": state["output_layer.bias"]})
        self.model.to(device).eval()
        self.head.to(device).eval()
        self.num_patches = self.model.embeddings.patch_embeddings.num_patches

    @torch.no_grad()
    def predict(self, batch: torch.Tensor) -> np.ndarray:
        batch = batch.to(self.device)
        noise = torch.arange(self.num_patches, dtype=torch.float32, device=self.device)
        noise = noise.expand(batch.shape[0], -1)
        hidden = self.model(pixel_values=batch, noise=noise).last_hidden_state
        logits = self.head(hidden[:, 1:].mean(dim=1))
        return torch.sigmoid(logits).squeeze(1).cpu().numpy()


# ── Inference ─────────────────────────────────────────────────────────────

def cached_predictions(path: Path, meta: pd.DataFrame) -> pd.DataFrame | None:
    """Saved predictions for one model and config, if they cover the same images."""
    if not path.exists():
        return None
    saved = pd.read_csv(path)
    same = set(zip(saved["dataset"], saved["image"])) == set(zip(meta["dataset"], meta["image"]))
    return saved if same else None


def predict_config(model: FEMIGradeClassifier, meta: pd.DataFrame, label: str,
                   batch_size: int, num_workers: int) -> np.ndarray:
    loader = DataLoader(
        FrameDataset(meta["filepath"].tolist(), model.preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    probs = []
    for i, batch in enumerate(loader):
        probs.append(model.predict(batch))
        if (i + 1) % 20 == 0 or (i + 1) == len(loader):
            log.info(f"[{label}] batch {i+1}/{len(loader)}")
    return np.concatenate(probs)


def run_inference(models: list[str], meta_all: pd.DataFrame, args) -> pd.DataFrame:
    """Long table: model, config, dataset, image, p_poor."""
    out = []
    for name in models:
        model = None
        for config, meta in meta_all.groupby("config", sort=True):
            meta = meta.reset_index(drop=True)
            path = Path(args.output_dir) / name / f"{config}.csv"
            saved = None if args.overwrite else cached_predictions(path, meta)
            if saved is not None:
                log.info(f"[{name}/{config}] reusing {path} (pass --overwrite to redo)")
            else:
                if model is None:
                    ckpt = Path(args.models_dir) / f"pt_ivf_vit_{name}_classification.pth"
                    model = FEMIGradeClassifier(str(ckpt), args.femi_ckpt, device=args.device)
                    log.info(f"Loaded {ckpt.name} on {args.device}")
                log.info(f"[{name}/{config}] {len(meta)} images")
                saved = meta.assign(p_poor=predict_config(model, meta, f"{name}/{config}",
                                                          args.batch_size, args.num_workers))
                path.parent.mkdir(parents=True, exist_ok=True)
                saved.to_csv(path, index=False)
            out.append(saved.assign(model=name))
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return pd.concat(out, ignore_index=True)[["model", "config", "dataset", "image", "p_poor"]]


# ── Truth ─────────────────────────────────────────────────────────────────

def load_truth(annotation_file: str | None, id_col: str = "SUBJECT_NO", grade_col: str = "GRADE",
               day_col: str = "CRYO", missing_day: str = "day5") -> pd.DataFrame | None:
    """embryo_id -> one score column per GRADE_LABELS entry, from the Gardner grade
    and the biopsy / cryo day (e.g. "Cryo D6" or 6)."""
    if not annotation_file:
        return None
    if not Path(annotation_file).exists():
        log.warning(f"{annotation_file} not found - skipping comparison with truth.")
        return None
    read = pd.read_csv if Path(annotation_file).suffix.lower() == ".csv" else pd.read_excel
    df = read(annotation_file, usecols=[id_col, grade_col, day_col], dtype={id_col: str})
    df = df.rename(columns={id_col: "SUBJECT_NO"}).dropna(subset=[grade_col])
    parts = df[grade_col].astype(str).str.strip().map(parse_grade).apply(pd.Series)
    components = pd.DataFrame({"Expansion_Score": parts["exp"].map(EXPANSION_SCORE),
                               "ICM_Score": parts["icm"].map(ICM_SCORE),
                               "TE_Score": parts["te"].map(TE_SCORE)})
    day = pd.to_numeric(df[day_col].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    # Days without an addend (e.g. Day 7) get no BS. A missing day counts as Day 5
    # (--missing_day day5), as in the 2019 training labels, whose two such embryos
    # were graded at Day 5 hours (109 h, 114 h); --missing_day none gives them no BS.
    day_addend = day.map(DAY_ADDEND)
    if missing_day == "day5":
        day_addend = day_addend.where(day.notna(), DAY_ADDEND[5])
    df["ICM_Score"] = components["ICM_Score"]
    df["TE_Score"] = components["TE_Score"]
    df["BS"] = components.sum(axis=1, skipna=False) + day_addend

    lo, hi = COMPONENT_RANGE
    if not components.stack().between(lo, hi).all():
        sys.exit(f"ERROR: a component score falls outside {COMPONENT_RANGE}")
    if not df["BS"].dropna().between(*BS_RANGE).all():
        sys.exit(f"ERROR: a BS falls outside {BS_RANGE}")
    cols = [col for col, _ in GRADE_LABELS.values()]
    log.info(f"Truth from {annotation_file}: "
             + ", ".join(f"{df[c].notna().sum()} embryos with {c}" for c in cols))
    return df.drop_duplicates("SUBJECT_NO").set_index("SUBJECT_NO")[cols]


# ── Comparison ────────────────────────────────────────────────────────────

def compare_pipelines(preds: pd.DataFrame, configs: list[str], threshold: float,
                      truth: pd.DataFrame | None) -> pd.DataFrame:
    """One row per model and image found in every config, with each config's
    probability and class side by side."""
    wide = preds.pivot_table(index=["model", "dataset", "image"], columns="config",
                             values="p_poor")[configs]
    n_all = len(wide)
    wide = wide.dropna()
    if len(wide) < n_all:
        log.warning(f"{n_all - len(wide)} model/image rows are missing from some config - "
                    "left out of the comparison.")

    # Unrounded: many BS probabilities are < 1e-4, and rounding them ties their ranks (AUC, ROC).
    table = wide.add_prefix("p_poor_")
    for c in configs:
        table[f"poor_{c}"] = (wide[c] >= threshold).astype(int)
    poor = table[[f"poor_{c}" for c in configs]]
    table["max_prob_diff"] = (wide.max(axis=1) - wide.min(axis=1)).round(4)
    table["disagree"] = poor.nunique(axis=1) > 1
    table["pred_pattern"] = poor.astype(str).apply(
        lambda row: " ".join(f"{c}={v}" for c, v in zip(configs, row)), axis=1)
    table = table.reset_index()
    table.insert(3, "embryo_id", table["image"].str.split("_").str[0])

    if truth is not None:
        score = [truth[GRADE_LABELS[m][0]].get(e, np.nan)
                 for m, e in zip(table["model"], table["embryo_id"])]
        table["truth_score"] = score
        cutoff = table["model"].map(lambda m: GRADE_LABELS[m][1])
        table["truth_poor"] = np.where(table["truth_score"].isna(), np.nan,
                                       (table["truth_score"] >= cutoff).astype(float))
        graded = table["truth_poor"].notna()
        wrong = pd.DataFrame({c: np.where(graded, table[f"poor_{c}"] != table["truth_poor"], np.nan)
                              for c in configs})
        for c in configs:
            table[f"wrong_{c}"] = wrong[c]
        table["n_configs_wrong"] = wrong.sum(axis=1).where(graded)
        table["correct_configs"] = wrong.apply(
            lambda row: ",".join(c for c in configs if row[c] == 0), axis=1).where(graded)
    return table


def summarize_pairs(table: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    from scipy.stats import binomtest

    rows = []
    for model, t in table.groupby("model", sort=False):
        pairs = list(itertools.combinations(configs, 2))
        for a, b in pairs:
            diff = (t[f"p_poor_{a}"] - t[f"p_poor_{b}"]).abs()
            flipped = t[f"poor_{a}"] != t[f"poor_{b}"]
            row = {"model": model, "pair": f"{a}-{b}", "n_images": len(t),
                   "n_flipped": int(flipped.sum()),
                   "pct_flipped": round(100 * flipped.mean(), 2),
                   "n_poor_to_good": int((t[f"poor_{a}"] > t[f"poor_{b}"]).sum()),
                   "n_good_to_poor": int((t[f"poor_{a}"] < t[f"poor_{b}"]).sum()),
                   "mean_abs_prob_diff": round(diff.mean(), 4),
                   "max_abs_prob_diff": round(diff.max(), 4)}
            if "truth_poor" in t:
                # On a graded image where the pair flipped, exactly one of them is wrong;
                # McNemar's exact test asks whether that one is a or b more often than chance.
                only_a = int(((t[f"wrong_{a}"] == 1) & (t[f"wrong_{b}"] == 0)).sum())
                only_b = int(((t[f"wrong_{a}"] == 0) & (t[f"wrong_{b}"] == 1)).sum())
                row.update({"n_only_first_wrong": only_a, "n_only_second_wrong": only_b,
                            "mcnemar_p": round(binomtest(only_a, only_a + only_b).pvalue, 4)
                            if only_a + only_b else np.nan})
            rows.append(row)
        if len(pairs) > 1:
            rows.append({"model": model, "pair": "all", "n_images": len(t),
                         "n_flipped": int(t["disagree"].sum()),
                         "pct_flipped": round(100 * t["disagree"].mean(), 2),
                         "mean_abs_prob_diff": round(t["max_prob_diff"].mean(), 4),
                         "max_abs_prob_diff": round(t["max_prob_diff"].max(), 4)})
    out = pd.DataFrame(rows)
    if "mcnemar_p" in out:
        # Holm-adjusted across a model's config pairs ("all" has no p-value)
        out["mcnemar_p_holm"] = out.groupby("model")["mcnemar_p"].transform(holm).round(4)
    return out


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values; NaN stays NaN."""
    valid = p.dropna().sort_values()
    adjusted = (valid * (len(valid) - np.arange(len(valid)))).cummax().clip(upper=1)
    return adjusted.reindex(p.index)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of the proportion k / n."""
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def summarize_configs(table: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    rows = []
    for model, t in table.groupby("model", sort=False):
        if "truth_poor" not in t:
            rows += [{"model": model, "config": c, "n_images": len(t),
                      "pct_pred_poor": round(100 * t[f"poor_{c}"].mean(), 2)} for c in configs]
            continue
        graded = t.dropna(subset=["truth_poor"])
        disagree = graded[graded["disagree"]]
        for c in configs:
            wrong = graded[f"wrong_{c}"] == 1
            ci_low, ci_high = wilson_ci(len(graded) - int(wrong.sum()), len(graded))
            row = {"model": model, "config": c, "n_images": len(t),
                   "pct_pred_poor": round(100 * t[f"poor_{c}"].mean(), 2),
                   "n_with_truth": len(graded),
                   "n_wrong": int(wrong.sum()),
                   "pct_wrong": round(100 * wrong.mean(), 2),
                   "accuracy": round(100 * (1 - wrong.mean()), 2),
                   "accuracy_ci_low": round(100 * ci_low, 2),
                   "accuracy_ci_high": round(100 * ci_high, 2),
                   "n_false_poor": int((wrong & (graded["truth_poor"] == 0)).sum()),
                   "n_false_good": int((wrong & (graded["truth_poor"] == 1)).sum()),
                   "n_disagree_with_truth": len(disagree),
                   "n_wrong_when_disagree": int((disagree[f"wrong_{c}"] == 1).sum())}
            if graded["truth_poor"].nunique() == 2:
                row["auc"] = round(roc_auc_score(graded["truth_poor"], graded[f"p_poor_{c}"]), 4)
            rows.append(row)
    return pd.DataFrame(rows)


# ── Plots ─────────────────────────────────────────────────────────────────

# Categorical slots of the dataviz reference palette, assigned to configs in
# order (A, B, C, ...); the first three stay distinguishable under color blindness.
CONFIG_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MODEL_TITLES = {"icm": "ICM  (poor = B- or worse)", "te": "TE  (poor = B- or worse)",
                "bs": "BS  (poor = BS ≥ 9)"}


def _style(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def accuracy_verdict(pm: pd.DataFrame, accuracy: pd.Series) -> tuple[str, bool]:
    """One-line verdict from a model's config pairs (Holm-adjusted McNemar p) and
    whether any pair differs significantly."""
    def fmt(p):
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    better = []
    for _, r in pm.iterrows():
        if r["mcnemar_p_holm"] < 0.05:
            a, b = r["pair"].split("-")
            hi, lo = (a, b) if accuracy[a] > accuracy[b] else (b, a)
            # non-breaking spaces keep each comparison on one line when wrapped
            better.append(f"{hi} > {lo} ({fmt(r['mcnemar_p_holm'])})".replace(" ", "\u00a0"))
    if better:
        return textwrap.fill("More accurate: " + ",  ".join(better), width=52), True
    return f"No significant difference (all adjusted {fmt(pm['mcnemar_p_holm'].min()).replace('=', '≥')})", False


def accuracy_span(per_configs: list[pd.DataFrame]) -> float:
    """x-axis width (accuracy points) shared by panels, so equal distances mean equal differences."""
    data = max(pc["accuracy_ci_high"].max() - pc["accuracy_ci_low"].min() for pc in per_configs)
    return 1.6 * data + 1.0


def draw_accuracy_panel(ax, pc: pd.DataFrame, pm: pd.DataFrame, configs: list[str],
                        span: float, title: str) -> None:
    """One model: each config's accuracy (dot) and 95% CI (line), first config on
    top, and the paired-test verdict under the axis. `pc` is indexed by config."""
    from matplotlib.ticker import FuncFormatter

    _style(ax, grid_axis="x")
    y = np.arange(len(configs))[::-1]
    for yi, c in zip(y, configs):
        r, color = pc.loc[c], CONFIG_COLORS[configs.index(c)]
        ax.plot([r["accuracy_ci_low"], r["accuracy_ci_high"]], [yi, yi], color=color, lw=2,
                solid_capstyle="round")
        ax.plot(r["accuracy"], yi, "o", ms=9, color=color, mec=SURFACE, mew=2)
        ax.text(r["accuracy_ci_high"] + 0.03 * span, yi, f"{r['accuracy']:.1f}%",
                va="center", fontsize=9, color=INK)
    x0 = pc["accuracy_ci_low"].min() - 0.12 * span
    ax.set_xlim(x0, x0 + span)
    ax.set_ylim(-0.6, len(configs) - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(configs)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    verdict, significant = accuracy_verdict(pm, pc["accuracy"])
    ax.annotate(verdict, xy=(0, 0), xycoords="axes fraction", xytext=(0, -26),
                textcoords="offset points", ha="left", va="top", fontsize=9,
                color=INK if significant else INK_MUTED, fontweight="bold" if significant else "normal")


def plot_accuracy(per_config: pd.DataFrame, pairs: pd.DataFrame, configs: list[str], plt,
                  threshold: float, title: str = "", out_path: Path | None = None):
    """Per model: accuracy of each config against truth, with 95% CIs and the
    paired McNemar verdict, on a shared x-axis width."""
    models = [m for m in GRADE_LABELS if m in set(per_config["model"])]
    pcs = {m: per_config[per_config["model"] == m].set_index("config") for m in models}
    span = accuracy_span(list(pcs.values()))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.9),
                             squeeze=False, facecolor=SURFACE)
    for ax, model in zip(axes[0], models):
        pc = pcs[model]
        draw_accuracy_panel(ax, pc, pairs[(pairs["model"] == model) & (pairs["pair"] != "all")],
                            configs, span,
                            f"{MODEL_TITLES.get(model, model)}\n{pc['n_with_truth'].iloc[0]} graded embryos")
    fig.suptitle("Which pipeline classifies embryos most accurately?" + (f"\n{title}" if title else ""),
                 color=INK, x=0.02, ha="left", fontsize=12)
    fig.text(0.02, 0.01,
             f"Accuracy = % of graded embryos whose poor / good call (p_poor ≥ {threshold:g}) "
             "matches the truth; line = 95% CI.\n"
             "Verdict: McNemar exact test, pairing each embryo's calls, Holm-adjusted over the "
             "pipeline pairs.\nAs the pipelines share embryos, overlapping CIs alone do not "
             "mean no difference.",
             fontsize=8, color=INK_MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.13, 1, 0.97 if not title else 0.95))
    return _finish(fig, out_path, plt)


def plot_roc(table: pd.DataFrame, configs: list[str], plt, out_path: Path | None = None):
    """ROC curve of each config's p_poor against truth, per model."""
    from sklearn.metrics import roc_auc_score, roc_curve

    graded = table.dropna(subset=["truth_poor"])
    models = [m for m in GRADE_LABELS if m in set(graded["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.6),
                             squeeze=False, facecolor=SURFACE)
    for ax, model in zip(axes[0], models):
        _style(ax, grid_axis="both")
        t = graded[graded["model"] == model]
        ax.plot([0, 1], [0, 1], color=INK_MUTED, lw=1, ls="--")
        for i, c in enumerate(configs):
            fpr, tpr, _ = roc_curve(t["truth_poor"], t[f"p_poor_{c}"])
            auc = roc_auc_score(t["truth_poor"], t[f"p_poor_{c}"])
            ax.plot(fpr, tpr, color=CONFIG_COLORS[i], lw=2, label=f"{c}   AUC {auc:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate (good called poor)", color=INK)
        ax.set_ylabel("True positive rate (poor called poor)", color=INK)
        ax.set_title(f"{MODEL_TITLES.get(model, model)}\n{len(t)} graded embryos",
                     fontsize=10, color=INK, loc="left")
        ax.legend(title="Pipeline", frameon=False, labelcolor=INK, fontsize=9, loc="lower right")
    fig.tight_layout()
    return _finish(fig, out_path, plt)


def plot_truth_comparison(output_dir: Path, table: pd.DataFrame, pairs: pd.DataFrame,
                          per_config: pd.DataFrame, configs: list[str], threshold: float,
                          title: str = "") -> None:
    if "truth_poor" not in table:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed - skipping plots (CSVs were still written).")
        return

    plot_accuracy(per_config, pairs, configs, plt, threshold, title, output_dir / "grade_accuracy.png")
    plot_roc(table, configs, plt, output_dir / "grade_roc.png")
    log.info(f"Plots written to {output_dir}: grade_accuracy.png, grade_roc.png")


def report_comparison(preds: pd.DataFrame, configs: list[str], threshold: float,
                      truth: pd.DataFrame | None, out: Path, title: str = "") -> None:
    """Compare the configs' predictions (long table: model, config, dataset, image,
    p_poor) and write the CSVs, log summary and plots to `out`. `title` (e.g. the
    model and dataset) heads the accuracy plot."""
    table = compare_pipelines(preds, configs, threshold, truth)
    pairs = summarize_pairs(table, configs)
    per_config = summarize_configs(table, configs)

    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "predictions.csv", index=False)
    table[table["disagree"]].sort_values(["model", "max_prob_diff"], ascending=[True, False]) \
        .to_csv(out / "disagreements.csv", index=False)
    pairs.to_csv(out / "summary.csv", index=False)
    per_config.to_csv(out / "per_config.csv", index=False)

    log.info(f"Predicted class differs between pipelines (threshold {threshold}):")
    for _, r in pairs.iterrows():
        log.info(f"  {r['model']:>3} {r['pair']:>5}: {r['n_flipped']}/{r['n_images']} images "
                 f"({r['pct_flipped']}%), mean |dp|={r['mean_abs_prob_diff']:.4f}")
    if "n_wrong" in per_config:
        log.info("Wrong vs. truth (overall | among images where the configs disagree):")
        for _, r in per_config.iterrows():
            log.info(f"  {r['model']:>3} {r['config']:>3}: {r['n_wrong']}/{r['n_with_truth']} "
                     f"({r['pct_wrong']}%) | {r['n_wrong_when_disagree']}/"
                     f"{r['n_disagree_with_truth']}, AUC={r['auc']:.4f}")
        for _, r in pairs[pairs["pair"] != "all"].iterrows():
            log.info(f"  {r['model']:>3} {r['pair']:>5}: only first wrong {r['n_only_first_wrong']:.0f}, "
                     f"only second wrong {r['n_only_second_wrong']:.0f}, McNemar p={r['mcnemar_p']}")
    log.info(f"Written to {out}: predictions.csv, disagreements.csv, summary.csv, per_config.csv")
    plot_truth_comparison(out, table, pairs, per_config, configs, threshold, title)


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--crops_dir", default=str(DEFAULT_CROPS_DIR),
        help="eval_segmenter.py crops folder: {crops_dir}/{config}/{dataset}/{image}",
    )
    parser.add_argument(
        "--configs", default=None,
        help="Comma-separated subset of configs to run, e.g. A,C (default: every folder in crops_dir)",
    )
    parser.add_argument(
        "--extra_dirs", default=None,
        help="Comma-separated extra folders laid out as {name}/{dataset}/{image}, compared as "
             "configs named after the folder, e.g. segmenter_grade_output/uncropped_224",
    )
    parser.add_argument(
        "--models", default="icm,bs",
        help=f"Comma-separated grade models to run, from {list(GRADE_MODELS)} (default: %(default)s)",
    )
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--models_dir", default=str(DEFAULT_MODELS_DIR),
        help="Folder holding pt_ivf_vit_{model}_classification.pth",
    )
    parser.add_argument(
        "--femi_ckpt", default=str(DEFAULT_FEMI_CKPT),
        help="PyTorch FEMI checkpoint folder; only its config.json is read",
    )
    parser.add_argument(
        "--annotation_file", default=ANNOTATION_FILE,
        help="Annotation .xlsx / .csv with embryo id, Gardner grade and biopsy day "
             "(default: config.ANNOTATION_FILE); pass '' to skip truth",
    )
    parser.add_argument("--id_col",    default="SUBJECT_NO", help="--annotation_file embryo id column")
    parser.add_argument("--grade_col", default="GRADE", help="--annotation_file Gardner grade column")
    parser.add_argument("--day_col",   default="CRYO",
                        help="--annotation_file biopsy day column, e.g. 'Cryo D6' or 6")
    parser.add_argument(
        "--missing_day", choices=["day5", "none"], default="day5",
        help="BS for embryos with no --day_col value: day5 counts them as Day 5 (addend 0, "
             "as in the 2019 training labels); none gives them no BS",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="p_poor at or above which an image counts as poor (not tuned in training)",
    )
    parser.add_argument("--title", default="Original FEMI downstream models",
                        help="Subtitle of grade_accuracy.png, e.g. naming the dataset")
    parser.add_argument("--batch_size",  type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite",   action="store_true")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    unknown = sorted(set(models) - set(GRADE_MODELS))
    if unknown:
        sys.exit(f"ERROR: unknown model(s) {unknown}; choose from {list(GRADE_MODELS)}")

    crops_dir = Path(args.crops_dir)
    if not crops_dir.is_dir():
        sys.exit(f"ERROR: crops directory not found: {crops_dir} "
                 "(run eval_segmenter.py --mode pipeline --save-crops first)")
    wanted = [c.strip() for c in args.configs.split(",")] if args.configs else None
    metas = [discover_crops(crops_dir, wanted)]
    for extra in (args.extra_dirs.split(",") if args.extra_dirs else []):
        extra = Path(extra.strip())
        if not extra.is_dir():
            sys.exit(f"ERROR: extra directory not found: {extra}")
        metas.append(discover_crops(extra.parent, [extra.name]))
    meta_all = pd.concat(metas, ignore_index=True)
    if meta_all.empty:
        sys.exit(f"ERROR: no cropped images found under {crops_dir}")
    configs = list(dict.fromkeys(meta_all["config"]))
    if len(configs) < 2:
        sys.exit(f"ERROR: need at least two configs to compare, found {configs}")
    log.info(f"Comparing configs {configs} with models {models}")

    preds = run_inference(models, meta_all, args)
    truth = load_truth(args.annotation_file, args.id_col, args.grade_col, args.day_col, args.missing_day)
    report_comparison(preds, configs, args.threshold, truth, Path(args.output_dir), args.title)
