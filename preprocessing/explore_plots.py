"""
Redraw single plots from the scripts' saved outputs, inline, without rerunning
them. Open in VS Code and "Run Cell" (kernel: .venv-femi); each section loads its
data once, then every plot is its own cell. Pass an out_path as the last
argument to save one. Edits to the scripts are picked up via autoreload.
"""

# %% Setup
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython import get_ipython

try:
    HERE = Path(__file__).resolve().parent
except NameError:   # VS Code's Interactive window runs from the file's folder
    HERE = Path.cwd()
os.chdir(HERE)
sys.path.insert(0, str(HERE))

ipython = get_ipython()
if ipython is not None:
    ipython.run_line_magic("load_ext", "autoreload")
    ipython.run_line_magic("autoreload", "2")

import embeddings.extract_embedding as ee
import embeddings.pc_association as pa
import embeddings.plot_grade_pca as gp
import segmentation.eval_segmenter as es
from config import OUTPUTS_DIR, WCM_GRADE_DIR

# %% Choose the data
EMBEDDINGS_DIR = WCM_GRADE_DIR / "femi_embeddings"   # or WCM_GRADE_DIR / "dino_embeddings"
CONFIG = "C"                                         # crop pipeline for the grade plots
LABELS_CSV = WCM_GRADE_DIR / "grade_labels.csv"
SEGMENTER_EVAL_DIR = OUTPUTS_DIR / "segmenter_pipeline_eval"


# %% [markdown]
# ## Grade PCA (embeddings/plot_grade_pca.py)

# %% Load embeddings + labels, fit the 2D PCA
emb, meta, model = gp.load_grade_data(EMBEDDINGS_DIR, CONFIG, LABELS_CSV)
pca_coords, explained = gp.pca_2d(emb)
pca_axes = tuple(f"PC{i + 1} ({v:.0%} of variance)" for i, v in enumerate(explained))
where = f"{model} PCA, pipeline {CONFIG}, frames at grade hour (n = {len(meta)})"

# %% Optional: UMAP (the slow step). Swap pca_coords / pca_axes for these in any cell below.
umap_coords = gp.umap_2d(emb, n_neighbors=15, min_dist=0.1)
umap_axes = ("UMAP 1  (n_neighbors = 15, min_dist = 0.1)", "UMAP 2")

# %% By expansion grade
# Plot lines end in ";" so each figure is shown once, not twice.
gp.plot_groups(pca_coords, pca_axes, meta["exp"], gp.EXP_GROUPS,
               f"Blastocyst expansion grade\n{where}");

# %% By ICM grade
gp.plot_groups(pca_coords, pca_axes, meta["icm"], gp.ICM_GROUPS,
               f"Inner cell mass grade\n{where}");

# %% By TE grade
gp.plot_groups(pca_coords, pca_axes, meta["te"], gp.TE_GROUPS,
               f"Trophectoderm grade\n{where}");

# %% By development stage
gp.plot_groups(pca_coords, pca_axes, meta["image"].map(gp.stage_from_image), gp.STAGE_GROUPS,
               f"Development stage\n{where}");

# %% By frame time
gp.plot_hour(pca_coords, pca_axes, meta["frame_hpi"].astype(float).to_numpy(),
             f"Frame time\n{where}");

# %% ICM / TE within one expansion grade
gp.plot_quality_within_expansion(pca_coords, pca_axes, meta["exp"], meta["icm"], meta["te"],
                                 "3", where);


# %% [markdown]
# ## PC association (embeddings/pc_association.py)

# %% Run the PCA fits and every test once
WITHIN_EXPANSION = ["3", "6"]
var = pa.encode_variables(meta)
results, fits = pa.run_association(emb, var, meta, ["all", "blastocyst"], n_pcs=20,
                                   within_expansion=WITHIN_EXPANSION)
heatmap_rows = pa.heatmap_rows(WITHIN_EXPANSION)

# %% How the variables relate to each other
pa.plot_variable_correlation(
    var, f"How the variables relate\n{model}, pipeline {CONFIG}, n = {len(meta)} embryos");

# %% Pick a PCA fit for the cells below: "all" or "blastocyst"
FIT = "blastocyst"
mask, scores, explained_fit = fits[FIT]
meta_fit = meta[mask].reset_index(drop=True)
where_fit = f"{model}, pipeline {CONFIG}, PCA fit on {FIT} (n = {mask.sum()})"

# %% Heatmap: rho per PC and variable
pa.plot_heatmap(results[results["fit_set"] == FIT], heatmap_rows, 0.1,
                f"Spearman ρ between PC scores and labels\n{where_fit}");

# %% Strongest development-adjusted associations, as a table
(results.query("fit_set == @FIT and adjustment == 'partial'")
        .sort_values("rho", key=abs, ascending=False)
        .head(10)[["variable", "pc", "pc_variance", "n", "rho", "q"]])

# %% Any two PCs, colored by grade ("icm" or "te")
pa.plot_quality_pcs(scores, explained_fit, meta_fit, "icm", (2, 3),
                    f"ICM grade, PC2 vs PC3\n{where_fit}");


# %% [markdown]
# ## Segmenter pipeline benchmark (segmentation/eval_segmenter.py --mode pipeline)

# %% Read the CSVs a pipeline run wrote (no segmentation is re-run)
seg = es.read_pipeline_outputs(SEGMENTER_EVAL_DIR)

# %% Mask Dice / IoU per config
es.plot_pipeline_dice_iou(seg["summary_all"], seg["per_image_rows"]);

# %% Bounding-box metrics
es.plot_pipeline_bbox_metrics(seg["summary_all"], seg["per_image_rows"]);

# %% Failure rates
es.plot_pipeline_failure_rates(seg["summary_all"]);

# %% Per-image Dice / IoU distribution
es.plot_pipeline_per_image_box(seg["per_image_rows"]);

# %% Dice by dataset
es.plot_pipeline_by_dataset(seg["summary_by_dataset"], metric="tier2_dice", title_metric="Dice");

# %% Time and storage
es.plot_pipeline_resources(seg["resource_rows"]);

# %% Per-image latency
es.plot_pipeline_latency_box(seg["per_image_rows"]);


# %% [markdown]
# ## Embedding comparison across crop pipelines (embeddings/extract_embedding.py)

# %% Read the saved comparison for EMBEDDINGS_DIR (`model` comes from the Grade PCA section)
pairs = pd.read_csv(EMBEDDINGS_DIR / "pairwise_similarity.csv")

# %% Cosine similarity per pipeline pair
ee.plot_similarity_summary(pairs, plt, model_name=model);

# %% Least-similar images (set ee.HEATMAP_MAX_ROWS to show more rows)
ee.plot_similarity_heatmap(pairs, plt, model_name=model);
