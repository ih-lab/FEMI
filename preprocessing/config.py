"""Paths and dataset settings shared by the preprocessing scripts."""

from pathlib import Path

# ── This repo ──────────────────────────────────────────────────────────────
PREPROCESSING_DIR = Path(__file__).resolve().parent
REPO_DIR = PREPROCESSING_DIR.parent
DATA_DIR = PREPROCESSING_DIR / "data"            # segmenter labels + grade annotations
OUTPUTS_DIR = PREPROCESSING_DIR / "outputs"      # everything the scripts write
WCM_GRADE_DIR = OUTPUTS_DIR / "wcm2019_grade"    # Weill 2019 grade-hour frames, crops, embeddings
SCOPE_GRADE_DIR = OUTPUTS_DIR / "scope2022_grade"
SEGMENTER_DIR = PREPROCESSING_DIR / "segmentation" / "EmbryoSegmenter"
FEMI_CKPT = REPO_DIR / "torch_model_maskRatio075_18mill"
MODELS_DIR = REPO_DIR / "models"                 # fine-tuned pt_ivf_vit_{name}_classification.pth

# ── Weill 2019 time-lapse frames ──────────────────────────────────────────
# Filenames: {EMBRYO_ID}_{INDEX}_{TIME}_{STAGE}_{FOCAL_DEPTH}.jpg
DATA_ROOT = "/workdir/shl4034/jepa/data/pretrain/WCM_ES"
# One ~110 h frame per embryo, used when an embryo has no DATA_ROOT folder.
FALLBACK_ROOT = "/workdir/shl4034/jepa_baseline/embroyJEPA/sandbox/binary_110_hr_WCM19"
FOCAL_DEPTH_FILTER = 0

# ── Grade labels ───────────────────────────────────────────────────────────
# Weill 2019: one row per embryo; SUBJECT_NO is the embryo ID, GRADE was
# assigned at GRADE_HOURS (hours post insemination).
ANNOTATION_FILE = DATA_DIR / "Embryos20190701-ES+Ploidy.xlsx"
# Scope 2022: "Subject No" is the embryo ID, GRADE_D5 the Day 5 grade.
# Copy of /workdir/sur4002/IVF/Data/annotations/Scope2022_Ploidy_Grades.csv.
SCOPE_ANNOTATION_FILE = DATA_DIR / "Scope2022_Ploidy_Grades.csv"
SCOPE_DATA_ROOT = Path("/workdir/sur4002/IVF/Data/Scope2022")
