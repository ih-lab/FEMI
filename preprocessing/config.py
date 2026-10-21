"""
From Shenni
Shared configuration for IVF embryo data preparation.
"""

import os

# Stages present in the data but deliberately excluded from analysis.
# Frames with these labels are kept in trajectories (valid time points)
# but treated as unlabeled for classification purposes.
IGNORE_STAGES = {"t1", "t3", "t5", "t6", "t7", "1 cell", "3cell", "5cell", "6cell", "7cell", "1", "3", "5", "6", "7", "9+"}

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_ROOT = "/workdir/shl4034/jepa/data/pretrain/WCM_ES"
OUTPUT_DIR = "/workdir/shl4034/MLCB_2026_poster/data_prep/splits"

# Path to patient-embryo mapping file.
# Expected columns: PATIENT_ID_COL and EMBRYO_ID_COL (see below).
PATIENT_FILE = "/workdir/shl4034/IVF_annotations/2019-2020_subjects.csv"

# Column names in the patient mapping file — adjust to match your file.
PATIENT_ID_COL = "patient_id"
EMBRYO_ID_COL  = "embryo_id"

# ── Grade labels (build_grade_frames.py) ───────────────────────────────────
# One row per embryo: SUBJECT_NO is the embryo ID, GRADE was assigned at
# GRADE_HOURS (hours post insemination).
ANNOTATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "Embryos20190701-ES+Ploidy.xlsx")
# One ~110 h frame per embryo, used when an embryo has no DATA_ROOT folder.
FALLBACK_ROOT = "/workdir/shl4034/jepa_baseline/embroyJEPA/sandbox/binary_110_hr_WCM19"

# ── Image filename format ──────────────────────────────────────────────────
# {EMBRYO_ID}_{INDEX}_{TIME}_{STAGE}_{FOCAL_DEPTH}.jpg
# We only use focal depth 0 for current tasks.
FOCAL_DEPTH_FILTER = 0

# ── Stage label mapping ────────────────────────────────────────────────────
# Maps raw filename stage strings → canonical stage names.
# Add any additional variants you observe in your data.
STAGE_MAP = {
    # Pronuclei
    "2PN": "tPN",
    "tPN": "tPN",
    "PN":  "tPN",
    # 2-cell
    "t2":    "t2",
    "2cell": "t2",
    "2c":    "t2",
    "2":    "t2",
    # 4-cell
    "t4":    "t4",
    "4cell": "t4",
    "4c":    "t4",
    "4": "t4",
    # 8-cell
    "t8":    "t8",
    "8cell": "t8",
    "8c":    "t8",
    "8": "t8",
    # Morula
    "tM":     "tM",
    "M":      "tM",
    "morula": "tM",
    # Start blastulation
    "tSB": "tSB",
    "SB":  "tSB",
    # Blastocyst
    "tB":        "tB",
    "B":         "tB",
    "blastocyst": "tB",
    # Expanded blastocyst
    "tEB": "tEB",
    "EB":  "tEB",
    # Hatching / hatched blastocyst
    "tHB": "tHB",
    "HB":  "tHB",
}

# Ordered developmental stages (used for sorting and ordinal encoding).
STAGE_ORDER = ["tPN", "t2", "t4", "t8", "tM", "tSB", "tB", "tEB", "tHB"]
STAGE_TO_INT = {s: i for i, s in enumerate(STAGE_ORDER)}

# ── Train / val / test split ratios ───────────────────────────────────────
# Splitting is done at the PATIENT level to prevent leakage.
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RANDOM_SEED  = 42
