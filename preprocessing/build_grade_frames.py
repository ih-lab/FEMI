"""
build_grade_frames.py
---------------------
For every embryo graded in ANNOTATION_FILE, picks the time-lapse frame
closest to its GRADE_HOURS and labels it with the grade, so embedding spaces
can be checked for whether embryos of the same grade are neighbors.

Frames come from DATA_ROOT (focal depth FOCAL_DEPTH_FILTER). An embryo with
no DATA_ROOT folder falls back to its single ~110 h frame in FALLBACK_ROOT.
Embryos graded after their recording ended keep their closest (last) frame
and are marked timing=late.

Run from preprocessing/ with the FEMI environment (needs openpyxl):
    python build_grade_frames.py
    python build_grade_frames.py --late_gap 1 --output_dir segmenter_grade_output

Outputs in {output_dir}:
    uncropped_224/{dataset}/{image}  the chosen frames resized to 224x224
    grade_labels.csv                 one row per frame

Then crop them with eval_segmenter.py:
    python eval_segmenter.py --mode crops --configs A,B,C \\
        --images-dir {output_dir}/uncropped_224/{dataset} --output-dir {output_dir}

grade_labels.csv columns:
    image        - str, frame filename (key for --labels_csv in extract_embedding_*.py)
    embryo_id    - str
    frame_hpi    - float, time of the chosen frame
    grade_hours  - float, GRADE_HOURS
    gap_h        - float, |frame_hpi - grade_hours|
    timing       - on_time, or late if gap_h > --late_gap
    source       - WCM_ES or fallback
    grade        - str, GRADE as written (e.g. 2-3BB-, 1B-B-/C, CAV M)
    exp          - expansion (1-6, 2-3, ...), or the grade itself for
                   non-blastocysts (MOR, CAVM, ...)
    icm, te      - inner cell mass / trophectoderm grade (A, B-, B-/C, ...),
                   NA for non-blastocysts
    day          - D{floor(grade_hours / 24) + 1}: D5 ~ 96-120 h, D6 ~ 120-144 h
"""
from __future__ import annotations
import argparse
import logging
import re
from pathlib import Path

import pandas as pd
from PIL import Image

from config import ANNOTATION_FILE, DATA_ROOT, FALLBACK_ROOT, FOCAL_DEPTH_FILTER

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "segmenter_grade_output"
DEFAULT_DATASET = "grade_hour_focal0"

# {embryo_id}_{index}_{time}_{stage}_{focal_depth}.jpg
# embryo_id is everything before the last four underscored fields.
FILENAME_RE = re.compile(
    r"^(?P<embryo_id>.+)_(?P<index>\d+)_(?P<time>[\d.]+)_(?P<stage>[^_]+)_(?P<focal>\d+)\.jpg$",
    re.IGNORECASE,
)

# Gardner-style grade: expansion, then ICM and TE letters, e.g. 2-3BB-, 1B-/CB-/C
GRADE_RE = re.compile(r"^(?P<exp>\d(?:-\d)?)(?P<icm>[ABC]-?(?:/[ABC]-?)?)(?P<te>[ABC]-?(?:/[ABC]-?)?)$")


def parse_filename(filename: str) -> dict | None:
    """Parse a single image filename. Returns None if it doesn't match."""
    m = FILENAME_RE.match(filename)
    if m is None:
        return None
    return {
        "embryo_id":   m.group("embryo_id"),
        "index":       int(m.group("index")),
        "time_hpi":    float(m.group("time")),
        "stage_raw":   m.group("stage"),
        "focal_depth": int(m.group("focal")),
    }


def parse_grade(grade: str) -> dict:
    """Split a GRADE string into expansion / ICM / TE."""
    m = GRADE_RE.match(grade)
    if m is None:
        # Morula-stage grades (MOR, CAV M, CM, VAC, CAV) have no ICM/TE.
        return {"exp": grade.replace(" ", ""), "icm": "NA", "te": "NA"}
    return m.groupdict()


def load_grades(annotation_file: str) -> pd.DataFrame:
    df = pd.read_excel(annotation_file, dtype={"SUBJECT_NO": str})
    df = df.rename(columns={"SUBJECT_NO": "embryo_id", "GRADE": "grade",
                            "GRADE_HOURS": "grade_hours"})
    missing = df["grade"].isna() | df["grade_hours"].isna()
    if missing.any():
        log.warning(f"{missing.sum()} embryos have no GRADE/GRADE_HOURS - skipped: "
                    f"{df.loc[missing, 'embryo_id'].tolist()}")
    df = df.loc[~missing, ["embryo_id", "grade", "grade_hours"]].reset_index(drop=True)
    df["grade"] = df["grade"].astype(str).str.strip()
    log.info(f"{len(df)} graded embryos in {annotation_file}")
    return df


def list_frames(embryo_dir: Path) -> list[tuple[float, Path]]:
    """(time_hpi, path) of every focal-depth-filtered frame in an embryo folder."""
    frames = []
    for img_path in embryo_dir.glob("*.jpg"):
        parsed = parse_filename(img_path.name)
        if parsed is not None and parsed["focal_depth"] == FOCAL_DEPTH_FILTER:
            frames.append((parsed["time_hpi"], img_path))
    return frames


def closest_frame(embryo_id: str, grade_hours: float) -> tuple[Path, float, str] | None:
    """Frame closest to grade_hours: (path, time_hpi, source), or None."""
    for root, source in ((DATA_ROOT, "WCM_ES"), (FALLBACK_ROOT, "fallback")):
        frames = list_frames(Path(root) / embryo_id)
        if frames:
            time_hpi, path = min(frames, key=lambda f: abs(f[0] - grade_hours))
            return path, time_hpi, source
    return None


def build_rows(grades: pd.DataFrame, late_gap: float) -> list[dict]:
    rows, not_found = [], []
    for i, g in enumerate(grades.itertuples(index=False), 1):
        found = closest_frame(g.embryo_id, g.grade_hours)
        if found is None:
            not_found.append(g.embryo_id)
            continue
        path, frame_hpi, source = found
        gap_h = abs(frame_hpi - g.grade_hours)
        rows.append({
            "image":       path.name,
            "embryo_id":   g.embryo_id,
            "frame_hpi":   frame_hpi,
            "grade_hours": g.grade_hours,
            "gap_h":       round(gap_h, 2),
            "timing":      "late" if gap_h > late_gap else "on_time",
            "source":      source,
            "grade":       g.grade,
            **parse_grade(g.grade),
            "day":         f"D{int(g.grade_hours // 24) + 1}",
            "filepath":    str(path),
        })
        if i % 250 == 0 or i == len(grades):
            log.info(f"  {i}/{len(grades)} embryos")

    if not_found:
        log.warning(f"{len(not_found)} embryos have no frames in DATA_ROOT or FALLBACK_ROOT "
                    f"- skipped: {not_found}")
    return rows


def write_frames(rows: list[dict], output_dir: Path, dataset: str) -> None:
    """Write each chosen frame, resized to 224x224, under uncropped_224/."""
    small_dir = output_dir / "uncropped_224" / dataset
    small_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        with Image.open(r["filepath"]) as img:
            img.resize((224, 224), Image.BILINEAR).save(small_dir / r["image"], quality=95)
    log.info(f"Frames written to {small_dir}")


def summarize(labels: pd.DataFrame) -> None:
    log.info(f"{len(labels)} frames | source: {labels['source'].value_counts().to_dict()} "
             f"| timing: {labels['timing'].value_counts().to_dict()}")
    late = labels[labels["timing"] == "late"]
    if len(late):
        log.info(f"  late frames: gap {late['gap_h'].min():.1f}-{late['gap_h'].max():.1f} h "
                 "(graded after the recording ended)")
    log.info(f"  day: {labels['day'].value_counts().sort_index().to_dict()}")
    for col in ("exp", "icm", "te"):
        log.info(f"  {col}: {labels[col].value_counts().to_dict()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation_file", default=ANNOTATION_FILE)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help="Dataset folder name under uncropped_224/ (eval_segmenter.py keeps it under crops/<config>/)")
    parser.add_argument("--late_gap", type=float, default=2.0,
                        help="Mark frames more than this many hours from GRADE_HOURS as timing=late")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    rows = build_rows(load_grades(args.annotation_file), args.late_gap)
    labels = pd.DataFrame(rows)
    if labels["image"].duplicated().any():
        raise SystemExit("ERROR: duplicate frame filenames across embryos")

    write_frames(rows, output_dir, args.dataset)
    out = output_dir / "grade_labels.csv"
    labels.to_csv(out, index=False)
    summarize(labels)
    log.info(f"Labels written to {out}")
