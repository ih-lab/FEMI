"""
build_grade_frames for the EmbryoScope 2022 data: for every embryo with a Day 5
blastocyst grade (GRADE_D5), picks the focal-depth-0 frame closest to its
GRADE_D5_HOURS. Same outputs as build_grade_frames (source = Scope2022).

Run from preprocessing/, then crop the frames:
    python -m frames.build_scope_grade_frames
    python -m segmentation.eval_segmenter --mode crops --configs A,B,C \\
        --images-dir outputs/scope2022_grade/uncropped_224/scope2022_grade_d5_focal0 \\
        --output-dir outputs/scope2022_grade
"""
from __future__ import annotations
import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from config import SCOPE_ANNOTATION_FILE, SCOPE_DATA_ROOT, SCOPE_GRADE_DIR
from frames.build_grade_frames import parse_grade, summarize, write_frames

log = logging.getLogger(__name__)

DEFAULT_DATASET = "scope2022_grade_d5_focal0"
FOCAL_DEPTH = 0

# {embryo_id}_{index}_{focal_depth}_{time}.jpg, focal depth signed (-45 ... 45)
FILENAME_RE = re.compile(r"^(?P<embryo_id>\d+)_(?P<index>\d+)_(?P<focal>-?\d+)_(?P<time>[\d.]+)\.jpg$",
                         re.IGNORECASE)


def load_grades(annotation_file: str) -> pd.DataFrame:
    """Embryos with a Day 5 blastocyst grade and grading time."""
    df = pd.read_csv(annotation_file, dtype={"Subject No": str})
    df = df.rename(columns={"Subject No": "embryo_id", "GRADE_D5": "grade",
                            "GRADE_D5_HOURS": "grade_hours"})
    df = df.dropna(subset=["grade", "grade_hours"])
    df["grade"] = df["grade"].astype(str).str.strip()
    # Morula-stage grades (CM, M, ...) have no ICM / TE to predict.
    blastocyst = df["grade"].map(lambda g: parse_grade(g)["icm"] != "NA")
    log.info(f"{len(df)} embryos with GRADE_D5 and GRADE_D5_HOURS in {annotation_file}; "
             f"{blastocyst.sum()} are blastocyst grades, {(~blastocyst).sum()} morula-stage skipped")
    return df.loc[blastocyst, ["embryo_id", "grade", "grade_hours"]].reset_index(drop=True)


def closest_frame(embryo_id: str, grade_hours: float) -> tuple[Path, float] | None:
    """Focal-depth-0 frame closest to grade_hours: (path, time_hpi), or None."""
    embryo_dir = SCOPE_DATA_ROOT / embryo_id
    if not embryo_dir.is_dir():
        return None
    frames = []
    for name in (p.name for p in embryo_dir.iterdir()):
        m = FILENAME_RE.match(name)
        if m and int(m.group("focal")) == FOCAL_DEPTH:
            frames.append((float(m.group("time")), embryo_dir / name))
    if not frames:
        return None
    time_hpi, path = min(frames, key=lambda f: abs(f[0] - grade_hours))
    return path, time_hpi


def build_rows(grades: pd.DataFrame, late_gap: float) -> list[dict]:
    rows, not_found = [], []
    for i, g in enumerate(grades.itertuples(index=False), 1):
        found = closest_frame(g.embryo_id, g.grade_hours)
        if found is None:
            not_found.append(g.embryo_id)
            continue
        path, frame_hpi = found
        gap_h = abs(frame_hpi - g.grade_hours)
        rows.append({
            "image":       path.name,
            "embryo_id":   g.embryo_id,
            "frame_hpi":   frame_hpi,
            "grade_hours": g.grade_hours,
            "gap_h":       round(gap_h, 2),
            "timing":      "late" if gap_h > late_gap else "on_time",
            "source":      "Scope2022",
            "grade":       g.grade,
            **parse_grade(g.grade),
            "day":         f"D{int(g.grade_hours // 24) + 1}",
            "filepath":    str(path),
        })
        if i % 500 == 0 or i == len(grades):
            log.info(f"  {i}/{len(grades)} embryos")

    if not_found:
        log.warning(f"{len(not_found)} embryos have no focal-depth-{FOCAL_DEPTH} frames in "
                    f"{SCOPE_DATA_ROOT} - skipped: {not_found[:20]}{' ...' if len(not_found) > 20 else ''}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation_file", default=str(SCOPE_ANNOTATION_FILE))
    parser.add_argument("--output_dir", default=str(SCOPE_GRADE_DIR))
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help="Dataset folder name under uncropped_224/ (eval_segmenter.py keeps it under crops/<config>/)")
    parser.add_argument("--late_gap", type=float, default=2.0,
                        help="Mark frames more than this many hours from GRADE_D5_HOURS as timing=late")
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
