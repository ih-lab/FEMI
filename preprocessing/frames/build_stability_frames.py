"""
build_stability_frames.py
-------------------------
Neighbors of each graded Scope2022 frame, to test whether a crop pipeline gives
stable crops and P(poor) for the same embryo:
    focal_m60 ... focal_p60   the same time point at focal depth -60, -30, -15,
                              +15, +30, +60 (the graded frame is focal depth 0)
    time_m1, time_p1          the previous / next time point (~20 min) at focal 0
The grade applies to all of them, so they also give an accuracy-by-focal-depth
stress test (blurrier planes are harder to segment). Source folders are only read.

Run from preprocessing/ with the FEMI environment, after build_scope_grade_frames:
    python -m frames.build_stability_frames
    python -m frames.build_stability_frames --focal_offsets 15,30 --time_offsets 1

Outputs in {output_dir} (default outputs/scope2022_stability):
    uncropped_224/{variant}/{image}   the frames resized to 224x224, one folder per
                                      variant (crop them with segmentation.eval_segmenter)
    stability_frames.csv              one row per frame: variant, image, embryo_id,
                                      graded image, focal, index offset, time
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import pandas as pd

from config import OUTPUTS_DIR, SCOPE_DATA_ROOT, SCOPE_GRADE_DIR
from frames.build_grade_frames import write_frames
from frames.build_scope_grade_frames import FILENAME_RE

DEFAULT_OUTPUT_DIR = OUTPUTS_DIR / "scope2022_stability"

log = logging.getLogger(__name__)


def variant_name(kind: str, offset: int) -> str:
    return f"{kind}_{'m' if offset < 0 else 'p'}{abs(offset)}"


def neighbors(graded: pd.DataFrame, focal_offsets: list[int], time_offsets: list[int]) -> pd.DataFrame:
    """Rows of every neighbor frame found on disk. Same-time focal planes share
    the graded frame's time string; other time points come from a folder listing."""
    rows, missing = [], 0
    for i, g in enumerate(graded.itertuples(index=False), 1):
        m = FILENAME_RE.match(g.image)
        eid, index, time = m.group("embryo_id"), int(m.group("index")), m.group("time")
        folder = Path(SCOPE_DATA_ROOT) / eid
        for f in focal_offsets:
            name = f"{eid}_{index}_{f}_{time}.jpg"
            if (folder / name).exists():
                rows.append({"variant": variant_name("focal", f), "image": name, "filepath": str(folder / name),
                             "embryo_id": eid, "graded_image": g.image, "focal": f, "index_offset": 0,
                             "time_hpi": float(time)})
            else:
                missing += 1
        if time_offsets:
            by_index = {}
            for entry in os.scandir(folder):
                n = FILENAME_RE.match(entry.name)
                if n and int(n.group("focal")) == 0:
                    by_index[int(n.group("index"))] = entry.name
            for t in time_offsets:
                name = by_index.get(index + t)
                if name is None:
                    missing += 1
                    continue
                rows.append({"variant": variant_name("time", t), "image": name, "filepath": str(folder / name),
                             "embryo_id": eid, "graded_image": g.image, "focal": 0, "index_offset": t,
                             "time_hpi": float(FILENAME_RE.match(name).group("time"))})
        if i % 1000 == 0 or i == len(graded):
            log.info(f"  {i}/{len(graded)} embryos, {len(rows)} frames ({missing} not on disk)")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--focal_offsets", default="-60,-30,-15,15,30,60",
                        help="Focal depths to take at the graded time point (Scope2022 steps of 15)")
    parser.add_argument("--time_offsets", default="-1,1", help="Time-point offsets at focal depth 0")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    graded = pd.read_csv(SCOPE_GRADE_DIR / "grade_labels.csv", dtype={"embryo_id": str})
    focal = [int(f) for f in args.focal_offsets.split(",") if f]
    times = [int(t) for t in args.time_offsets.split(",") if t]
    frames = neighbors(graded, focal, times)
    out = Path(args.output_dir)
    for variant, rows in frames.groupby("variant"):
        write_frames(rows.to_dict("records"), out, variant)
    frames.drop(columns="filepath").to_csv(out / "stability_frames.csv", index=False)
    log.info(f"{len(frames)} frames of {frames['embryo_id'].nunique()} embryos: "
             f"{frames['variant'].value_counts().sort_index().to_dict()} -> {out}")
