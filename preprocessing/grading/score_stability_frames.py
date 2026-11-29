"""
score_stability_frames.py
-------------------------
P(poor) for the neighbor frames of each graded Scope2022 embryo (other focal
depths, adjacent time points; frames.build_stability_frames), from every
pipeline config's crops. Each frame is scored by the fold model that never saw
its patient - the FEMI probe's (grading.train_grade_probe_FEMI) and ResNet-18's
(grading.train_grade_resnet) - so the scores are comparable with the graded
frame's out-of-fold prediction.

Run from preprocessing/ with the FEMI environment, after the frames are cropped
(segmentation.eval_segmenter --mode crops ... --output-dir outputs/scope2022_stability)
and both training scripts have saved their fold models:
    python -m grading.score_stability_frames
    python -m grading.score_stability_frames --models probe --configs A,C

Outputs in {stability_dir} (default outputs/scope2022_stability):
    femi_patchmean_embeddings/{config}/   cached FEMI embeddings of the crops
    stability_predictions.csv             model, grade, config, dataset (variant), image,
                                          embryo_id, fold, p_poor
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from config import FEMI_CKPT, OUTPUTS_DIR
from grading.train_grade_probe_FEMI import load_embeddings
from grading.train_grade_resnet import fold_model_path, load_crops, new_resnet18, predict

DEFAULT_STABILITY_DIR = OUTPUTS_DIR / "scope2022_stability"
PROBE_DIR, RESNET_DIR = OUTPUTS_DIR / "grade_probe", OUTPUTS_DIR / "grade_resnet"
GRADES = ("icm", "te", "bs")

log = logging.getLogger(__name__)


def keys_frame(index: pd.MultiIndex, folds: pd.Series) -> pd.DataFrame:
    rows = index.to_frame(index=False)
    rows["embryo_id"] = rows["image"].str.split("_").str[0]
    rows["fold"] = rows["embryo_id"].map(folds)
    return rows


def score_probe(stability_dir: Path, configs: list[str], folds: pd.Series, n_folds: int, args) -> pd.DataFrame:
    emb = load_embeddings(stability_dir / "crops", configs, args, [None])
    out = []
    for config in configs:
        rows = keys_frame(emb[config].index, folds)
        X = np.stack(emb[config].to_numpy())
        for grade in GRADES:
            p = np.full(len(rows), np.nan)
            for k in range(n_folds):
                mask = (rows["fold"] == k).to_numpy()
                probe = joblib.load(PROBE_DIR / "fold_models" / f"{grade}_{config}_fold{k}.joblib")
                p[mask] = probe.predict_proba(X[mask])[:, 1]
            out.append(rows.assign(model="probe", grade=grade, config=config, p_poor=p))
        log.info(f"[probe/{config}] scored {len(rows)} frames")
    return pd.concat(out, ignore_index=True)


def score_resnet(stability_dir: Path, configs: list[str], folds: pd.Series, n_folds: int,
                 device: torch.device, batch_size: int) -> pd.DataFrame:
    out = []
    for config in configs:
        keys, images = load_crops(stability_dir / "crops", config, device)
        rows = keys_frame(keys, folds)
        for grade in GRADES:
            p = np.full(len(rows), np.nan)
            for k in range(n_folds):
                idx = np.flatnonzero((rows["fold"] == k).to_numpy())
                net = new_resnet18(device)
                net.load_state_dict(torch.load(fold_model_path(RESNET_DIR, grade, config, k), map_location=device))
                p[idx] = predict(net, images[torch.from_numpy(idx).to(device)], batch_size)
                del net
            out.append(rows.assign(model="resnet", grade=grade, config=config, p_poor=p))
        log.info(f"[resnet/{config}] scored {len(rows)} frames")
        del images
        torch.cuda.empty_cache()
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stability_dir", default=str(DEFAULT_STABILITY_DIR))
    parser.add_argument("--configs", default="A,B,C")
    parser.add_argument("--models", default="probe,resnet")
    parser.add_argument("--femi_ckpt", default=str(FEMI_CKPT))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    stability_dir = Path(args.stability_dir)
    configs = args.configs.split(",")
    folds_df = pd.read_csv(PROBE_DIR / "folds.csv", dtype={"embryo_id": str})
    folds = folds_df.set_index("embryo_id")["fold"]
    n_folds = folds_df["fold"].nunique()

    scores = []
    if "probe" in args.models:
        scores.append(score_probe(stability_dir, configs, folds, n_folds, args))
    if "resnet" in args.models:
        scores.append(score_resnet(stability_dir, configs, folds, n_folds, torch.device(args.device),
                                   args.batch_size))
    scores = pd.concat(scores, ignore_index=True)
    if scores["fold"].isna().any():
        log.warning(f"{scores['fold'].isna().sum()} rows have no fold (embryo not in folds.csv) - left unscored")
    scores.to_csv(stability_dir / "stability_predictions.csv", index=False)
    log.info(f"Written {len(scores)} rows to {stability_dir / 'stability_predictions.csv'}")
