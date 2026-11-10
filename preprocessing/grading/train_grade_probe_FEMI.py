"""
Pipeline-fair FEMI grade probes: one linear probe per crop pipeline config and
grade (ICM, TE, BS), each trained on that config's own Scope2022 crops.

The FEMI encoder is frozen and shared, and every config gets the same folds and
hyperparameter search, so only the crops differ. Configs are compared on held-out
Scope2022 embryos (out-of-fold) and on the WCM 2019 embryos (external), with
infer_grade_FEMI's report (predictions.csv, summary.csv, per_config.csv, plots)
in {output_dir}/scope2022/ and wcm2019/, plus folds.csv and model_selection.csv.
Each fold's probe is saved to {output_dir}/fold_models/{grade}_{config}_fold{k}.joblib,
so new frames of a Scope2022 embryo can be scored by the probe that never saw its
patient (grading.score_stability_frames).

Run from preprocessing/ after frames.build_scope_grade_frames and
segmentation.eval_segmenter --mode crops for both datasets:
    python -m grading.train_grade_probe_FEMI
    python -m grading.train_grade_probe_FEMI --configs A,C --models bs,te
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from config import (ANNOTATION_FILE, FEMI_CKPT, OUTPUTS_DIR, SCOPE_ANNOTATION_FILE,
                    SCOPE_GRADE_DIR, WCM_GRADE_DIR)
from embeddings.extract_embedding import (FEMIEncoder, discover_crops, extract,
                                               load_config_embeddings, saved_embeddings_path)
from grading.infer_grade_FEMI import GRADE_LABELS, load_truth, report_comparison

# Training / held-out dataset and external dataset, with load_truth() arguments
# and the subtitle of their accuracy plot.
TRAIN_DATASET = "scope2022"
DATASETS = {
    "scope2022": {"crops_dir": SCOPE_GRADE_DIR / "crops",
                  "annotation_file": SCOPE_ANNOTATION_FILE, "id_col": "Subject No",
                  "grade_col": "GRADE_D5", "day_col": "CRYO_DAY", "missing_day": "none",
                  "title": "held-out Scope2022 (out-of-fold)"},
    "wcm2019":   {"crops_dir": WCM_GRADE_DIR / "crops",
                  "annotation_file": ANNOTATION_FILE, "id_col": "SUBJECT_NO",
                  "grade_col": "GRADE", "day_col": "CRYO", "missing_day": "day5",
                  "title": "WCM 2019 (external)"},
}
PATIENT_COL = "Patient Id"
C_GRID = (1e-3, 1e-2, 1e-1, 1.0)

log = logging.getLogger(__name__)


# ── Embeddings ────────────────────────────────────────────────────────────

class FEMIPatchMeanEncoder(FEMIEncoder):
    """FEMIEncoder pooled like the downstream heads in pytorch-downstream-prediction-models.py:
    mean of the patch tokens, not [CLS]."""

    @torch.no_grad()
    def get_embeddings(self, batch: torch.Tensor) -> np.ndarray:
        batch = batch.to(self.device)
        noise = torch.arange(self.num_patches, dtype=torch.float32, device=self.device)
        noise = noise.expand(batch.shape[0], -1)
        hidden = self.model(pixel_values=batch, noise=noise).last_hidden_state
        return hidden[:, 1:].mean(dim=1).cpu().numpy()


def load_embeddings(crops_dir: Path, configs: list[str] | None, args,
                    encoder: list) -> dict[str, pd.Series]:
    """config -> embeddings keyed by (dataset, image), extracted once and cached
    next to the crops folder. `encoder` is a one-item list holding the lazily
    loaded FEMIPatchMeanEncoder, shared across datasets."""
    emb_dir = crops_dir.parent / "femi_patchmean_embeddings"
    meta_all = discover_crops(crops_dir, configs)
    if meta_all.empty:
        sys.exit(f"ERROR: no cropped images found under {crops_dir}")
    out = {}
    for config, meta in meta_all.groupby("config", sort=True):
        if saved_embeddings_path(emb_dir / config) is None:
            if encoder[0] is None:
                encoder[0] = FEMIPatchMeanEncoder(args.femi_ckpt, device=args.device)
                log.info(f"Loaded FEMI encoder from {args.femi_ckpt} on {args.device}")
            extract(encoder[0], config, meta.reset_index(drop=True), str(emb_dir),
                    batch_size=args.batch_size, num_workers=args.num_workers)
        out[config] = load_config_embeddings(str(emb_dir), config)
    return out


def labeled_rows(keys: pd.MultiIndex, truth: pd.DataFrame, model: str) -> pd.DataFrame:
    """(dataset, image) rows with truth for `model`: embryo_id and 0/1 poor label."""
    col, cutoff = GRADE_LABELS[model]
    rows = pd.DataFrame({"dataset": keys.get_level_values(0), "image": keys.get_level_values(1)})
    rows["embryo_id"] = rows["image"].str.split("_").str[0]
    rows["score"] = rows["embryo_id"].map(truth[col])
    rows = rows.dropna(subset=["score"]).reset_index(drop=True)
    rows["poor"] = (rows["score"] >= cutoff).astype(int)
    return rows


# ── Splits and probe ──────────────────────────────────────────────────────

def patient_folds(embryo_ids: pd.Series, annotation_file: str, n_folds: int, seed: int) -> pd.DataFrame:
    """embryo_id, patient_id, fold: patients shuffled and dealt round-robin into folds,
    so embryos of one patient never straddle train and test."""
    patients = pd.read_csv(annotation_file, usecols=[PATIENT_COL, DATASETS[TRAIN_DATASET]["id_col"]],
                           dtype=str).set_index(DATASETS[TRAIN_DATASET]["id_col"])[PATIENT_COL]
    folds = pd.DataFrame({"embryo_id": sorted(set(embryo_ids))})
    folds["patient_id"] = folds["embryo_id"].map(patients)
    if folds["patient_id"].isna().any():
        sys.exit(f"ERROR: {folds['patient_id'].isna().sum()} embryos have no {PATIENT_COL}")
    unique = np.array(sorted(folds["patient_id"].unique()))
    np.random.default_rng(seed).shuffle(unique)
    fold_of = {p: i % n_folds for i, p in enumerate(unique)}
    folds["fold"] = folds["patient_id"].map(fold_of)
    return folds


def make_probe(C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def validation_mask(groups: np.ndarray, seed: int) -> np.ndarray:
    """Rows of a random 1/8 of the training patients, held out for validation."""
    patients = np.unique(groups)
    val_patients = np.random.default_rng(seed).choice(patients, size=max(1, len(patients) // 8),
                                                      replace=False)
    return np.isin(groups, val_patients)


def fit_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int):
    """Pick C on a held-out 1/8 of the training patients by log loss, then refit on
    all of them. Returns (probe, C, val log loss, val AUC)."""
    from sklearn.metrics import log_loss, roc_auc_score

    val = validation_mask(groups, seed)
    scores = {}
    for C in C_GRID:
        p = make_probe(C).fit(X[~val], y[~val]).predict_proba(X[val])[:, 1]
        scores[C] = (log_loss(y[val], p), roc_auc_score(y[val], p))
    best = min(scores, key=lambda C: scores[C][0])
    return make_probe(best).fit(X, y), best, *scores[best]


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=None,
                        help="Comma-separated subset of configs, e.g. A,C (default: every config folder)")
    parser.add_argument("--models", default="icm,te,bs",
                        help=f"Comma-separated grades to train, from {list(GRADE_LABELS)} (default: %(default)s)")
    parser.add_argument("--output_dir", default=str(OUTPUTS_DIR / "grade_probe"))
    parser.add_argument("--femi_ckpt", default=str(FEMI_CKPT),
                        help="PyTorch FEMI checkpoint folder (Hugging Face ViT-MAE format)")
    parser.add_argument("--n_folds", type=int, default=5, help="Patient folds; each trains on the rest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="p_poor at or above which an image counts as poor")
    parser.add_argument("--batch_size",  type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    unknown = sorted(set(models) - set(GRADE_LABELS))
    if unknown:
        sys.exit(f"ERROR: unknown model(s) {unknown}; choose from {list(GRADE_LABELS)}")
    wanted = [c.strip() for c in args.configs.split(",")] if args.configs else None

    encoder = [None]
    embeddings, truths = {}, {}
    for name, spec in DATASETS.items():
        embeddings[name] = load_embeddings(Path(spec["crops_dir"]), wanted, args, encoder)
        truths[name] = load_truth(spec["annotation_file"], spec["id_col"], spec["grade_col"],
                                  spec["day_col"], spec["missing_day"])
    configs = sorted(set.intersection(*(set(e) for e in embeddings.values())))
    if len(configs) < 2:
        sys.exit(f"ERROR: need at least two configs present in every dataset, found {configs}")
    log.info(f"Comparing configs {configs} with models {models}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_emb = embeddings[TRAIN_DATASET]
    keys = train_emb[configs[0]].index
    for c in configs[1:]:
        if not train_emb[c].index.sort_values().equals(keys.sort_values()):
            sys.exit(f"ERROR: configs {configs[0]} and {c} have different {TRAIN_DATASET} images")

    # One patient split for every model and config.
    all_labeled = pd.concat([labeled_rows(keys, truths[TRAIN_DATASET], m) for m in models])
    folds = patient_folds(all_labeled["embryo_id"], DATASETS[TRAIN_DATASET]["annotation_file"],
                          args.n_folds, args.seed)
    folds.to_csv(out / "folds.csv", index=False)
    log.info(f"{len(folds)} {TRAIN_DATASET} embryos from {folds['patient_id'].nunique()} patients "
             f"in {args.n_folds} folds: {folds['fold'].value_counts().sort_index().to_dict()} embryos")

    preds = {name: [] for name in DATASETS}
    selection = []
    for model in models:
        rows = labeled_rows(keys, truths[TRAIN_DATASET], model).merge(folds, on="embryo_id")
        y = rows["poor"].to_numpy()
        groups = rows["patient_id"].to_numpy()
        index = pd.MultiIndex.from_frame(rows[["dataset", "image"]])
        for config in configs:
            X = np.stack(train_emb[config].loc[index].to_numpy())
            ext = {name: embeddings[name][config] for name in DATASETS if name != TRAIN_DATASET}
            oof = np.full(len(rows), np.nan)
            ext_probs = {name: [] for name in ext}
            # Each fold's probe predicts its own Scope2022 fold (one out-of-fold
            # prediction per embryo); WCM 2019 gets the mean of the fold probes.
            for k in range(args.n_folds):
                test = rows["fold"].to_numpy() == k
                probe, C, val_loss, val_auc = fit_probe(X[~test], y[~test], groups[~test], args.seed + k)
                oof[test] = probe.predict_proba(X[test])[:, 1]
                (out / "fold_models").mkdir(exist_ok=True)
                joblib.dump(probe, out / "fold_models" / f"{model}_{config}_fold{k}.joblib")
                for name, emb in ext.items():
                    ext_probs[name].append(probe.predict_proba(np.stack(emb.to_numpy()))[:, 1])
                selection.append({"model": model, "config": config, "fold": k, "n_train": int((~test).sum()),
                                  "n_test": int(test.sum()), "C": C, "val_log_loss": round(val_loss, 4),
                                  "val_auc": round(val_auc, 4)})
                log.info(f"[{model}/{config}] fold {k}: C={C}, val AUC {val_auc:.3f}")
            preds[TRAIN_DATASET].append(rows[["dataset", "image"]].assign(
                model=model, config=config, p_poor=oof))
            for name, emb in ext.items():
                preds[name].append(pd.DataFrame({
                    "model": model, "config": config, "dataset": emb.index.get_level_values(0),
                    "image": emb.index.get_level_values(1), "p_poor": np.mean(ext_probs[name], axis=0)}))

    pd.DataFrame(selection).to_csv(out / "model_selection.csv", index=False)
    for name in DATASETS:
        log.info(f"===== {name} ({'held-out folds' if name == TRAIN_DATASET else 'external'}) =====")
        report_comparison(pd.concat(preds[name], ignore_index=True), configs, args.threshold,
                          truths[name], out / name, f"FEMI probe · {DATASETS[name]['title']}")
