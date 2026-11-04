"""
train_grade_resnet.py
---------------------
ResNet-18 baseline for train_grade_probe_FEMI.py: the same pipeline-fair
experiment, with an ImageNet-pretrained ResNet-18 fine-tuned end to end on each
pipeline config's own Scope2022 crops instead of a probe on frozen FEMI features.

Same as the FEMI probe: the patient folds (patient_folds, same --seed), the
validation patients of each fold (validation_mask), the truth, and the
evaluation (infer_grade_FEMI.report_comparison). Every config also gets the same
initialization, batch order, augmentation and hyperparameters, so only the
crops differ. Grades: ICM, TE and BS (--models).

Model: ResNet-18 (torchvision, IMAGENET1K_V1), last layer -> 1 logit, BCE loss,
AdamW, fp16 autocast, random flips / transposes (the 8 rotations and
reflections of a square crop). Each fold trains on its training patients minus
the validation ones and keeps the epoch with the lowest validation loss (early
stopping; unlike the probe there is no refit on all training patients).
Images are 224x224 crops normalized with ImageNet mean / std, kept on the GPU.

Multi-GPU: --gpus 0,1,3 runs one worker process per GPU, with the configs dealt
round-robin; each worker trains its configs' folds one after another.

Run from preprocessing/ with the FEMI environment (needs torchvision), after
train_grade_probe_FEMI.py's prerequisites:
    python train_grade_resnet.py --gpus 0,1,3
    python train_grade_resnet.py --gpus 0 --configs A,C --models bs,te

Outputs in {output_dir}:
    folds.csv                       embryo_id, patient_id, fold (Scope2022)
    training_log.csv                per model, config, fold: best epoch, val loss / AUC
    preds/{dataset}__{model}__{config}.csv   per-image probabilities (reused on rerun;
                                    --overwrite to retrain)
    worker_gpu{N}.log               worker output with several --gpus
    scope2022/, wcm2019/            infer_grade_FEMI.py's comparison: predictions.csv,
                                    disagreements.csv, summary.csv, per_config.csv, plots
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from extract_embedding_FEMI import discover_crops
from infer_grade_FEMI import GRADE_LABELS, load_truth, report_comparison
from train_grade_probe_FEMI import (DATASETS, TRAIN_DATASET, labeled_rows, patient_folds,
                                    validation_mask)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "grade_resnet_output"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

log = logging.getLogger(__name__)


# ── Data ──────────────────────────────────────────────────────────────────

def load_crops(crops_dir: Path, config: str, device: torch.device) -> tuple[pd.MultiIndex, torch.Tensor]:
    """(dataset, image) keys and the config's crops as a uint8 (N, 3, 224, 224) GPU tensor."""
    meta = discover_crops(crops_dir, [config])
    images = np.empty((len(meta), 3, 224, 224), dtype=np.uint8)
    for i, path in enumerate(meta["filepath"]):
        with Image.open(path) as img:
            img = img.convert("RGB")
            if img.size != (224, 224):
                img = img.resize((224, 224), Image.BILINEAR)
            images[i] = np.asarray(img).transpose(2, 0, 1)
    keys = pd.MultiIndex.from_frame(meta[["dataset", "image"]])
    return keys, torch.from_numpy(images).to(device)


def to_input(batch: torch.Tensor, augment: bool, generator: torch.Generator | None = None) -> torch.Tensor:
    """uint8 batch -> normalized float, randomly flipped / transposed if `augment`."""
    x = batch.float().div_(255)
    if augment:
        n = x.shape[0]
        flips = torch.rand(3, n, generator=generator).to(x.device) < 0.5
        x = torch.where(flips[0, :, None, None, None], x.flip(3), x)
        x = torch.where(flips[1, :, None, None, None], x.flip(2), x)
        x = torch.where(flips[2, :, None, None, None], x.transpose(2, 3), x)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


# ── Model ─────────────────────────────────────────────────────────────────

def new_resnet18(device: torch.device) -> torch.nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model.to(device, memory_format=torch.channels_last)


@torch.no_grad()
def predict(model: torch.nn.Module, images: torch.Tensor, batch_size: int) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(images), batch_size):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(to_input(images[start:start + batch_size], augment=False))
        probs.append(torch.sigmoid(logits.float()).squeeze(1).cpu().numpy())
    return np.concatenate(probs)


def train_fold(images: torch.Tensor, y: np.ndarray, train: np.ndarray, val: np.ndarray,
               seed: int, args, device: torch.device):
    """Fine-tune a fresh ResNet-18 on images[train]; keep the epoch with the lowest
    validation loss. Returns (model, best epoch, val loss, val AUC)."""
    from sklearn.metrics import log_loss, roc_auc_score

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = new_resnet18(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler()
    criterion = torch.nn.BCEWithLogitsLoss()
    train_idx = torch.from_numpy(np.flatnonzero(train))
    y_all = torch.from_numpy(y.astype(np.float32)).to(device)
    val_images, y_val = images[torch.from_numpy(np.flatnonzero(val)).to(device)], y[val]

    best = (np.inf, 0, np.nan, None)   # val loss, epoch, val AUC, weights
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=generator)].to(device)
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(to_input(images[idx], augment=True, generator=generator)).squeeze(1)
                loss = criterion(logits.float(), y_all[idx])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        p = predict(model, val_images, args.batch_size)
        val_loss, val_auc = log_loss(y_val, p, labels=[0, 1]), roc_auc_score(y_val, p)
        if val_loss < best[0]:
            best = (val_loss, epoch, val_auc, copy.deepcopy(model.state_dict()))
        elif epoch - best[1] >= args.patience:
            break
    model.load_state_dict(best[3])
    return model, best[1], best[0], best[2]


# ── Worker: train every fold of some configs ──────────────────────────────

def pred_path(out: Path, dataset: str, model: str, config: str) -> Path:
    return out / "preds" / f"{dataset}__{model}__{config}.csv"


def done(out: Path, model: str, config: str) -> bool:
    return all(pred_path(out, name, model, config).exists() for name in DATASETS)


def run_worker(configs: list[str], models: list[str], args, device: torch.device) -> None:
    out = Path(args.output_dir)
    folds = pd.read_csv(out / "folds.csv", dtype={"embryo_id": str, "patient_id": str})
    truth = {name: load_truth(spec["annotation_file"], spec["id_col"], spec["grade_col"],
                              spec["day_col"], spec["missing_day"]) for name, spec in DATASETS.items()}
    torch.backends.cudnn.benchmark = True

    for config in configs:
        todo = [m for m in models if args.overwrite or not done(out, m, config)]
        if not todo:
            log.info(f"[{config}] predictions exist for {models} - skipping (--overwrite to retrain)")
            continue
        crops = {name: load_crops(Path(spec["crops_dir"]), config, device) for name, spec in DATASETS.items()}
        log.info(f"[{config}] loaded " + ", ".join(f"{len(k)} {n} crops" for n, (k, _) in crops.items()))
        keys, images = crops[TRAIN_DATASET]
        position = pd.Series(np.arange(len(keys)), index=keys)

        for model_name in todo:
            rows = labeled_rows(keys, truth[TRAIN_DATASET], model_name).merge(folds, on="embryo_id")
            rows_images = images[torch.from_numpy(
                position.loc[pd.MultiIndex.from_frame(rows[["dataset", "image"]])].to_numpy()).to(device)]
            y, groups, fold = rows["poor"].to_numpy(), rows["patient_id"].to_numpy(), rows["fold"].to_numpy()
            oof = np.full(len(rows), np.nan)
            ext_probs = {name: [] for name in DATASETS if name != TRAIN_DATASET}
            log_rows = []
            for k in range(args.n_folds):
                test = fold == k
                val = np.zeros(len(rows), dtype=bool)
                val[~test] = validation_mask(groups[~test], args.seed + k)
                net, epoch, val_loss, val_auc = train_fold(rows_images, y, ~test & ~val, val,
                                                           args.seed + k, args, device)
                oof[test] = predict(net, rows_images[torch.from_numpy(np.flatnonzero(test)).to(device)],
                                    args.batch_size)
                for name in ext_probs:
                    ext_probs[name].append(predict(net, crops[name][1], args.batch_size))
                log_rows.append({"model": model_name, "config": config, "fold": k,
                                 "n_train": int((~test & ~val).sum()), "n_val": int(val.sum()),
                                 "n_test": int(test.sum()), "best_epoch": epoch,
                                 "val_log_loss": round(val_loss, 4), "val_auc": round(val_auc, 4)})
                log.info(f"[{model_name}/{config}] fold {k}: best epoch {epoch}, val AUC {val_auc:.3f}")
                del net
                torch.cuda.empty_cache()

            (out / "preds").mkdir(parents=True, exist_ok=True)
            rows[["dataset", "image"]].assign(model=model_name, config=config, p_poor=oof) \
                .to_csv(pred_path(out, TRAIN_DATASET, model_name, config), index=False)
            for name, probs in ext_probs.items():
                ext_keys = crops[name][0]
                pd.DataFrame({"dataset": ext_keys.get_level_values(0), "image": ext_keys.get_level_values(1),
                              "model": model_name, "config": config, "p_poor": np.mean(probs, axis=0)}) \
                    .to_csv(pred_path(out, name, model_name, config), index=False)
            pd.DataFrame(log_rows).to_csv(out / "preds" / f"training_log__{model_name}__{config}.csv",
                                          index=False)
        del crops, images
        torch.cuda.empty_cache()


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=None,
                        help="Comma-separated subset of configs, e.g. A,C (default: every config folder)")
    parser.add_argument("--models", default="icm,te,bs",
                        help=f"Comma-separated grades to train, from {list(GRADE_LABELS)} (default: %(default)s)")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--gpus", default="0",
                        help="Comma-separated GPU ids; several run one worker per GPU (default: %(default)s)")
    parser.add_argument("--n_folds", type=int, default=5, help="Patient folds; each trains on the rest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="p_poor at or above which an image counts as poor")
    parser.add_argument("--max_epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4,
                        help="Stop after this many epochs without a lower validation loss")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",")]
    unknown = sorted(set(models) - set(GRADE_LABELS))
    if unknown:
        sys.exit(f"ERROR: unknown model(s) {unknown}; choose from {list(GRADE_LABELS)}")
    if not torch.cuda.is_available():
        sys.exit("ERROR: no CUDA device available")

    if args.worker:   # spawned below with CUDA_VISIBLE_DEVICES set to one GPU
        run_worker(args.configs.split(","), models, args, torch.device("cuda:0"))
        sys.exit(0)

    wanted = [c.strip() for c in args.configs.split(",")] if args.configs else None
    configs = sorted(set.intersection(*(set(discover_crops(Path(s["crops_dir"]), wanted)["config"])
                                        for s in DATASETS.values())))
    if len(configs) < 2:
        sys.exit(f"ERROR: need at least two configs present in every dataset, found {configs}")
    log.info(f"Comparing configs {configs} with models {models}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = DATASETS[TRAIN_DATASET]
    truth = load_truth(spec["annotation_file"], spec["id_col"], spec["grade_col"], spec["day_col"],
                       spec["missing_day"])
    keys = pd.MultiIndex.from_frame(discover_crops(Path(spec["crops_dir"]), [configs[0]])[["dataset", "image"]])
    labeled = pd.concat([labeled_rows(keys, truth, m) for m in models])
    folds = patient_folds(labeled["embryo_id"], spec["annotation_file"], args.n_folds, args.seed)
    folds.to_csv(out / "folds.csv", index=False)
    log.info(f"{len(folds)} {TRAIN_DATASET} embryos from {folds['patient_id'].nunique()} patients "
             f"in {args.n_folds} folds")

    todo = [c for c in configs if args.overwrite or not all(done(out, m, c) for m in models)]
    gpus = [g.strip() for g in args.gpus.split(",")]
    if len(gpus) == 1 or len(todo) <= 1:
        run_worker(todo, models, args, torch.device(f"cuda:{gpus[0]}"))
    else:
        workers = []
        for i, gpu in enumerate(gpus):
            assigned = todo[i::len(gpus)]
            if not assigned:
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--configs", ",".join(assigned), "--models", ",".join(models),
                   "--output_dir", str(out), "--n_folds", str(args.n_folds), "--seed", str(args.seed),
                   "--max_epochs", str(args.max_epochs), "--patience", str(args.patience),
                   "--batch_size", str(args.batch_size), "--lr", str(args.lr),
                   "--weight_decay", str(args.weight_decay)] + (["--overwrite"] if args.overwrite else [])
            log_file = open(out / f"worker_gpu{gpu}.log", "w")
            log.info(f"GPU {gpu}: configs {assigned} (log: {log_file.name})")
            workers.append((gpu, subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT,
                                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}),
                            log_file))
        failed = []
        for gpu, proc, log_file in workers:
            if proc.wait() != 0:
                failed.append(gpu)
            log_file.close()
        if failed:
            sys.exit(f"ERROR: worker(s) on GPU {failed} failed - see {out}/worker_gpu*.log")

    pd.concat([pd.read_csv(p) for p in sorted((out / "preds").glob("training_log__*.csv"))]) \
        .to_csv(out / "training_log.csv", index=False)
    for name, spec in DATASETS.items():
        preds = pd.concat([pd.read_csv(pred_path(out, name, m, c)) for m in models for c in configs],
                          ignore_index=True)
        truth = load_truth(spec["annotation_file"], spec["id_col"], spec["grade_col"], spec["day_col"],
                           spec["missing_day"])
        log.info(f"===== {name} ({'held-out folds' if name == TRAIN_DATASET else 'external'}) =====")
        report_comparison(preds, configs, args.threshold, truth, out / name,
                          f"ResNet-18 · {spec['title']}")
