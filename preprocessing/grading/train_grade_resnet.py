"""
ResNet-18 baseline for train_grade_probe_FEMI: the same pipeline-fair experiment
(same patient folds, validation patients, truth and report), but with an
ImageNet-pretrained ResNet-18 fine-tuned end to end on each config's own
Scope2022 crops instead of a probe on frozen FEMI features.

Writes folds.csv, training_log.csv, preds/{dataset}__{model}__{config}.csv and
fold_models/{model}_{config}_fold{k}.pt (cached together; --overwrite retrains) and the
scope2022/, wcm2019/ reports to {output_dir} (or --report_dir, e.g. to compare a subset of
configs without replacing the main report while reusing the cached models). The fold models let new frames of a
Scope2022 embryo be scored by the model that never saw its patient.
--gpus 0,1,3 runs one worker per GPU, with the configs dealt round-robin.

Training is deterministic: the same --seed, data, library versions and GPU model give
bit-identical weights and predictions (cuDNN autotuning off, deterministic kernels only;
see make_deterministic). A different seed still gives a different model.

Run from preprocessing/ (needs torchvision), after train_grade_probe_FEMI's prerequisites:
    python -m grading.train_grade_resnet --gpus 0,1,3
    python -m grading.train_grade_resnet --gpus 0 --configs A,C --models bs,te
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

# cuBLAS needs a fixed workspace for deterministic matrix products; it is read when
# CUDA starts, so set it before any CUDA call (spawned workers inherit it).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from config import OUTPUTS_DIR, PREPROCESSING_DIR
from embeddings.extract_embedding import discover_crops
from grading.infer_grade_FEMI import GRADE_LABELS, load_truth, report_comparison
from grading.train_grade_probe_FEMI import (DATASETS, TRAIN_DATASET, labeled_rows, patient_folds,
                                            validation_mask)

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
        # Two flips and a transpose cover all 8 rotations / reflections of a square crop.
        n = x.shape[0]
        flips = torch.rand(3, n, generator=generator).to(x.device) < 0.5
        x = torch.where(flips[0, :, None, None, None], x.flip(3), x)
        x = torch.where(flips[1, :, None, None, None], x.flip(2), x)
        x = torch.where(flips[2, :, None, None, None], x.transpose(2, 3), x)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


# ── Model ─────────────────────────────────────────────────────────────────

def make_deterministic() -> None:
    """Same seed -> same model. cudnn.benchmark picks convolution algorithms by timing,
    and several cuDNN / CUDA kernels sum gradients in whatever order threads finish;
    both make reruns drift apart. Forbid them (an op without a deterministic version
    then raises instead of silently differing)."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


class GlobalAvgPool(torch.nn.Module):
    """ResNet's AdaptiveAvgPool2d(1) as a plain mean: the same output, but its
    backward pass is deterministic on CUDA (adaptive pooling's is not)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3), keepdim=True)


def new_resnet18(device: torch.device) -> torch.nn.Module:
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.avgpool = GlobalAvgPool()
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
    validation loss (unlike the probe, no refit on train + val afterwards).
    Returns (model, best epoch, val loss, val AUC)."""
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


def fold_model_path(out: Path, model: str, config: str, fold: int) -> Path:
    return out / "fold_models" / f"{model}_{config}_fold{fold}.pt"


def done(out: Path, model: str, config: str, n_folds: int) -> bool:
    return (all(pred_path(out, name, model, config).exists() for name in DATASETS)
            and all(fold_model_path(out, model, config, k).exists() for k in range(n_folds)))


def run_worker(configs: list[str], models: list[str], args, device: torch.device) -> None:
    out = Path(args.output_dir)
    folds = pd.read_csv(out / "folds.csv", dtype={"embryo_id": str, "patient_id": str})
    truth = {name: load_truth(spec["annotation_file"], spec["id_col"], spec["grade_col"],
                              spec["day_col"], spec["missing_day"]) for name, spec in DATASETS.items()}
    make_deterministic()

    for config in configs:
        todo = [m for m in models if args.overwrite or not done(out, m, config, args.n_folds)]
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
                fold_model_path(out, model_name, config, k).parent.mkdir(exist_ok=True)
                torch.save(net.state_dict(), fold_model_path(out, model_name, config, k))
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
    parser.add_argument("--output_dir", default=str(OUTPUTS_DIR / "grade_resnet"))
    parser.add_argument("--report_dir", default=None,
                        help="Write the scope2022/, wcm2019/ reports here instead of --output_dir")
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

    todo = [c for c in configs if args.overwrite or not all(done(out, m, c, args.n_folds) for m in models)]
    gpus = [g.strip() for g in args.gpus.split(",")]
    if len(gpus) == 1 or len(todo) <= 1:
        run_worker(todo, models, args, torch.device(f"cuda:{gpus[0]}"))
    else:
        workers = []
        for i, gpu in enumerate(gpus):
            assigned = todo[i::len(gpus)]
            if not assigned:
                continue
            cmd = [sys.executable, "-m", "grading.train_grade_resnet", "--worker",
                   "--configs", ",".join(assigned), "--models", ",".join(models),
                   "--output_dir", str(out), "--n_folds", str(args.n_folds), "--seed", str(args.seed),
                   "--max_epochs", str(args.max_epochs), "--patience", str(args.patience),
                   "--batch_size", str(args.batch_size), "--lr", str(args.lr),
                   "--weight_decay", str(args.weight_decay)] + (["--overwrite"] if args.overwrite else [])
            log_file = open(out / f"worker_gpu{gpu}.log", "w")
            log.info(f"GPU {gpu}: configs {assigned} (log: {log_file.name})")
            workers.append((gpu, subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT,
                                                  cwd=PREPROCESSING_DIR,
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
        report_comparison(preds, configs, args.threshold, truth, Path(args.report_dir or out) / name,
                          f"ResNet-18 · {spec['title']}")
