"""
[CLS] embeddings of each crop pipeline's crops, and how much they change between
pipelines (adapted from Shenni's extract_embeddings.py; inference only). --encoder
picks FEMI or DINOv2 (a general-purpose ViT, facebook/dinov2-large by default,
1024-dim like FEMI); DINOv2 weights download from the Hugging Face Hub on first use,
or pass a local copy with --dino_model (needs transformers >= 4.31).

Reads {crops_dir}/{config}/{dataset}/{image} and writes, per config,
{output_dir}/{config}/index.csv plus embeddings.npy and/or vectors.tsv + labels.tsv
(--save_format; the TSVs feed the Embedding Comparator). Then writes
pairwise_similarity.csv, summary.csv, similarity plots and a PCA of the embeddings across configs.
Configs with saved embeddings are skipped unless --overwrite.

Run from preprocessing/ (writes {femi,dino}_embeddings/ under outputs/wcm2019_grade):
    python -m embeddings.extract_embedding
    python -m embeddings.extract_embedding --encoder dino
    python -m embeddings.extract_embedding --configs A,C --overwrite
    python -m embeddings.extract_embedding --save_format both \\
        --labels_csv outputs/wcm2019_grade/grade_labels.csv
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import FEMI_CKPT, WCM_GRADE_DIR

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
SAVE_FORMATS = ("npy", "tsv", "both")
ENCODER_NAMES = {"femi": "FEMI", "dino": "DINOv2"}   # --encoder -> name in plots and logs
# ViT-L like FEMI; small / base / giant give 384 / 768 / 1536 dims.
DEFAULT_DINO_MODEL = "facebook/dinov2-large"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Dataset ───────────────────────────────────────────────────────────────

class FrameDataset(Dataset):
    """Loads frames from a list of filepaths and applies preprocessing."""

    def __init__(self, filepaths: list[str], preprocess):
        self.filepaths  = filepaths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx: int):
        path = self.filepaths[idx]
        try:
            img = Image.open(path).convert("RGB")
            return self.preprocess(img)
        except Exception as e:
            log.warning(f"Failed to load {path}: {e} — returning zeros")
            return torch.zeros(3, 224, 224)


def discover_crops(crops_dir: Path, configs: list[str] | None) -> pd.DataFrame:
    """One row per image under {crops_dir}/{config}/{dataset}/."""
    rows = []
    for config_dir in sorted(p for p in crops_dir.iterdir() if p.is_dir()):
        if configs and config_dir.name not in configs:
            continue
        for dataset_dir in sorted(p for p in config_dir.iterdir() if p.is_dir()):
            for img_path in sorted(dataset_dir.iterdir()):
                if img_path.suffix.lower() in IMAGE_EXTS:
                    rows.append({
                        "config": config_dir.name,
                        "dataset": dataset_dir.name,
                        "image": img_path.name,
                        "filepath": str(img_path),
                    })
    return pd.DataFrame(rows, columns=["config", "dataset", "image", "filepath"])


# ── Model ─────────────────────────────────────────────────────────────────

class FEMIEncoder:
    """FEMI's ViT-MAE encoder with the same input preprocessing as
    main_pretrain.py (224x224, [0, 1], ImageNet normalization)."""

    embed_dim = 1024
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        from transformers import ViTMAEModel

        self.device = device
        self.model = ViTMAEModel.from_pretrained(checkpoint_path, mask_ratio=0.0).to(device).eval()
        self.num_patches = self.model.embeddings.patch_embeddings.num_patches

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return torch.from_numpy(arr.transpose(2, 0, 1))

    @torch.no_grad()
    def get_embeddings(self, batch: torch.Tensor) -> np.ndarray:
        batch = batch.to(self.device)
        # mask_ratio=0 keeps every patch; a fixed noise keeps patch order deterministic
        noise = torch.arange(self.num_patches, dtype=torch.float32, device=self.device)
        noise = noise.expand(batch.shape[0], -1)
        hidden = self.model(pixel_values=batch, noise=noise).last_hidden_state
        return hidden[:, 0].cpu().numpy()


class DINOv2Encoder(FEMIEncoder):
    """DINOv2 with FEMIEncoder's preprocessing (ImageNet mean/std are also DINOv2's).
    224 is a multiple of DINOv2's 14-px patches; the model interpolates its position
    embeddings from the 518-px pretraining size. DINOv2's own processor (resize 256,
    center-crop 224) is not used: it would cut off the crop edges the pipelines
    differ on, so FEMI and DINOv2 would see different pixels."""

    def __init__(self, model_name: str, device: str = "cuda"):
        from transformers import Dinov2Model

        self.device = device
        self.model = Dinov2Model.from_pretrained(model_name).to(device).eval()
        self.embed_dim = self.model.config.hidden_size

    @torch.no_grad()
    def get_embeddings(self, batch: torch.Tensor) -> np.ndarray:
        # pooler_output is the layer-normed [CLS] token
        return self.model(pixel_values=batch.to(self.device)).pooler_output.cpu().numpy()


# ── Saving ────────────────────────────────────────────────────────────────

def load_label_suffixes(labels_csv: str, label_cols: list[str]) -> dict[str, str]:
    """image -> '|col=value|...' appended to its Embedding Comparator label."""
    table = pd.read_csv(labels_csv, dtype=str).fillna("NA")
    missing = [c for c in ["image", *label_cols] if c not in table.columns]
    if missing:
        sys.exit(f"ERROR: {labels_csv} has no column(s) {missing}")
    return {row["image"]: "".join(f"|{c}={row[c]}" for c in label_cols)
            for _, row in table.iterrows()}


def comparator_label(image: str, suffixes: dict[str, str] | None = None) -> str:
    """Embedding Comparator label: 10080161_0335_110.2_M_0.jpg -> 10080161_0335_110.2_M,
    plus the image's --labels_csv suffix if given (e.g. |grade=6BB|exp=6|icm=B|te=B).
    Labels must match across configs: the Comparator pairs objects by position."""
    stem = os.path.splitext(image)[0]
    return stem.rsplit("_", 1)[0] + (suffixes or {}).get(image, "")


def output_files(out_dir: Path, save_format: str) -> list[Path]:
    """Files a config's output folder holds for the given --save_format."""
    files = [out_dir / "index.csv"]
    if save_format in ("npy", "both"):
        files.append(out_dir / "embeddings.npy")
    if save_format in ("tsv", "both"):
        files += [out_dir / "vectors.tsv", out_dir / "labels.tsv"]
    return files


def saved_embeddings_path(out_dir: Path) -> Path | None:
    """Embeddings already on disk for a config, in either format."""
    for name in ("embeddings.npy", "vectors.tsv"):
        if (out_dir / name).exists() and (out_dir / "index.csv").exists():
            return out_dir / name
    return None


def load_saved_embeddings(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    return np.loadtxt(path, delimiter="\t", dtype=np.float32, ndmin=2)


def write_labels(meta: pd.DataFrame, out_dir: Path, suffixes: dict[str, str] | None) -> None:
    labels = [comparator_label(image, suffixes) for image in meta["image"]]
    (out_dir / "labels.tsv").write_text("\n".join(labels) + "\n")


def save_embeddings(embeddings: np.ndarray, meta: pd.DataFrame, out_dir: Path,
                    save_format: str, suffixes: dict[str, str] | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out_dir / "index.csv", index=False)
    if save_format in ("npy", "both"):
        np.save(out_dir / "embeddings.npy", embeddings)
    if save_format in ("tsv", "both"):
        np.savetxt(out_dir / "vectors.tsv", embeddings, fmt="%.7g", delimiter="\t")
        write_labels(meta, out_dir, suffixes)
    saved = ", ".join(p.name for p in output_files(out_dir, save_format))
    log.info(f"[{out_dir.name}] saved {embeddings.shape} → {out_dir} ({saved})")


def check_comparator_labels(meta_all: pd.DataFrame, suffixes: dict[str, str] | None) -> None:
    """Exit before extraction if a config's labels would collide, or if
    --labels_csv has no row for an image."""
    if suffixes is not None:
        unlabeled = sorted(set(meta_all["image"]) - set(suffixes))
        if unlabeled:
            sys.exit(f"ERROR: {len(unlabeled)} images have no row in --labels_csv "
                     f"(e.g. {unlabeled[0]})")
    for config, meta in meta_all.groupby("config"):
        labels = meta["image"].map(lambda image: comparator_label(image, suffixes))
        dupes = labels[labels.duplicated()].unique()
        if len(dupes):
            sys.exit(f"ERROR: [{config}] {len(dupes)} labels.tsv labels are not unique "
                     f"(e.g. {dupes[0]}); use --save_format npy for this crops folder.")


def warn_if_labels_differ(output_dir: str, configs: list[str]) -> None:
    """The Embedding Comparator matches objects across models by position."""
    labels = {c: (Path(output_dir) / c / "labels.tsv").read_text() for c in configs}
    for c in configs[1:]:
        if labels[c] != labels[configs[0]]:
            log.warning(f"labels.tsv of {c} and {configs[0]} differ - the Embedding "
                        "Comparator needs identical labels in identical order.")


# ── Extraction ────────────────────────────────────────────────────────────

def extract(
    model: FEMIEncoder | DINOv2Encoder | None,
    config: str,
    meta: pd.DataFrame,
    output_dir: str,
    save_format: str = "npy",
    batch_size: int = 64,
    num_workers: int = 4,
    overwrite: bool = False,
    suffixes: dict[str, str] | None = None,
) -> None:
    out_dir = Path(output_dir) / config

    # Reuse what's saved: skip if every --save_format file exists (labels.tsv is
    # still rewritten, to follow the current --labels_csv), else convert formats.
    if not overwrite:
        if all(p.exists() for p in output_files(out_dir, save_format)):
            log.info(f"[{config}] embeddings already exist in {out_dir} — skipping "
                     "(pass --overwrite to re-extract).")
            if save_format in ("tsv", "both"):
                write_labels(pd.read_csv(out_dir / "index.csv"), out_dir, suffixes)
            return
        saved_path = saved_embeddings_path(out_dir)
        if saved_path is not None:
            log.info(f"[{config}] writing --save_format {save_format} from {saved_path} "
                     "(no re-extraction).")
            save_embeddings(load_saved_embeddings(saved_path),
                            pd.read_csv(out_dir / "index.csv"), out_dir, save_format, suffixes)
            return

    log.info(f"[{config}] {len(meta)} frames to embed")

    dataset = FrameDataset(meta["filepath"].tolist(), model.preprocess)
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    all_embeddings = []
    n_batches = len(loader)

    for i, batch in enumerate(loader):
        emb = model.get_embeddings(batch)   # (B, D)
        all_embeddings.append(emb)
        if (i + 1) % 20 == 0 or (i + 1) == n_batches:
            log.info(f"[{config}] batch {i+1}/{n_batches}")

    embeddings = np.concatenate(all_embeddings, axis=0)   # (N, D)
    assert embeddings.shape == (len(meta), model.embed_dim), (
        f"Shape mismatch: got {embeddings.shape}, "
        f"expected ({len(meta)}, {model.embed_dim})"
    )

    save_embeddings(embeddings, meta, out_dir, save_format, suffixes)


# ── Comparison ────────────────────────────────────────────────────────────

def load_config_embeddings(output_dir: str, config: str) -> pd.DataFrame:
    """Saved embeddings for one config, keyed by (dataset, image)."""
    out_dir = Path(output_dir) / config
    emb = load_saved_embeddings(saved_embeddings_path(out_dir))
    idx = pd.read_csv(out_dir / "index.csv")
    idx["embedding"] = list(emb)
    return idx.set_index(["dataset", "image"])["embedding"]


def compare_configs(output_dir: str, configs: list[str]) -> None:
    """Cosine similarity / L2 distance of the same image across every pair
    of configs. 1.0 cosine means the encoder produced the same embedding."""
    if len(configs) < 2:
        log.info("Only one config - nothing to compare.")
        return

    per_config = {c: load_config_embeddings(output_dir, c) for c in configs}
    pair_rows, summary_rows = [], []

    for a, b in itertools.combinations(configs, 2):
        shared = per_config[a].index.intersection(per_config[b].index)
        if len(shared) == 0:
            log.warning(f"[{a}-{b}] no images in common - skipping.")
            continue
        ea = np.stack(per_config[a].loc[shared].to_numpy())
        eb = np.stack(per_config[b].loc[shared].to_numpy())
        cos = np.sum(ea * eb, axis=1) / (np.linalg.norm(ea, axis=1) * np.linalg.norm(eb, axis=1))
        l2 = np.linalg.norm(ea - eb, axis=1)

        for (dataset, image), c, d in zip(shared, cos, l2):
            pair_rows.append({"dataset": dataset, "image": image, "pair": f"{a}-{b}",
                              "cls_cosine": round(float(c), 6), "cls_l2": round(float(d), 4)})
        worst = shared[int(np.argmin(cos))]
        summary_rows.append({
            "pair": f"{a}-{b}", "n_images": len(shared),
            "cls_cosine_mean": round(float(cos.mean()), 6),
            "cls_cosine_std": round(float(cos.std()), 6),
            "cls_cosine_min": round(float(cos.min()), 6),
            "cls_l2_mean": round(float(l2.mean()), 4),
            "least_similar_image": f"{worst[0]}/{worst[1]}",
        })

    if not summary_rows:
        return
    pd.DataFrame(pair_rows).to_csv(Path(output_dir) / "pairwise_similarity.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(Path(output_dir) / "summary.csv", index=False)

    log.info("CLS-embedding similarity between configs (1.0 = identical):")
    for r in summary_rows:
        log.info(f"  {r['pair']}: n={r['n_images']} cosine mean={r['cls_cosine_mean']:.4f} "
                 f"std={r['cls_cosine_std']:.4f} min={r['cls_cosine_min']:.4f} "
                 f"(least similar: {r['least_similar_image']})")
    log.info(f"Comparison written to {Path(output_dir) / 'summary.csv'} "
             f"and {Path(output_dir) / 'pairwise_similarity.csv'}")


# ── Plots ─────────────────────────────────────────────────────────────────

def _finish(fig, out_path: Path | None, plt):
    """Save and close `fig` (plot_comparison), or return it to be displayed
    inline when there is no `out_path` (explore_plots.py)."""
    if out_path is None:
        return fig
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def _image_label(dataset: str, image: str, n_datasets: int) -> str:
    stem = os.path.splitext(image)[0]
    return f"{dataset}/{stem}" if n_datasets > 1 else stem


def plot_similarity_summary(pairs: pd.DataFrame, plt, out_path: Path | None = None,
                            model_name: str = "FEMI"):
    """Distribution of cosine similarity per config pair. Individual images
    are drawn as dots only when there are few enough to read; otherwise a
    box plot, since thousands of dots just paint over the bars."""
    order = list(dict.fromkeys(pairs["pair"]))
    grouped = [pairs.loc[pairs["pair"] == pair, "cls_cosine"].to_numpy() for pair in order]
    fig, ax = plt.subplots(figsize=(max(5, 1.8 * len(order)), 4.5))
    if max(len(v) for v in grouped) <= 80:
        rng = np.random.default_rng(0)
        for i, vals in enumerate(grouped):
            ax.bar(i, vals.mean(), yerr=vals.std(), width=0.6, color="#9ecae1",
                   edgecolor="#3182bd", capsize=6, zorder=1)
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=22,
                       color="#08519c", zorder=2)
    else:
        ax.boxplot(grouped, positions=range(len(order)), widths=0.55, showfliers=True,
                   flierprops={"marker": "o", "markersize": 3, "alpha": 0.4})
    lo = pairs["cls_cosine"].min()
    ax.set_ylim(max(0.0, lo - 0.02), 1.002)
    ax.axhline(1.0, color="gray", lw=0.8, ls="--")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_xlabel("Pipeline pair")
    ax.set_ylabel(f"Cosine similarity of {model_name} [CLS] embedding")
    ax.set_title(f"Compare same image in different crop pipeline")
    fig.tight_layout()
    return _finish(fig, out_path, plt)


HEATMAP_MAX_ROWS = 20


def plot_similarity_heatmap(pairs: pd.DataFrame, plt, out_path: Path | None = None,
                            model_name: str = "FEMI"):
    """Images (rows) x config pairs (columns), colored by cosine similarity.
    With more images than fit on a page, only the least-similar ones are
    shown — a row per image of the full set exceeds matplotlib's size limit."""
    n_datasets = pairs["dataset"].nunique()
    pairs = pairs.assign(label=[_image_label(d, i, n_datasets)
                                for d, i in zip(pairs["dataset"], pairs["image"])])
    table = pairs.pivot(index="label", columns="pair", values="cls_cosine")
    table = table[list(dict.fromkeys(pairs["pair"]))]
    table = table.loc[table.min(axis=1).sort_values().index]
    shown_of = None
    if len(table) > HEATMAP_MAX_ROWS:
        shown_of = len(table)
        table = table.iloc[:HEATMAP_MAX_ROWS]

    fig, ax = plt.subplots(figsize=(2.2 + 1.3 * table.shape[1], 1.2 + 0.35 * table.shape[0]))
    im = ax.imshow(table.to_numpy(), cmap="viridis", aspect="auto",
                   vmin=table.to_numpy().min(), vmax=1.0)
    for r in range(table.shape[0]):
        for c in range(table.shape[1]):
            v = table.iat[r, c]
            ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if v < table.to_numpy().mean() else "black")
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels(table.columns)
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels(table.index, fontsize=8)
    ax.set_xlabel("Pipeline pair")
    title = f"Per-image {model_name} embedding similarity\n(least similar at top)"
    if shown_of is not None:
        title += f"\n{len(table)} of {shown_of} images shown"
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Cosine similarity")
    fig.tight_layout()
    return _finish(fig, out_path, plt)


def plot_embedding_pca(output_dir: str, configs: list[str], plt, out_path: Path | None = None,
                       model_name: str = "FEMI"):
    """2D PCA of every config's embeddings. Points for the same image are joined by a
    gray line (every image on small sets, the 40 that moved the most otherwise), so long
    lines = crops that moved the encoder's output."""
    per_config = {c: load_config_embeddings(output_dir, c) for c in configs}
    shared = per_config[configs[0]].index
    for c in configs[1:]:
        shared = shared.intersection(per_config[c].index)
    if len(shared) == 0:
        log.warning("No images shared by every config - skipping PCA plot.")
        return

    stacked = np.concatenate([np.stack(per_config[c].loc[shared].to_numpy()) for c in configs])
    centered = stacked - stacked.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    explained = (s[:2] ** 2) / np.sum(s ** 2)
    coords = coords.reshape(len(configs), len(shared), 2)

    # Lines for every image are readable only for small sets. On a large set,
    # join just the images whose pipelines moved farthest apart.
    if len(shared) <= 80:
        line_idx = np.arange(len(shared))
    else:
        span = np.linalg.norm(coords.max(axis=0) - coords.min(axis=0), axis=1)
        line_idx = np.argsort(span)[-40:]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for j in line_idx:
        ax.plot(coords[:, j, 0], coords[:, j, 1], color="lightgray", lw=1, zorder=1)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    point_size = 36 if len(shared) <= 80 else 8
    for k, c in enumerate(configs):
        ax.scatter(coords[k, :, 0], coords[k, :, 1], s=point_size, color=colors[k % len(colors)],
                   label=c, zorder=2, alpha=0.7, edgecolor="none")
    ax.set_xlabel(f"PC1 ({explained[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.0%} of variance)")
    ax.set_title(f"{model_name} embeddings by crop pipeline")
    ax.legend(title="Pipeline")
    fig.tight_layout()
    return _finish(fig, out_path, plt)


def plot_comparison(output_dir: str, configs: list[str], encoder: str = "femi") -> None:
    pair_path = Path(output_dir) / "pairwise_similarity.csv"
    if len(configs) < 2 or not pair_path.exists():
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed - skipping plots (CSVs were still written).")
        return

    pairs = pd.read_csv(pair_path)
    out = Path(output_dir)
    names = [f"{encoder}_similarity_summary.png", f"{encoder}_similarity_heatmap.png",
             f"{encoder}_embedding_pca.png"]
    plot_similarity_summary(pairs, plt, out / names[0], ENCODER_NAMES[encoder])
    plot_similarity_heatmap(pairs, plt, out / names[1], ENCODER_NAMES[encoder])
    plot_embedding_pca(output_dir, configs, plt, out / names[2], ENCODER_NAMES[encoder])
    log.info(f"Plots written to {out}: {', '.join(names)}")


# ── CLI ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--crops_dir", default=str(WCM_GRADE_DIR / "crops"),
        help="eval_segmenter.py crops folder: {crops_dir}/{config}/{dataset}/{image}",
    )
    parser.add_argument(
        "--configs", default=None,
        help="Comma-separated subset of configs to run, e.g. A,C (default: every folder in crops_dir)",
    )
    parser.add_argument("--encoder", choices=sorted(ENCODER_NAMES), default="femi")
    parser.add_argument(
        "--output_dir", default=None,
        help="Root directory for embeddings output (default: outputs/wcm2019_grade/{encoder}_embeddings)",
    )
    parser.add_argument(
        "--femi_ckpt", default=str(FEMI_CKPT),
        help="PyTorch FEMI checkpoint folder (Hugging Face ViT-MAE format)",
    )
    parser.add_argument(
        "--dino_model", default=DEFAULT_DINO_MODEL,
        help="Hugging Face DINOv2 model id (facebook/dinov2-{small,base,large,giant}) or a local copy of one",
    )
    parser.add_argument(
        "--save_format", choices=SAVE_FORMATS, default="npy",
        help="npy: embeddings.npy; tsv: vectors.tsv + labels.tsv for the Embedding "
             "Comparator's preprocess_data.py; both: all of them (index.csv is always written)",
    )
    parser.add_argument(
        "--labels_csv", default=None,
        help="CSV with an `image` column (e.g. build_grade_frames.py's grade_labels.csv); "
             "--label_cols values are appended to each labels.tsv label",
    )
    parser.add_argument(
        "--label_cols", default="grade,exp,icm,te,day,timing",
        help="Comma-separated --labels_csv columns to append (default: %(default)s)",
    )
    parser.add_argument("--batch_size",  type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite",   action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir or str(WCM_GRADE_DIR / f"{args.encoder}_embeddings")

    crops_dir = Path(args.crops_dir)
    if not crops_dir.is_dir():
        sys.exit(f"ERROR: crops directory not found: {crops_dir} "
                 "(run segmentation.eval_segmenter --mode crops first)")

    wanted = [c.strip() for c in args.configs.split(",")] if args.configs else None
    meta_all = discover_crops(crops_dir, wanted)
    if meta_all.empty:
        sys.exit(f"ERROR: no cropped images found under {crops_dir}")
    configs = sorted(meta_all["config"].unique())
    log.info(f"Found configs {configs} under {crops_dir}")

    writes_tsv = args.save_format in ("tsv", "both")
    suffixes = None
    if args.labels_csv:
        if not writes_tsv:
            sys.exit("ERROR: --labels_csv only affects labels.tsv; use --save_format tsv or both")
        suffixes = load_label_suffixes(args.labels_csv, [c.strip() for c in args.label_cols.split(",")])
    if writes_tsv:
        check_comparator_labels(meta_all, suffixes)

    to_extract = [c for c in configs
                  if args.overwrite or saved_embeddings_path(Path(args.output_dir) / c) is None]
    model = None
    if to_extract:
        if args.encoder == "femi":
            model, source = FEMIEncoder(args.femi_ckpt, device=args.device), args.femi_ckpt
        else:
            model, source = DINOv2Encoder(args.dino_model, device=args.device), args.dino_model
        log.info(f"Loaded {ENCODER_NAMES[args.encoder]} encoder from {source} "
                 f"({model.embed_dim}-dim) on {args.device} (inference only)")

    for config in configs:
        extract(
            model        = model,
            config       = config,
            meta         = meta_all[meta_all["config"] == config].reset_index(drop=True),
            output_dir   = args.output_dir,
            save_format  = args.save_format,
            batch_size   = args.batch_size,
            num_workers  = args.num_workers,
            overwrite    = args.overwrite,
            suffixes     = suffixes,
        )

    if writes_tsv:
        warn_if_labels_differ(args.output_dir, configs)
    compare_configs(args.output_dir, configs)
    plot_comparison(args.output_dir, configs, args.encoder)
