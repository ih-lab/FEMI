"""
build_masked_crops.py
---------------------
Pipeline F: pipeline C's crop with everything outside C's embryo mask replaced by
one fixed noise image - an ablation of how much the graders use pixels outside the
embryo (F vs C holds the crop box fixed; only the background changes).

For every graded frame:
    1. segment the 224x224 frame with exactly C's settings and take C's selected
       embryo mask (eval_segmenter.run_pipeline_config); fill holes inside it
    2. dilate it by --dilate_px on the frame (a disk), so under-segmented edges keep
       the zona / trophectoderm
    3. cut it with C's own square crop box and enlarge it to 224x224 like the crop
       (where the dilated mask reaches the box edge it stops there), then soften the
       edge over ~3 px (Gaussian, --feather_sigma) into a 0-1 blending weight
    4. F = weight x C's saved crop + (1 - weight) x noise
The noise is ONE 224x224 Gaussian field (--noise_seed), generated in crop space and
identical in every crop, so nothing outside the embryo varies between images except
the embryo's own outline. Its mean and spread come from the background pixels
(weight < 0.05) of all graded crops in both datasets together. Inside the embryo, F
is pixel-identical to C's crop. The segmentation is checked against C's recorded
boxes (crop_manifest.csv) so masks line up with C's crops: Scope2022's C crops were
cut from the saved 224x224 frames, WCM 2019's from the original 800x800 frames
resized in memory, so each frame is segmented from whichever reproduces C's box.

Run from preprocessing/ with the FEMI environment, after the graded frames are
cropped with C (segmentation.eval_segmenter --mode crops):
    python -m segmentation.build_masked_crops
    python -m segmentation.build_masked_crops --contact_sheet_only

Outputs per dataset in outputs/{dataset}_grade/:
    crops/F/{dataset}/{image}     the masked crops (same file names as C's, so every
                                  grading script picks F up as another config)
    masks/F/{dataset}/{image}.png the 0-1 blending weight in crop space (x 255)
    masks/F/mask_manifest.csv     per frame: mask area in the crop, touches the crop
                                  edge, C's box reproduced
and in outputs/masked_crops/:
    noise_field.png, noise_stats.json, contact_sheet.png (C next to F)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from config import OUTPUTS_DIR, SCOPE_GRADE_DIR, WCM_GRADE_DIR
from segmentation import eval_segmenter as seg

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

GRADE_DIRS = {"scope2022": SCOPE_GRADE_DIR, "wcm2019": WCM_GRADE_DIR}
SOURCE, CONFIG, SIZE = "C", "F", 224
DEFAULT_OUT = OUTPUTS_DIR / "masked_crops"


def frame_mask(result: dict, dilate_px: int) -> np.ndarray:
    """C's selected embryo mask on the frame, holes filled, dilated by a disk."""
    mask = ndimage.binary_fill_holes(result["filtered_mask"] > 0)
    if dilate_px > 0:
        mask = ndimage.distance_transform_edt(~mask) <= dilate_px
    return mask


def crop_weight(mask: np.ndarray, result: dict, feather_sigma: float) -> np.ndarray:
    """The mask cut with C's crop box, enlarged to the crop size and softened."""
    h, w = mask.shape
    x0, y0, x1, y1 = (int(v) for v in seg.crop_box(result, w, h))
    cut = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8))
    weight = np.asarray(cut.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255
    weight = (weight >= 0.5).astype(np.float32)
    if feather_sigma > 0:
        weight = ndimage.gaussian_filter(weight, feather_sigma)
    return np.clip(weight, 0, 1)


def build_masks(args) -> tuple[pd.DataFrame, float, float]:
    """Pass 1: masks for every graded frame, plus the background mean and SD."""
    seg_args = seg.build_arg_parser().parse_args(["--mode", "crops", "--configs", SOURCE])
    models = seg.load_pipeline_models(seg_args, [SOURCE])
    rows, s, ss, n = [], 0.0, 0.0, 0
    for name, grade_dir in GRADE_DIRS.items():
        manifest = pd.read_csv(grade_dir / "crop_manifest.csv")
        manifest = manifest[manifest["config"] == SOURCE].set_index("image")
        originals = pd.read_csv(grade_dir / "grade_labels.csv").set_index("image")["filepath"]
        for dataset, frames in manifest.groupby("dataset"):
            mask_dir = grade_dir / "masks" / CONFIG / dataset
            mask_dir.mkdir(parents=True, exist_ok=True)
            for i, (image, rec) in enumerate(frames.iterrows(), 1):
                # C's crops were cut from the saved 224x224 frame (Scope2022) or from the original
                # frame resized in memory (WCM 2019): use whichever reproduces C's recorded box.
                for source_frame in (grade_dir / "uncropped_224" / dataset / image, originals.get(image)):
                    if source_frame is None or not Path(source_frame).exists():
                        continue
                    img = seg.load_image(str(source_frame))
                    result = seg.run_pipeline_config(SOURCE, models, img, seg_args)
                    same_box = " ".join(str(int(v)) for v in result["bbox"]) == rec["bbox_xyxy"]
                    if same_box:
                        break
                weight = crop_weight(frame_mask(result, args.dilate_px), result, args.feather_sigma)
                Image.fromarray(np.round(weight * 255).astype(np.uint8)).save(mask_dir / f"{image}.png")
                crop = np.asarray(Image.open(grade_dir / "crops" / SOURCE / dataset / image).convert("L"), np.float64)
                bg = crop[weight < 0.05]
                s, ss, n = s + bg.sum(), ss + (bg ** 2).sum(), n + bg.size
                edge = np.concatenate([weight[0], weight[-1], weight[:, 0], weight[:, -1]])
                rows.append({"source": name, "dataset": dataset, "image": image, "c_box_reproduced": same_box,
                             "mask_area_fraction": round(float(weight.mean()), 4),
                             "touches_crop_edge": bool((edge > 0.5).any()),
                             "full_image_fallback": bool(result["full_image_fallback_triggered"])})
                if i % 1000 == 0 or i == len(frames):
                    log.info(f"[{name}] masks {i}/{len(frames)}")
    mean = s / n
    return pd.DataFrame(rows), mean, float(np.sqrt(ss / n - mean ** 2))


def noise_field(mean: float, sd: float, seed: int) -> np.ndarray:
    return np.clip(np.random.default_rng(seed).normal(mean, sd, (SIZE, SIZE)), 0, 255)


def composite(masks: pd.DataFrame, noise: np.ndarray) -> None:
    """Pass 2: F = weight x C's crop + (1 - weight) x noise, saved like C's crops."""
    for r in masks.itertuples(index=False):
        grade_dir = GRADE_DIRS[r.source]
        weight = np.asarray(Image.open(grade_dir / "masks" / CONFIG / r.dataset / f"{r.image}.png"),
                            np.float64) / 255
        crop = np.asarray(Image.open(grade_dir / "crops" / SOURCE / r.dataset / r.image).convert("L"), np.float64)
        out_dir = grade_dir / "crops" / CONFIG / r.dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        f = weight * crop + (1 - weight) * noise
        Image.fromarray(np.clip(np.round(f), 0, 255).astype(np.uint8)).save(out_dir / r.image)


def contact_sheet(masks: pd.DataFrame, out_path: Path, seed: int) -> None:
    """C | F pairs: hatching (WCM 2019 expansion 4-6), frames where A's crop is flagged,
    C's own flagged frames, crops touching the edge, and random frames."""
    frames = pd.read_csv(OUTPUTS_DIR / "flawed_crops" / "frames.csv", low_memory=False, dtype={"exp": str})
    m = masks.merge(frames[["source", "image", "exp", "primary", "flagged_C"]], on=["source", "image"], how="left")
    picks = [m[(m["source"] == "wcm2019") & m["exp"].isin(["4", "5", "6"])].sample(12, random_state=seed),
             m[m["primary"] == True].sample(12, random_state=seed),
             m[m["flagged_C"] == True].sample(6, random_state=seed),
             m[m["touches_crop_edge"]].sample(6, random_state=seed),
             m.sample(12, random_state=seed)]
    labels = ["hatching", "A flagged", "C flagged", "touches edge", "random"]
    tile, cols = 150, 8                                 # 8 pairs per row
    sel = pd.concat([p.assign(group=g) for p, g in zip(picks, labels)]).drop_duplicates("image")
    rows = int(np.ceil(len(sel) / (cols // 2)))
    sheet = Image.new("L", (cols * tile, rows * tile), 255)
    for k, r in enumerate(sel.itertuples(index=False)):
        grade_dir = GRADE_DIRS[r.source]
        for j, cfg in enumerate((SOURCE, CONFIG)):
            im = Image.open(grade_dir / "crops" / cfg / r.dataset / r.image).convert("L").resize((tile - 4, tile - 4))
            sheet.paste(im, (((k % (cols // 2)) * 2 + j) * tile + 2, (k // (cols // 2)) * tile + 2))
    sheet.save(out_path)
    sel[["group", "source", "image"]].to_csv(out_path.with_suffix(".csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dilate_px", type=int, default=5, help="Mask dilation on the 224x224 frame")
    parser.add_argument("--feather_sigma", type=float, default=0.9,
                        help="Gaussian edge softening in crop pixels (0.9 = ~3 px from 5%% to 95%%)")
    parser.add_argument("--noise_seed", type=int, default=0)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--contact_sheet_only", action="store_true")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.contact_sheet_only:
        masks, mean, sd = build_masks(args)
        bad = (~masks["c_box_reproduced"]).sum()
        if bad:
            log.warning(f"{bad} frames: segmentation did not reproduce C's recorded box - their masks may "
                        "not line up with C's crop (listed in mask_manifest.csv)")
        noise = noise_field(mean, sd, args.noise_seed)
        Image.fromarray(np.round(noise).astype(np.uint8)).save(out / "noise_field.png")
        (out / "noise_stats.json").write_text(json.dumps(
            {"background_mean": mean, "background_sd": sd, "noise_seed": args.noise_seed,
             "dilate_px": args.dilate_px, "feather_sigma": args.feather_sigma}, indent=2))
        log.info(f"Background mean {mean:.1f}, SD {sd:.1f} -> noise field (seed {args.noise_seed})")
        composite(masks, noise)
        for name, grade_dir in GRADE_DIRS.items():
            masks[masks["source"] == name].to_csv(grade_dir / "masks" / CONFIG / "mask_manifest.csv", index=False)
        log.info(f"F crops written for {len(masks)} frames; {masks['touches_crop_edge'].mean():.1%} of masks "
                 f"touch the crop edge; {masks['full_image_fallback'].sum()} full-image fallbacks")
    masks = pd.concat([pd.read_csv(d / "masks" / CONFIG / "mask_manifest.csv") for d in GRADE_DIRS.values()])
    contact_sheet(masks, out / "contact_sheet.png", args.noise_seed)
    log.info(f"Contact sheet: {out / 'contact_sheet.png'}")
