# Embryo crop preprocessing (pipeline C)

`preprocessing_images.py` crops each time-lapse frame to the embryo and resizes it
to 224x224, the input size FEMI expects. This version, **pipeline C**, replaces the
previous crop pipeline (called **A** below) with a retrained segmenter and a simpler,
more robust way of turning its mask into a crop.

## What changed

| Step | Previous pipeline (A) | Pipeline C |
| --- | --- | --- |
| Segmenter | `SegmenterModel`, `EmbryoSegmenter/weights/epoch_102_loss_0.098710.pt` | `SegmenterModelSkip` (same encoder plus U-Net skip connections), `EmbryoSegmenter/weights_skip/latest.pt` |
| Brightness correction | Only as a retry, when the first pass finds no embryo | Always, before segmenting |
| Picking the embryo in the mask | Union of all contours with circularity > 0.7 | One contour: the largest one that doesn't touch the frame border and covers less than 90% of it, closest to the center on ties. Specks under 10% of the frame are ignored |
| Crop box | The contour's bounding box, resized to 224x224 (stretches non-square boxes) | The box padded to a square first, so the embryo isn't distorted |
| No embryo found | Full frame | Full frame (unchanged) |

The crop is still cut from the original (not brightness-corrected) frame.

### Why

- **Circularity filter.** It drops embryos whose mask isn't round: hatching, collapsed
  or partly segmented embryos. It also keeps several unrelated round blobs at once.
  Choosing one contour by size, border contact and position avoids both problems.
- **Non-square crops.** Stretching a non-square box to 224x224 distorts the embryo's
  shape, which FEMI then sees as a different morphology.
- **Retrained segmenter.** The original segmenter misses parts of the embryo and picks
  up background on some frames. `SegmenterModelSkip` adds U-Net skip connections to
  the same architecture. It starts from the original weights and was fine-tuned on the original training masks plus newly labeled frames.

## Evaluation

**Segmentation**, end to end (segment → pick contour → crop), against hand-labeled
embryo masks. The held-out set is the 17 validation images (12 newly labeled + 5 from
the original validation set) that pipeline C's segmenter was not trained on:

| Held-out images (n = 17) | A | C |
| --- | --- | --- |
| Dice of the selected embryo mask | 0.85 | 0.94 |

On the 12 newly labeled validation frames, which include harder cases, crop-box IoU
with the ground-truth box rose from 0.76 to 0.88. The share of frames whose embryo
was visibly distorted fell from 25% to 0%.

**Grading.** The crop pipeline was compared on Gardner grades (ICM, TE, blastocyst
score) with models trained separately on each pipeline's crops: a probe on frozen
FEMI features and a ResNet-18. They were trained with patient-level cross-validation on
Scope2022 (up to 8,186 graded embryos) and tested on an external set (WCM 2019, about
1,800 embryos).

- Scope2022: C was within 0.5 percentage points of A on every grade, with no
  significant A–C difference (McNemar test, Holm-adjusted).
- WCM 2019: C was within 1.8 points of A. The only significant A–C difference favors
  C (TE with the FEMI probe, 77.7% vs. 76.1%).

**Caveat for the released fine-tuned heads.** The `pt_ivf_vit_*_classification` heads
were trained on crops from the previous pipeline. Used unchanged on C crops, their
blastocyst-score accuracy drops by about 1 percentage point: 78.9% → 77.8% on Scope2022
(significant), 73.1% → 72.1% on WCM 2019. Their ICM accuracy is unchanged. If you use
those heads as they are, crop with the pipeline they were trained on, or fine-tune
them on C crops.

## Usage

Requirements: `torch`, `opencv-python`, `pillow`, `numpy` (all in `requirement.txt`).

1. In `preprocessing_images.py`, set `images_dir` (input frames) and
   `cropped_images_dir` (output). Both need a trailing `/`.
2. Run it from this folder, so the segmenter weights are found:

```bash
cd preprocessing
python preprocessing_images.py
```

Each image is written under the same file name to `cropped_images_dir`. The images are
processed in parallel on CPU.

## Files

| File | Purpose |
| --- | --- |
| `preprocessing_images.py` | Batch crop script (pipeline C) |
| `EmbryoSegmenter/SegmenterModel.py` | `SegmenterModel` (original) and `SegmenterModelSkip` (pipeline C) |
| `EmbryoSegmenter/weights_skip/latest.pt` | `SegmenterModelSkip` weights used by pipeline C |
| `EmbryoSegmenter/weights/epoch_102_loss_0.098710.pt` | Original segmenter weights, kept for the previous pipeline |
