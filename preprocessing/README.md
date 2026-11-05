# preprocessing

Embryo segmentation, crop pipelines, and how the crop pipeline affects FEMI
embeddings and grade predictions.

Everything runs from this folder as a module, with the repo's `.venv-femi`:

```bash
cd preprocessing
python -m grading.train_grade_resnet --gpus 0,1
```

Each script's docstring lists its outputs and options; `--help` shows the defaults.

## Layout

| Folder | Contents |
| --- | --- |
| `segmentation/` | Segmenter model + weights (`EmbryoSegmenter/`), benchmark and crop runner (`eval_segmenter`), training, inspection, batch preprocessing |
| `frames/` | Pick each embryo's grade-hour frame (WCM 2019, Scope2022) |
| `embeddings/` | FEMI / DINOv2 embeddings per crop pipeline, PCA / UMAP plots, PC association |
| `grading/` | Grade models per crop pipeline (original FEMI heads, FEMI probe, ResNet-18) and their plots |
| `data/` | Segmenter labels, grade annotation files (git-ignored) |
| `outputs/` | Everything the scripts write (git-ignored) |
| `config.py` | Paths and dataset settings |
| `plot_style.py` | Shared plot colors |
| `explore_plots.py` | VS Code cells to redraw single plots from saved outputs |

The fine-tuned FEMI heads (`pt_ivf_vit_*_classification.pth`) are in `../models/`
and the FEMI backbone in `../torch_model_maskRatio075_18mill/`.

## Run order

```bash
# 1. Grade-hour frames, then the crops of each pipeline config
python -m frames.build_grade_frames
python -m segmentation.eval_segmenter --mode crops --configs A,B,C \
    --images-dir outputs/wcm2019_grade/uncropped_224/grade_hour_focal0 \
    --output-dir outputs/wcm2019_grade
python -m frames.build_scope_grade_frames
python -m segmentation.eval_segmenter --mode crops --configs A,B,C \
    --images-dir outputs/scope2022_grade/uncropped_224/scope2022_grade_d5_focal0 \
    --output-dir outputs/scope2022_grade

# 2. Embeddings and their structure (WCM 2019)
python -m embeddings.extract_embedding           # and/or --encoder dino
python -m embeddings.plot_grade_pca
python -m embeddings.pc_association

# 3. Grade models per pipeline config (Scope2022 train, WCM 2019 external)
python -m grading.infer_grade_FEMI               # original FEMI heads
python -m grading.train_grade_probe_FEMI
python -m grading.train_grade_resnet --gpus 0,1,3
python -m grading.plot_grade_overview
python -m grading.plot_grade_errors --all --config C
```

Segmenter benchmark on the labeled masks in `data/`:

```bash
python -m segmentation.eval_segmenter                      # mask quality per checkpoint
python -m segmentation.eval_segmenter --mode pipeline      # configs A, B, C end to end
```

## Segmenter: inspecting and retraining

A lighter environment (no TensorFlow / transformers) is enough for the segmenter:

```bash
pip install -r segmentation/EmbryoSegmenter/requirements-segmenter.txt \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

**Inspect** a few images: saves what the model sees, the raw mask, the box overlay and
the 224x224 crop per image, prints crop diagnostics, and copies flagged images
(`--review-on fallback background_fp border distortion`) to `needs_review/`.

```bash
python -m segmentation.run_segmenter_inspect --input-dir path/to/raw_images
```

**Retrain** on new or corrected labels:

1. Draw a polygon around each embryo in [Labelme](https://github.com/wkentaro/labelme),
   then convert the JSONs to masks (`<stem>_mask.png`):
   ```bash
   python -m segmentation.labelme_json_to_mask --input-dir path/to/jsons --output-dir masks/
   ```
2. Check image / mask pairing with `--preview-only --preview-dir preview/`, then train.
   Training starts from the production weights; `--freeze-encoder` helps with few examples,
   `--brightness-correct` matches the inference preprocessing.
   ```bash
   python -m segmentation.train_segmenter --images-dir path/to/raw_images --masks-dir masks/ \
       --epochs 50
   ```
3. Compare against production before copying anything over `EmbryoSegmenter/weights/`:
   ```bash
   python -m segmentation.run_segmenter_inspect --input-dir problematic_raw_images/ \
       --weights segmentation/EmbryoSegmenter/weights_finetuned/<best_checkpoint>.pt
   ```

Several `--images-dir` / `--masks-dir` pairs can be combined; on a filename-stem
collision the later pair wins, so put corrected masks last. The original paper data
(`data/mask/`, `data/mask_valid/`) names masks like the image, as JPEGs, so give
`--mask-suffix` / `--mask-ext` **once per pair, in order**. A single
`--mask-suffix ""` would apply to every pair and skip the Labelme `_mask.png` files.
The full original + Labelme command, with the fixed validation sets, is in
`segmentation/train_segmenter.py`'s docstring.
