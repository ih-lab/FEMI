"""
plot_grade_overview.py
----------------------
One figure comparing the crop pipelines across every grade model: the original
FEMI downstream models (infer_grade_FEMI.py), the FEMI probe
(train_grade_probe_FEMI.py) and the ResNet-18 baseline (train_grade_resnet.py),
on held-out Scope2022 and on WCM 2019. Reads the per_config.csv / summary.csv
those scripts wrote; each panel is the same as in their grade_accuracy.png.

Run from preprocessing/ with the FEMI environment, after the three scripts:
    python plot_grade_overview.py

Outputs in {output_dir}:
    grade_accuracy_overview.png   rows = model, columns = grade, one block per dataset
    grade_accuracy_overview.csv   accuracy with 95% CI per dataset, model, grade and
                                  pipeline, and each panel's verdict
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from infer_grade_FEMI import (GRADE_LABELS, INK, INK_MUTED, SURFACE, accuracy_span,
                              accuracy_verdict, draw_accuracy_panel)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "grade_overview_output"

# dataset -> (block title, note, [(model label, report folder)])
SOURCES = {
    "scope2022": ("Scope2022",
                  "Probe and ResNet-18: out-of-fold predictions for held-out patients. "
                  "Original models: external data.",
                  [("Original FEMI", SCRIPT_DIR / "scope2022_grade_output" / "femi_grade_predictions"),
                   ("FEMI probe", SCRIPT_DIR / "grade_probe_output" / "scope2022"),
                   ("ResNet-18", SCRIPT_DIR / "grade_resnet_output" / "scope2022")]),
    "wcm2019":   ("WCM 2019",
                  "External for the probe and ResNet-18. Many embryos were likely in the "
                  "original models' training data.",
                  [("Original FEMI", SCRIPT_DIR / "segmenter_grade_output" / "femi_grade_predictions"),
                   ("FEMI probe", SCRIPT_DIR / "grade_probe_output" / "wcm2019"),
                   ("ResNet-18", SCRIPT_DIR / "grade_resnet_output" / "wcm2019")]),
}
GRADE_NAMES = {"icm": "ICM", "te": "TE", "bs": "BS"}

log = logging.getLogger(__name__)


def load_reports() -> dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]]:
    """(dataset, model label) -> (per_config, summary) of every report folder found."""
    reports = {}
    for dataset, (_, _, models) in SOURCES.items():
        for label, folder in models:
            if not (folder / "per_config.csv").exists():
                log.warning(f"{folder}/per_config.csv not found - {label} left out of {dataset}")
                continue
            per_config = pd.read_csv(folder / "per_config.csv")
            summary = pd.read_csv(folder / "summary.csv")
            if "mcnemar_p_holm" not in summary:
                raise SystemExit(f"ERROR: {folder}/summary.csv predates the accuracy plots - "
                                 "rerun the script that wrote it")
            reports[dataset, label] = per_config, summary
    return reports


def plot_overview(reports: dict, out_path: Path, plt) -> pd.DataFrame:
    grades = list(GRADE_LABELS)
    datasets = [d for d in SOURCES if any(k[0] == d for k in reports)]
    fig = plt.figure(figsize=(4.2 * len(grades), 0.6 + 7.9 * len(datasets)), facecolor=SURFACE)
    blocks = fig.subfigures(len(datasets), 1, squeeze=False)[:, 0]
    rows = []
    for block, dataset in zip(blocks, datasets):
        title, note, models = SOURCES[dataset]
        models = [(label, folder) for label, folder in models if (dataset, label) in reports]
        block.set_facecolor(SURFACE)
        block.suptitle(f"{title}\n{note}", x=0.01, ha="left", fontsize=11, color=INK)
        axes = block.subplots(len(models), len(grades), squeeze=False)

        panels = {}
        for label, _ in models:
            per_config, summary = reports[dataset, label]
            for grade in grades:
                pc = per_config[per_config["model"] == grade].set_index("config")
                if not pc.empty:
                    pm = summary[(summary["model"] == grade) & (summary["pair"] != "all")]
                    panels[label, grade] = pc, pm
        span = accuracy_span([pc for pc, _ in panels.values()])

        for ax_row, (label, _) in zip(axes, models):
            for ax, grade in zip(ax_row, grades):
                if (label, grade) not in panels:
                    ax.axis("off")
                    ax.text(0.5, 0.5, f"{label}: no {GRADE_NAMES[grade]} model", transform=ax.transAxes,
                            ha="center", va="center", fontsize=9, color=INK_MUTED)
                    continue
                pc, pm = panels[label, grade]
                configs = list(pc.index)
                draw_accuracy_panel(ax, pc, pm, configs, span,
                                    f"{label} · {GRADE_NAMES[grade]}   "
                                    f"({pc['n_with_truth'].iloc[0]} embryos)")
                verdict, _ = accuracy_verdict(pm, pc["accuracy"])
                rows += [{"dataset": dataset, "model": label, "grade": grade, "config": c,
                          "n_with_truth": pc.loc[c, "n_with_truth"], "accuracy": pc.loc[c, "accuracy"],
                          "accuracy_ci_low": pc.loc[c, "accuracy_ci_low"],
                          "accuracy_ci_high": pc.loc[c, "accuracy_ci_high"], "auc": pc.loc[c, "auc"],
                          "verdict": verdict} for c in configs]
        block.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.08, hspace=0.95, wspace=0.18)

    fig.text(0.01, 1.0,
             "Which pipeline classifies embryos most accurately, per model?\n"
             "Poor = ICM B- or worse, TE B- or worse, BS ≥ 9. Accuracy = % of graded embryos whose poor / "
             "good call (p_poor ≥ 0.5) matches the truth; line = 95% CI.\n"
             "Verdict: McNemar exact test, pairing each embryo's calls, Holm-adjusted over the pipeline "
             "pairs. Each block shares one x-axis width.",
             ha="left", va="bottom", fontsize=10, color=INK)
    # tight bbox: the header sits above the subfigures
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = plot_overview(load_reports(), out / "grade_accuracy_overview.png", plt)
    table.to_csv(out / "grade_accuracy_overview.csv", index=False)
    log.info(f"Written to {out}: grade_accuracy_overview.png, grade_accuracy_overview.csv")
