"""Report the measured classifier comparison and plot verified checker intervals."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_final_scores import MODEL as RF, ROOT
from preview_checkpoint_splits import TESTS


XGB = "XGBoost"
OUTPUT = ROOT / "results/xgboost"
NAMES = [name for name, _ in TESTS]
MODELS = [RF, XGB]


def read_checker(log, runs):
    if ("Direction of interest: lower." not in log
            or f"Difference from the baseline value '{NAMES[0]}'" not in log
            or "sampled                        10 false positives, 10 false negatives" not in log
            or "Results table: AUROC [95% interval]" not in log):
        raise ValueError("Incomplete checker log or incorrect comparison arguments")
    match = re.search(r"^Warnings\n-+\n(.+)\Z", log, re.MULTILINE | re.DOTALL)
    if not match or "ERROR:" in log:
        raise ValueError("Checker log is incomplete or reports an error")
    intervals = {}
    blocks = re.split(r"^Value: (.+?) +Column: (.+)$", log.split("Results table:", 1)[0], flags=re.M)
    for name, model, body in zip(blocks[1::3], blocks[2::3], blocks[3::3]):
        auroc = re.search(r"^  AUROC +(\d\.\d{4}) \[(\d\.\d{4}), (\d\.\d{4})\]$", body, re.M)
        if not auroc or auroc[1] != f"{runs[model]['tests'][name]['AUROC']:.4f}":
            raise ValueError(f"Checker AUROC disagrees with saved metrics for {model} / {name}")
        intervals[model, name] = auroc.groups()
    if set(intervals) != {(model, name) for model in MODELS for name in NAMES}:
        raise ValueError("Expected six AUROC intervals")
    warnings = match[1].strip()
    return intervals, warnings


def plot(runs, intervals):
    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    x = np.arange(len(NAMES))
    for offset, marker, color, model in zip(
        (-0.11, 0.11), ("o", "D"), ("#214d79", "#b64922"), MODELS,
    ):
        y = np.array([runs[model]["tests"][name]["AUROC"] for name in NAMES])
        errors = None
        if intervals:
            point, lower, upper = np.array([intervals[model, name] for name in NAMES], dtype=float).T
            y = point
            errors = [point - lower, upper - point]
        ax.errorbar(x + offset, y, yerr=errors, fmt=marker, color=color, capsize=5,
                    markersize=4, label=model, zorder=3)
        for position, score in zip(x + offset, y):
            ax.annotate(f"{score:.4f}", (position, score), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8, color=color)
    ax.axhline(0.5, color="#758392", linestyle="--", linewidth=1, label="Random discrimination (0.5)")
    ax.set(ylim=(0.0, 1.0), xlim=(-0.45, 2.45), ylabel="AUROC", xlabel="Test dataset")
    ax.set_title("Cross-dataset AUROC by classifier", loc="left", fontweight="bold")
    ax.set_xticks(x, ["UNSW-NB15\nofficial test", "CICIDS2017", "TON_IoT"])
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", frameon=False, ncol=3, fontsize=8)
    fig.savefig(OUTPUT / "model_comparison.png", dpi=300, facecolor="white")
    plt.close(fig)


def verdict(drop):
    if drop >= 0.05:
        return "YES"
    return "NO" if drop <= 0 else "UNDECIDED"


def auroc_drop(run, name):
    return run["tests"][NAMES[0]]["AUROC"] - run["tests"][name]["AUROC"]


def summarize(runs, intervals, warnings):
    xgb = runs[XGB]
    validation = xgb["validation"]
    lines = [
        "# XGBoost cross-dataset evaluation", "",
        f"XGBoost used the same UNSW-NB15 assignments as Random Forest "
        f"({xgb['training_rows']:,} training rows and {validation['rows']:,} validation rows), "
        "with duration in seconds and forward and backward packet counts. Its fixed CPU histogram "
        "configuration used 200 trees, depth 4, learning rate 0.05, full row and feature sampling, "
        "and seed 42. The configuration was set before external scoring. No external rows were used for fitting or tuning.", "",
        f"The validation-selected threshold was `{xgb['threshold']!r}` at "
        f"{validation['false_positive_rate']:.4%} empirical validation FPR. The shared selection rule "
        "chooses the lowest observed validation threshold satisfying the 5% cap, with ties kept together. "
        f"Validation AUROC was {validation['AUROC']:.6f}. Training took {xgb['seconds']['fit']:.3f} seconds. "
        "[Full parameters, timing, and validation metrics](run_metadata.json)", "",
        "## AUROC comparison", "",
        "| Test dataset | Rows | Random Forest AUROC | XGBoost AUROC |",
        "|---|---:|---:|---:|",
    ]
    for name in NAMES:
        values = []
        for model in MODELS:
            if intervals:
                point, low, high = intervals[model, name]
                values.append(f"{point} [{low}, {high}]")
            else:
                values.append(f"{runs[model]['tests'][name]['AUROC']:.6f}")
        lines.append(f"| {name} | {xgb['tests'][name]['rows']:,} | {values[0]} | {values[1]} |")
    lines.extend([
        "",
        "Brackets show the course checker's 95% per-cell bootstrap intervals. "
        "The checker does not compute paired intervals for the difference between classifiers." if intervals
        else "The table gives measured point estimates. Combined checker intervals are unavailable in this summary.",
        "", "## AUROC decline from each classifier's UNSW-NB15 baseline", "",
        "The drops use full-precision AUROC point estimates. The exploratory decision rule assigns YES "
        "for a drop of at least 0.050, NO for a drop of zero or less, and UNDECIDED otherwise. "
        "The original independently prespecified thresholds remain unverified.", "",
        "| External dataset | Random Forest drop | Exploratory verdict | XGBoost drop | Exploratory verdict |",
        "|---|---:|---|---:|---|",
    ])
    for name in NAMES[1:]:
        rf_drop, xgb_drop = [auroc_drop(runs[model], name) for model in MODELS]
        lines.append(f"| {name} | {rf_drop:+.4f} | {verdict(rf_drop)} | "
                     f"{xgb_drop:+.4f} | {verdict(xgb_drop)} |")
    lines.extend([
        "", "## XGBoost operating-point results", "",
        "| Test dataset | Average precision | Precision | Recall | FPR | Confusion matrix [[TN, FP], [FN, TP]] |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for name in NAMES:
        stats = xgb["tests"][name]
        rates = ["n/a" if stats[key] is None else f"{stats[key]:.6f}"
                 for key in ("AP", "precision", "recall", "false_positive_rate")]
        lines.append(f"| {name} | " + " | ".join(rates) + f" | `{stats['confusion_matrix']}` |")
    lines.extend([
        "",
        f"At the unchanged validation threshold, XGBoost's FPR reached "
        f"{xgb['tests'][NAMES[1]]['false_positive_rate']:.2%} on {NAMES[1]} and "
        f"{xgb['tests'][NAMES[2]]['false_positive_rate']:.2%} on {NAMES[2]}. "
        "The 5% validation cap applies to UNSW-NB15 validation.",
    ])
    deltas = [xgb["tests"][name]["AUROC"] - runs[RF]["tests"][name]["AUROC"] for name in NAMES[1:]]
    comparisons = []
    for name, delta in zip(NAMES[1:], deltas):
        direction = "higher" if delta > 0 else "lower"
        comparisons.append(f"{abs(delta):.4f} {direction} on {name}" if delta else f"equal on {name}")
    drop_context = ""
    if (xgb["tests"][NAMES[0]]["AUROC"] < runs[RF]["tests"][NAMES[0]]["AUROC"]
            and all(auroc_drop(xgb, name) < auroc_drop(runs[RF], name) for name in NAMES[1:])):
        drop_context = "XGBoost had smaller drops on both datasets and a lower source-test AUROC. "
    lines.extend([
        "", "## Presentation takeaway", "",
        f"With both classifiers trained on UNSW-NB15, XGBoost's external AUROC was "
        f"{comparisons[0]} and {comparisons[1]} compared with Random Forest. {drop_context}"
        "External AUROC compares discrimination directly, while baseline-relative drops measure "
        "the change from each classifier's own source performance. These point comparisons do not "
        "establish significance or performance in other environments.", "",
        "## Verification", "",
        f"Each classifier scored {xgb['verification']['test_rows_per_classifier']:,} identical test rows "
        f"with matching labels. The combined file contains {xgb['verification']['combined_rows']:,} "
        "finite predictions. The published Random Forest inputs retained their original hashes.", "",
        "The combined checker reported these warnings:" if warnings not in (None, "None.") else
        ("The combined checker validated the error sample and printed no warnings." if warnings == "None."
         else "The combined checker was unavailable or its log was omitted for this run."),
    ])
    if warnings not in (None, "None."):
        lines.extend(["", warnings])
    if intervals:
        lines.extend(["", "[Complete combined checker output](final_checker_output.txt)"])
    (OUTPUT / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checker_mode = parser.add_mutually_exclusive_group()
    checker_mode.add_argument("--without-checker", action="store_true",
                              help="Use point estimates while the checker is unavailable or still running")
    checker_mode.add_argument("--checker", type=Path,
                              help="Run the course checker from this path and save its complete output")
    args = parser.parse_args()
    runs = {RF: json.loads((ROOT / "results/baseline/run_metadata.json").read_text(encoding="utf-8")),
            XGB: json.loads((OUTPUT / "run_metadata.json").read_text(encoding="utf-8"))}
    intervals, warnings = {}, None
    log_path = OUTPUT / "final_checker_output.txt"
    if args.checker:
        checker = args.checker.resolve(strict=True)
        command = [sys.executable, "-u", str(checker), "--split", "split.csv.gz",
                   "--scores", "scores_with_xgboost.csv.gz", "--errors", "errors.csv",
                   "--metric", "auroc", "--reference", NAMES[0], "--direction", "lower"]
        print(f"Running course checker. Progress and output: {log_path}", flush=True)
        with log_path.open("wb") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not args.without_checker:
        intervals, warnings = read_checker(log_path.read_text(encoding="utf-8"), runs)
    plot(runs, intervals)
    summarize(runs, intervals, warnings)


if __name__ == "__main__":
    main()
