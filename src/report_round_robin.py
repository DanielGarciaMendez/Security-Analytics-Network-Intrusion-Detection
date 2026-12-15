"""Run per-source course checks and build the round-robin comparison."""

import argparse
import csv
import gzip
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare_final_scores import FINAL_COLUMNS, ROOT, TEST_VALUES, read_rows
from prepare_round_robin import DATASETS, OUT, SLUG
from run_round_robin import FACTORIES, verify_manifest
from train_xgboost_project11 import score_writer, sha256


def run_checker(checker, source, algorithms):
    slug = SLUG[source]
    combined = OUT / f"scores/{slug}_checker.csv.gz"
    with score_writer(combined) as writer:
        for algorithm in algorithms:
            with gzip.open(OUT / f"scores/{slug}_{algorithm}.csv.gz", "rt", newline="",
                           encoding="utf-8") as stream:
                writer.writerows(read_rows(stream, FINAL_COLUMNS))
    output = OUT / f"checker_outputs/{slug}.txt"
    args = [sys.executable, "-u", str(checker), "--split", str(OUT / f"splits/{slug}.csv.gz"),
            "--scores", str(combined), "--metric", "auroc", "--reference", TEST_VALUES[source],
            "--direction", "lower"]
    with output.open("wb") as stream:
        subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(f"Checker passed for {source}: {output}", flush=True)


def read_checker(source):
    path = OUT / f"checker_outputs/{SLUG[source]}.txt"
    log = path.read_text(encoding="utf-8")
    if (f"Difference from the baseline value '{TEST_VALUES[source]}'" not in log
            or "Direction of interest: lower." not in log or "ERROR:" in log):
        raise ValueError(f"Invalid checker output: {path}")
    report, _, warnings = log.partition("\nWarnings\n--------\n")
    if not warnings.strip() or "Results table: AUROC [95% interval]" not in report:
        raise ValueError(f"Incomplete checker output: {path}")
    cells = {}
    blocks = re.split(r"^Value: (.+?) +Column: (.+)$",
                      report.split("Results table:", 1)[0], flags=re.M)
    for value, column, body in zip(blocks[1::3], blocks[2::3], blocks[3::3]):
        auroc = re.search(r"^  AUROC +(\d\.\d{4}) \[(\d\.\d{4}), (\d\.\d{4})\]$", body, re.M)
        if not auroc:
            raise ValueError(f"Missing checker AUROC interval for {value} / {column}")
        if (column, value) in cells:
            raise ValueError(f"Duplicate checker cell for {value} / {column}")
        cells[column, value] = auroc.groups()
    return cells, warnings.strip()


def collect(algorithms):
    records, warnings = [], {}
    for source in DATASETS:
        intervals, warnings[source] = read_checker(source)
        slug = SLUG[source]
        expected = {(FACTORIES[algorithm][0], value) for algorithm in algorithms for value in TEST_VALUES.values()}
        if set(intervals) != expected:
            raise ValueError(f"Wrong checker cells for {source}")
        for algorithm in algorithms:
            metadata = json.loads((OUT / f"metrics/{slug}_{algorithm}.json").read_text())
            if sha256(OUT / f"scores/{slug}_{algorithm}.csv.gz") != metadata["score_sha256"]:
                raise ValueError(f"Saved predictions changed for {slug} / {algorithm}")
            classifier = metadata["classifier"]
            baseline = metadata["tests"][source]["AUROC"]
            for target, result in metadata["tests"].items():
                point, low, high = intervals[classifier, TEST_VALUES[target]]
                if abs(float(point) - result["AUROC"]) > 0.00005001:
                    raise ValueError(f"Checker AUROC disagrees for {source} / {classifier} / {target}")
                decline = baseline - result["AUROC"]
                verdict = "" if source == target else (
                    "YES" if decline >= 0.050 else "NO" if decline <= 0 else "UNDECIDED")
                tn, fp = result["confusion_matrix"][0]
                fn, tp = result["confusion_matrix"][1]
                records.append({
                    "classifier": classifier, "source": source, "target": target,
                    "rows": result["rows"], "attack_rows": result["positive_rows"],
                    "attack_percent": result["positive_fraction"] * 100, "threshold": metadata["threshold"],
                    "auroc": result["AUROC"], "ci_low": low, "ci_high": high, "ap": result["AP"],
                    "random_ap": result["random_AP"], "precision": result["precision"],
                    "recall": result["recall"], "fpr": result["false_positive_rate"],
                    "tn": tn, "fp": fp, "fn": fn, "tp": tp, "auroc_decline": decline, "exploratory_verdict": verdict,
                })
    return records, warnings


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def matrix(records, classifier, field):
    cells = {(row["source"], row["target"]): row[field] for row in records if row["classifier"] == classifier}
    return np.array([[cells[source, target] for target in DATASETS] for source in DATASETS])


def plot(path, records, classifiers):
    fig, axes = plt.subplots(1, len(classifiers), figsize=(5.3 * len(classifiers), 4.3),
                             squeeze=False, layout="constrained")
    for ax, classifier in zip(axes[0], classifiers, strict=True):
        values = matrix(records, classifier, "auroc")
        image = ax.imshow(values, cmap="RdBu", vmin=0, vmax=1)
        for i in range(len(DATASETS)):
            for j in range(len(DATASETS)):
                score = values[i, j]
                ax.text(j, i, f"{score:.4f}", ha="center", va="center", fontweight="bold",
                        color="white" if abs(score - 0.5) > 0.29 else "#152534")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=DATASETS, yticklabels=DATASETS,
               xlabel="Held-out test dataset", ylabel="Training source", title=classifier)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="AUROC (0.5 = random discrimination)", shrink=0.82)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def markdown_matrix(records, classifier):
    cells = {(r["source"], r["target"]): r for r in records if r["classifier"] == classifier}
    lines = [f"## {classifier} AUROC [95% CI]", "",
             "| Training source | " + " | ".join(DATASETS) + " |", "|---|---:|---:|---:|"]
    for source in DATASETS:
        values = [cells[source, target] for target in DATASETS]
        lines.append(f"| {source} | " +
                     " | ".join(f"{r['auroc']:.4f} [{r['ci_low']}, {r['ci_high']}]" for r in values) + " |")
    return lines


def report(records, warnings, algorithms):
    classifiers = [FACTORIES[algorithm][0] for algorithm in algorithms]
    rf_records = [r for r in records if r["classifier"] == "Random Forest"]
    write_csv(OUT / "round_robin_random_forest.csv", rf_records)
    rf_lines = markdown_matrix(records, "Random Forest")
    (OUT / "round_robin_random_forest.md").write_text(
        "# Random Forest round-robin\n\n" + "\n".join(rf_lines) +
        "\n\n[Full metrics](round_robin_random_forest.csv) · [Results and declines](results_summary.md)\n",
        encoding="utf-8")
    plot(OUT / "figures/round_robin_rf_heatmap.png", records, classifiers[:1])
    if "xgb" in algorithms:
        write_csv(OUT / "model_comparison.csv", records)
        plot(OUT / "figures/model_comparison.png", records, classifiers)
    lines = [
        "# Cross-dataset round-robin results", "",
        "The row is the training source and the column is the fixed held-out destination. "
        "The diagonal is the in-domain comparison for that source. Every model scored all three "
        "cohorts, with identical test IDs and labels per destination. The original checkpoint "
        "used larger CICIDS2017 and TON_IoT cohorts, so its external AUROCs answer a different test-population question.",
        "", "[Design and split counts](experiment_design.md) · [Leakage audit](leakage_report.md)", "",
    ]
    for classifier in classifiers:
        lines.extend(markdown_matrix(records, classifier) + [""])
    lines.extend([
        "## Validation thresholds", "", "| Classifier | Source | Threshold | Validation FPR |",
        "|---|---|---:|---:|",
    ])
    for algorithm in algorithms:
        for source in DATASETS:
            m = json.loads((OUT / f"metrics/{SLUG[source]}_{algorithm}.json").read_text())
            lines.append(f"| {m['classifier']} | {source} | {m['threshold']!r} | "
                         f"{m['validation']['false_positive_rate']:.4%} |")
    lines.extend([
        "", "## External AUROC declines", "",
        "Decline is the in-domain AUROC minus the external AUROC for the same fitted model. "
        "Exploratory YES applies at a drop of at least 0.050, NO at zero or less, and UNDECIDED "
        "between. The thresholds have no independently verified prespecification. The checker's "
        "95% intervals are row-bootstrap intervals for individual cells.",
        "", "| Classifier | Source | Destination | Decline | Exploratory verdict |", "|---|---|---|---:|---|",
    ])
    for r in records:
        if r["exploratory_verdict"]:
            lines.append(f"| {r['classifier']} | {r['source']} | {r['target']} | "
                         f"{r['auroc_decline']:+.4f} | {r['exploratory_verdict']} |")
    external = [r for r in records if r["source"] != r["target"]]
    worst = min(external, key=lambda r: r["auroc"])
    lines.extend([
        "", "## Presentation takeaway", "",
        f"AUROC fell on {sum(r['auroc_decline'] > 0 for r in external)} of {len(external)} external evaluations. "
        f"The lowest external AUROC was {worst['auroc']:.4f} for {worst['classifier']} trained on "
        f"{worst['source']} and tested on {worst['target']}.",
    ])
    if "xgb" in algorithms:
        rf = matrix(records, "Random Forest", "auroc")
        xgb = matrix(records, "XGBoost", "auroc")
        mask = ~np.eye(len(DATASETS), dtype=bool)
        lines.append(f"XGBoost had higher AUROC in {int((xgb[mask] > rf[mask]).sum())} of the six "
                     "external directions. These comparisons are descriptive.")
    lines.extend([
        "", "Different flow collectors, attack mixes and measurement conventions may affect transfer. "
        "Exact overlap checks cover the three recorded inputs. Host/session independence and "
        "the cause of any AUROC decline remain unverified.",
        "", "## Course checker", "",
        "Each source has a separate checker-compatible split because only that source's development "
        "roles belong in its run. The destination cohorts remain fixed. The published checkpoint "
        "error sample was outside the scope of these new checks, so no error file was passed.",
    ])
    for source, messages in warnings.items():
        lines.extend(["", f"### {source}", "",
                      f"[Complete checker output](checker_outputs/{SLUG[source]}.txt)", "", messages])
    random_cells = [r for r in records if r["auroc"] <= 0.5 or r["ap"] <= r["random_ap"]]
    if random_cells:
        lines.extend(["", "Cells at or below a random scorer on AUROC or AP:", ""])
        for r in random_cells:
            lines.append(f"- {r['classifier']} {r['source']} → {r['target']}, "
                         f"AUROC {r['auroc']:.4f}, AP {r['ap']:.4f}, random AP {r['random_ap']:.4f}.")
        lines.extend(["", "Binary labels and the attack-positive probability direction were verified against the "
                      "source mapping. The three aligned inputs may rank destination attack flows poorly where "
                      "their distributions differ from the training source. No scores were reversed or tuned."])
        source, target = worst["source"], worst["target"]
        lines.extend(["", f"To check the strongest ranking reversal ({source} → {target}), "
                      "the saved attack-probability medians by actual label were:", "",
                      "| Classifier | Benign (0) | Attack (1) |", "|---|---:|---:|"])
        for algorithm in algorithms:
            scores = pd.read_csv(OUT / f"scores/{SLUG[source]}_{algorithm}.csv.gz",
                                 usecols=["value", "label", "score"])
            medians = scores.loc[scores.value == TEST_VALUES[target]].groupby("label").score.median()
            lines.append(f"| {FACTORIES[algorithm][0]} | {medians[0]:.6f} | {medians[1]:.6f} |")
    high_cells = [r for r in records if any(r[key] is not None and r[key] >= 0.99
                                            for key in ("auroc", "ap", "precision", "recall"))]
    if high_cells:
        lines.extend(["", "For checker warnings at 0.99 or above, the frozen overlap audit found zero exact "
                      "training/validation and training/test matches in the affected sources. "
                      "[Audit and limits](leakage_report.md)"])
    (OUT / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checker", type=Path)
    parser.add_argument("--rf-only", action="store_true")
    args = parser.parse_args()
    algorithms = ["rf"] if args.rf_only else list(FACTORIES)
    verify_manifest()
    if args.checker:
        checker = args.checker.resolve(strict=True)
        with ThreadPoolExecutor(max_workers=3) as executor:
            list(executor.map(lambda source: run_checker(checker, source, algorithms), DATASETS))
    records, warnings = collect(algorithms)
    report(records, warnings, algorithms)
    verify_manifest()


if __name__ == "__main__":
    main()
