# Repository review · December 15, 2026

**Publication update.** The [final research paper](research_paper.pdf) was added after this review. The findings below describe the repository at the time of the audit.

Appendix B and reference [9] describe an earlier checkout. The [round-robin results](../results/round_robin/results_summary.md), [split procedure](../src/prepare_round_robin.py) and [refit commands](reproducibility.md) are now available. Tables VI, VII and IX agree with the saved AUROCs, external declines and intervals. The [historical error sample](../archive/artifacts/errors.csv) covers the UNSW Random Forest checkpoint only. No separate round-robin error sample was found.

## Starting point

The working tree was clean with 134 tracked paths and 11 commits. Live GitHub advertised only main at d636b9a (November 19). Local main at 70a2241 (December 4) was one commit ahead, with 52 changed files. The December evidence was committed locally and absent from the remote tip. The cleanup branch starts at 70a2241. Neither main nor the remote was updated.

The earlier README led with UNSW-only training. The October submission, November Random Forest checkpoint and subsequent UNSW-only model comparison used different external populations from the December experiment. The RF-only round-robin summary is a subset of the two-model comparison. The [December results](../results/round_robin/results_summary.md) are the primary record.

## Organization and preservation

| Location | Purpose |
|---|---|
| [src](../src/) | Preparation, training, scoring, reporting, checks and synthetic tests |
| [data](../data/README.md) | Provider instructions, ignored raw files and existing aligned inputs |
| [results/round_robin](../results/round_robin/) | Frozen assignments, six score streams, checker inputs and logs, metadata and original plots |
| [results/figures](../results/figures/) | New ranking, transfer and error comparisons |
| [archive/checkpoint](../archive/checkpoint/) | Moved checker_metrics.json, finish_plan.md and results_and_finish_plan.md and .pdf from results/checkpoint |
| [archive/coursework.md](../archive/coursework.md) | Previous README with adjusted links |
| [docs](reproducibility.md) | Replay instructions, artifact policy, audit and AI disclosure |
| [.github/workflows](../.github/workflows/tests.yml) | Lightweight tests using a sparse source checkout |

The flat source layout preserves direct script imports. The round-robin preparer reuses raw mappings and feature validation. The runner imports baseline thresholds and metrics, XGBoost parameters and score writers. The reporter reads checker logs. The verifier reuses these parsers and recalculates metrics. The plotter reads the comparison CSV. Baseline, audit, split, final_checkpoint, reproduction and xgboost outputs retain their paths because scripts or historical records reference them.

The root scores.csv.gz and final_scores.csv.gz are identical Git blobs with separate historical names. Combined checker streams duplicate individual predictions for checker compatibility. No evidence was deleted. The ignored reproduction workspace includes earlier script copies and linked inputs. Caches, raw files, the environment, one historical model and six December models remain local. See the [artifact policy](reproducibility.md) before distributing anything.

## Verification

- Replayed the raw mappings against aligned records and reproduced all 3,299,459 assignments and exclusions. No prohibited exact triple overlaps were found.
- Refit the six models in the existing locked environment. Both the original replay and portable frozen refits matched all six prediction hashes, thresholds and test metrics. The UNSW historical model comparison passed the 1e-12 tolerance.
- Verified 4,448,460 predictions against 741,410 fixed test IDs per model. An independent rank-sum calculation agreed with all 18 AUROCs to 1e-12, and independent threshold counts matched every FP and FN cell. The comparison CSV agreed with the log-derived intervals. No new bootstrap intervals were estimated.
- Ten synthetic tests passed. All source modules imported, compilation succeeded, installed versions matched the lock and pip reported no broken requirements. The standalone UNSW audit also ran. All 79 local Markdown links resolved, the README matched all 18 AUROCs and new PNGs were inspected locally.
- At the time of review, the only manuscript in the repository was the October progress report. The final course checker existed outside Git. No fresh dependency installation, independent data download, new checker bootstrap, full historical coursework rebuild, hosted CI or GitHub rendering was verified.

## Release review

Current text scans and compressed schema inspection found no obvious credentials. Local absolute paths were removed from the baseline command and reproduction log. Author and course attribution remain visible in historical files. Git history still contains earlier paths and author metadata. This review cannot certify every binary or prior revision free of sensitive content. Some historical XGBoost metadata contains a Python NaN parameter, which strict JSON readers may reject. It was preserved as recorded.

The audit recommended confirming redistribution rights and citations for the existing aligned and row-level artifacts, reviewing historical attribution and metadata, obtaining the final paper, and checking the rendered README and CI. No license, release, LFS migration or history rewrite was introduced.
