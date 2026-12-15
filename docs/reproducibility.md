# Reproduction guide

Run from the project root. Use the [README setup](../README.md) with Python 3.13.7. On macOS or Linux activate the environment with `source .venv/bin/activate`. The [lock file](../requirements-lock.txt) records the research environment. If those builds are unavailable, install `python -m pip install -r requirements.txt` for development and tests. Different package versions, hardware or gzip implementations can change exact hashes. CI tests the development dependencies.

## Choose the evidence to check

| Goal | Command | Inputs and effect |
|---|---|---|
| Synthetic regression suite | `python -m unittest discover -s src -v` | No datasets or model downloads |
| Audit all 18 evaluations | `python src/verify_results.py` | Reads assignments, six score files, JSON, checker logs and CSV. No model loading |
| Refit three Random Forests | `python src/run_round_robin.py rf --frozen` | Tracked aligned records and fixed assignments |
| Refit three XGBoost models | `python src/run_round_robin.py xgb --frozen` | Same inputs and comparison rules |
| Refresh portfolio charts | `python src/plot_transfer.py` | Writes three PNGs in results/figures from the comparison CSV |

The verifier reconstructs the table from archived logs and metrics, then checks every prediction's ID, target, model, label, threshold and score range. It recalculates AUROC, average precision, prevalence, precision, recall, FPR and confusion matrices. It compares reported intervals with the checker logs without re-estimating them.

Both refit modes train on the original development rows, select the lowest observed source validation cutoff meeting the 5% empirical FPR cap (ties stay together), and compare temporary output with saved predictions. A cutoff above the largest score handles cases where no observed cutoff qualifies. Scores at the cutoff count as positive. Allow several GB of memory and time for 200-tree fits. Random Forest fits use all workers and score serially. XGBoost uses four CPU workers, histogram trees, depth 4, learning rate 0.05 and 200 rounds. Split and model seeds are 42. See [run metadata](../results/round_robin/metrics/) for parameters and validation counts.

## Original raw and historical replay

Place the [11 original CSVs](../data/README.md) in the documented folders. This stricter path also requires the original trusted local `models/random_forest.joblib`, root checkpoint files and exact historical text bytes, including line endings. The historical model is untracked. Never load an untrusted joblib file. A fresh clone can use the frozen commands above without it.

```sh
python src/prepare_round_robin.py --replay
python src/run_round_robin.py rf --replay
python src/run_round_robin.py xgb --replay
```

Preparation remaps raw rows in chunks, checks the aligned features and labels, rebuilds splits and exclusions, and verifies exact overlap boundaries. The strict Random Forest replay compares the UNSW refit with historical model probabilities to absolute tolerance 1e-12. Frozen mode skips the historical comparison and ancillary coursework hashes. Both modes check score hashes, thresholds and test metrics. Omitting the flags invokes the original **writing** workflow. Use a disposable copy for [historical generation](../results/round_robin/reproduce_round_robin.md), including checker execution.

## Artifact inventory

- Retrieve tracked inputs and outputs by checking out the reviewed Git revision. [Input and split SHA-256 values](../results/round_robin/splits/manifest.json) and [RF](../results/round_robin/metrics/replay_rf.json) and [XGBoost](../results/round_robin/metrics/replay_xgb.json) score hashes identify exact files. Use `Get-FileHash -Algorithm SHA256 <path>` or `sha256sum <path>`.
- Six fitted models under `results/round_robin/models/` are local derivatives. The largest is about 120 MB. Prefer refitting. If distribution is later approved, use checksummed release assets for immutable models, or LFS for frequently versioned binaries. Neither is configured here.
- The external course script `check_final_checkpoint.py` is distinct from the tracked baseline checker. Obtain it from the course provider if authorized. The local copy has SHA-256 `e6a3f0eb40033d9234c838cd948b2a887d50301a52acaeadbdfd1c613658cd22`. Its historical identity cannot be established from the saved logs alone.
- Earlier submissions used different test populations. [Historical instructions](../archive/coursework.md) explain their conventions. Keep root score files and split IDs in place for legacy scripts and manifest verification.
