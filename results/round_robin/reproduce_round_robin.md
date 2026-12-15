# Reproduce the round-robin experiment

> **Historical write workflow.** Use a separate working copy. The first command block replaces evidence. For read-only checks and fresh clones, follow the [current guide](../../docs/reproducibility.md).

Use the repository's locked Python environment, original raw CSVs, saved aligned
data, published split and historical Random Forest model. Run the following in
PowerShell from the repository root. Set the checker path to its actual location.

```powershell
$checker = "$env:USERPROFILE\Downloads\check_final_checkpoint.py"
.\.venv\Scripts\python.exe src\prepare_round_robin.py
.\.venv\Scripts\python.exe src\run_round_robin.py rf
.\.venv\Scripts\python.exe src\run_round_robin.py xgb
.\.venv\Scripts\python.exe src\report_round_robin.py --checker $checker
```

The first command verifies the raw feature mappings and fixes the assignments
before training. Each checker run has only the selected source's train and
validation data, plus all three fixed test cohorts. Its reference is that source's
in-domain test value. Checker logs and their input files are retained.

To repeat the split and fits and verify the resulting predictions without
replacing saved models or scores:

```powershell
.\.venv\Scripts\python.exe src\prepare_round_robin.py --replay
.\.venv\Scripts\python.exe src\run_round_robin.py rf --replay
.\.venv\Scripts\python.exe src\run_round_robin.py xgb --replay
```

Replay checks exact assignments, score-file hashes, thresholds, and metrics in the
locked environment. Random Forest uses all available workers during fitting and
one scoring worker to fix the tree-probability summation order. The historical
UNSW model is also rescored on the fixed test cohorts and checked against the
refit within an absolute probability tolerance of 1e-12. The original published
scores used threaded accumulation and the original external cohorts.

Random Forest uses 200 trees, minimum leaf size 2, seed 42 and all available
workers for fitting. XGBoost reuses the fixed CPU histogram settings from
`src/train_xgboost_project11.py`, including 200 trees, maximum depth 4,
learning rate 0.05, full row and feature sampling, and seed 42. The per-model
JSON files record all effective parameters, validation metrics and versions.
