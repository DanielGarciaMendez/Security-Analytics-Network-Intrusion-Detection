"""Freeze and audit the separate round-robin assignments before any fitting."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from prepare_final_scores import ROOT, TEST_VALUES
from prepare_shared_features import SOURCES, transform_chunk
from preview_checkpoint_splits import ALIGNED, CHUNK, FEATURES, valid_feature_matrix
from train_xgboost_project11 import sha256


OUT = ROOT / "results/round_robin"
DATASETS = tuple(TEST_VALUES)
SLUG = {"UNSW-NB15": "unsw", "CICIDS2017": "cicids2017", "TON_IoT": "ton_iot"}
SEED = 42
ALIGNED_FILES = [ALIGNED / item["output"] for item in SOURCES]
PUBLISHED = [ROOT / name for name in (
    "split.csv.gz", "scores.csv.gz", "scores_legacy.csv.gz", "errors.csv",
    "scores_xgboost.csv.gz", "scores_with_xgboost.csv.gz", "models/random_forest.joblib",
    "results/baseline/run_metadata.json", "results/baseline/checker_output.txt",
    "results/final_checkpoint/final_checker_output.txt", "results/xgboost/final_checker_output.txt",
)]


def input_hashes() -> dict[str, str]:
    """Fingerprint the historical inputs used to freeze this experiment."""
    return {str(path.relative_to(ROOT).as_posix()): sha256(path)
            for path in [*ALIGNED_FILES, *PUBLISHED] if path.is_file()}


def exact_keys(matrix):
    return np.ascontiguousarray(matrix).view(np.dtype("V24")).ravel()


def load_aligned(audit_raw=False):
    required = list(ALIGNED_FILES)
    if audit_raw:
        required.extend(path for item in SOURCES for path in item["files"])
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing inputs {missing}. See data/README.md")
    frames = []
    for config, path in zip(SOURCES, ALIGNED_FILES, strict=True):
        frame = pd.read_csv(path)
        if not frame.label.isin([0, 1]).all() or not frame.dataset.eq(config["dataset"]).all():
            raise ValueError(f"Invalid metadata in {path}")
        if audit_raw:
            start = 0
            columns = {*config["columns"], config["label"]}
            if not config["files"]:
                raise FileNotFoundError(f"No raw inputs for {config['name']}. See data/README.md")
            for source in config["files"]:
                source_row = 0
                for chunk in pd.read_csv(source, chunksize=CHUNK,
                                         usecols=lambda name: name.strip() in columns):
                    mapped, _ = transform_chunk(chunk, config, source, source_row)
                    saved = frame.iloc[start:start + len(mapped)]
                    for field in ("row_id", "dataset", "label"):
                        if not np.array_equal(mapped[field], saved[field]):
                            raise ValueError(f"Raw mapping mismatch for {source.name} / {field}")
                    if not np.allclose(mapped[FEATURES], saved[FEATURES], rtol=1e-12, atol=1e-15,
                                       equal_nan=True):
                        raise ValueError(f"Raw feature mapping mismatch for {source.name}")
                    start += len(mapped)
                    source_row += len(mapped)
            if start != len(frame):
                raise ValueError(f"Incomplete raw audit for {path}")
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    if not all_rows.row_id.is_unique or all_rows.row_id.isna().any():
        raise ValueError("Missing or duplicate aligned row IDs")
    return all_rows


def group_holdout(indices, keys):
    _, group = np.unique(keys[indices], return_inverse=True)
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    left, right = next(split.split(indices, groups=group))
    return indices[left], indices[right]


def select_roles(rows, keys, valid):
    roles = np.full(len(rows), "excluded", dtype=object)
    reasons = np.full(len(rows), "invalid_aligned_input", dtype=object)
    checkpoint = pd.read_csv(ROOT / "split.csv.gz", index_col="row_id")
    unsw = rows.dataset.eq(DATASETS[0]).to_numpy()
    retained = np.flatnonzero(unsw & rows.row_id.isin(checkpoint.index).to_numpy())
    original = checkpoint.loc[rows.row_id.iloc[retained]]
    if (not np.array_equal(original.label, rows.label.iloc[retained])
            or set(original.split) != {"train", "validation", "test"} or not valid[retained].all()):
        raise ValueError("Historical UNSW assignments do not match aligned records")
    roles[retained] = original.split
    reasons[unsw & valid] = "historical_unsw_exclusion"
    reasons[retained] = ""
    candidates = {}
    for name in DATASETS[1:]:
        indices = np.flatnonzero(rows.dataset.eq(name).to_numpy() & valid)
        candidates[name], test = group_holdout(indices, keys)
        roles[test], reasons[test] = "test", ""
    global_test = np.unique(keys[roles == "test"])
    historical = (roles == "train") | (roles == "validation")
    if np.isin(keys[historical], global_test).any():
        raise ValueError("Historical UNSW development overlaps the new test cohorts")
    for name, indices in candidates.items():
        overlaps = np.isin(keys[indices], global_test)
        reasons[indices[overlaps]] = "matches_any_test_feature_triple"
        train, validation = group_holdout(indices[~overlaps], keys)
        roles[train], reasons[train] = "train", ""
        roles[validation], reasons[validation] = "validation", ""
    return roles, reasons


def verify_boundaries(rows, keys):
    audit = []
    test_keys = np.unique(keys[rows.split == "test"])
    for name in DATASETS:
        cohort = rows.dataset == name
        train = keys[cohort & (rows.split == "train")]
        validation = keys[cohort & (rows.split == "validation")]
        counts = [np.isin(train, np.unique(validation)).sum(), np.isin(train, test_keys).sum(),
                  np.isin(validation, test_keys).sum()]
        if any(counts):
            raise ValueError(f"Prohibited overlap for {name}: {counts}")
        for split in ("train", "validation", "test"):
            if set(rows.loc[cohort & (rows.split == split), "label"]) != {0, 1}:
                raise ValueError(f"{name} / {split} lacks one binary class")
        audit.append(f"| {name} | {counts[0]} | {counts[1]} | {counts[2]} |")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Recreate and compare all splits without replacing them")
    args = parser.parse_args()
    for name in ("splits", "models", "metrics", "checker_outputs", "figures", "scores"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    before = input_hashes()
    rows = load_aligned(audit_raw=True)
    matrix, valid = valid_feature_matrix(rows)
    keys = exact_keys(matrix)
    roles, reasons = select_roles(rows, keys, valid)
    assignments = rows[["row_id", "dataset", "label"]].assign(split=roles, reason=reasons)
    audits = verify_boundaries(assignments, keys)
    if args.replay:
        manifest = json.loads((OUT / "splits/manifest.json").read_text())
        if before != manifest["inputs"] or before != input_hashes():
            raise ValueError("Published inputs changed since the original split")
        for filename, digest in manifest["splits"].items():
            if sha256(OUT / "splits" / filename) != digest:
                raise ValueError(f"Frozen assignment changed: {filename}")
        saved = pd.read_csv(OUT / "splits/all_assignments.csv.gz", keep_default_na=False)
        pd.testing.assert_frame_equal(assignments, saved)
        print(f"Reproduced all {len(saved):,} assignments and exclusions", flush=True)
        return
    counts = assignments.groupby(["dataset", "split", "reason"], dropna=False).label.agg(
        rows="size", attacks="sum").reset_index()
    counts["benign"] = counts.rows - counts.attacks
    counts["percent_attack"] = 100 * counts.attacks / counts.rows
    counts.to_csv(OUT / "split_summary.csv", index=False)
    compression = {"method": "gzip", "mtime": 0}
    assignments.to_csv(OUT / "splits/all_assignments.csv.gz", index=False, compression=compression)
    for name in DATASETS:
        active = (assignments.split == "test") | (
            (assignments.dataset == name) & assignments.split.isin(["train", "validation"]))
        assignments.loc[active, ["row_id", "dataset", "label", "split"]].to_csv(
            OUT / f"splits/{SLUG[name]}.csv.gz", index=False, compression=compression)
    (OUT / "experiment_design.md").write_text(
        "# Round-robin experiment design\n\n"
        "The checkpoint used all retained CICIDS2017 and TON_IoT rows as test data. Reusing those "
        "assignments for training would contaminate evaluation, and comparing published AUROC directly "
        "with the new external cohorts would confound the test population. The published experiment "
        "is preserved. Each round-robin row fits the same algorithm on one source and uses the same "
        "three fixed test cohorts. The official UNSW test and historical UNSW development IDs are retained. "
        "UNSW models are refit using those historical assignments and rescored on the fixed cohorts.\n\n"
        "For CICIDS2017 and TON_IoT, a single GroupShuffleSplit with seed 42 holds out 20% of distinct "
        "valid exact feature triples as test groups. The group percentage is distinct from the row "
        "percentage. Test cohorts are fixed before fitting, without labels, model scores or retrying a favorable split. "
        "Remove all external development rows whose feature triples occur in any fixed test cohort. "
        "Then use GroupShuffleSplit with seed 42 to reserve 20% of remaining groups for validation. "
        "The historical UNSW development rows already satisfy this policy. The policy allows overlap "
        "between test cohorts and between different models' development sets.\n\n"
        "Common inputs are duration in seconds and the two directional packet counts. The raw mappings "
        "were replayed using the existing aligner and checked against saved inputs: UNSW dur/spkts/dpkts, "
        "CICIDS Flow Duration divided by 1,000,000 and Total Fwd/Backward Packets, and TON duration/src_pkts/dst_pkts. "
        "Binary labels were verified against the raw mappings (0 benign, 1 attack). Missing, nonnumeric, "
        "infinite or negative feature rows are excluded. Zero is valid. No scaling, imputation, feature selection "
        "or resampling is applied. The fixed models use the same Random Forest or XGBoost settings across sources. "
        "Each threshold is selected on its own source validation set at empirical FPR at most 5%.\n\n"
        "## Frozen counts\n\n| Dataset | Role | Exclusion reason | Rows | Benign | Attack | Attack % |\n"
        "|---|---|---|---:|---:|---:|---:|\n" +
        "".join(f"| {r.dataset} | {r.split} | {r.reason} | {r.rows:,} | {r.benign:,} | "
                f"{r.attacks:,} | {r.percent_attack:.2f}% |\n" for r in counts.itertuples(index=False)),
        encoding="utf-8")
    (OUT / "leakage_report.md").write_text(
        "# Exact-overlap audit\n\n"
        "| Source | Train rows matching validation | Train rows matching any test | Validation rows matching any test |\n"
        "|---|---:|---:|---:|\n" + "\n".join(audits) +
        "\n\nExact equality uses the canonical float64 feature triples with signed zeros normalized. "
        "Historical UNSW receives its original connected near-group protection. Comparable host, session, "
        "time and near-group keys are unavailable across all aligned datasets. Different collectors can measure "
        "the same feature differently. Exact grouping can also exclude unrelated flows that share common triples, "
        "altering development composition. Exclusions and class counts are in split_summary.csv.\n",
        encoding="utf-8")
    if before != input_hashes():
        raise ValueError("Existing checkpoint inputs changed")
    frozen = {p.name: sha256(p) for p in (OUT / "splits").glob("*.csv.gz")}
    (OUT / "splits/manifest.json").write_text(json.dumps({"inputs": before, "splits": frozen}, indent=2),
                                              encoding="utf-8")
    print(counts.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
