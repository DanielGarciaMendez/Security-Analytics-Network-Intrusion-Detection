"""Fit the fixed UNSW XGBoost model and publish validated test scores."""

import csv
import gzip
import hashlib
import io
import json
import math
import platform
from contextlib import contextmanager
from itertools import zip_longest
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import xgboost

from prepare_final_scores import FINAL_COLUMNS, MODEL as RF, ROOT, read_rows, staged_file
from preview_checkpoint_splits import ALIGNED, CHUNK, FEATURES, TESTS, valid_feature_matrix
from train_checkpoint_baseline import metrics, select_threshold


MODEL = "XGBoost"
OUTPUT = ROOT / "results/xgboost"
COUNTS = dict(zip((name for name, _ in TESTS), (82_332, 2_830_628, 211_043)))
PARAMETERS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "device": "cpu",
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 1,
    "max_bin": 256,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "random_state": 42,
    "n_jobs": 4,
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_indexed(path):
    rows = pd.read_csv(path, index_col="row_id")
    if not rows.index.is_unique or rows.index.hasnans:
        raise ValueError(f"Expected unique, nonempty row IDs in {path}")
    return rows


@contextmanager
def score_writer(path):
    with (path.open("wb") as raw,
          gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=5, mtime=0) as gzip_stream,
          io.TextIOWrapper(gzip_stream, encoding="utf-8", newline="") as stream):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FINAL_COLUMNS)
        yield writer


def probabilities(model, rows):
    if not valid_feature_matrix(rows)[1].all():
        raise ValueError("Invalid retained model inputs")
    attack_index = list(model.classes_).index(1)
    scores = model.predict_proba(rows[FEATURES])[:, attack_index].astype(np.float64)
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid attack probability")
    return scores


def score_tests(path, model, threshold, tests):
    results = {}
    with score_writer(path) as writer:
        for name, filename in TESTS:
            available = tests[tests.dataset == ("UNSW-NB15" if name == TESTS[0][0] else name)]
            seen = set()
            labels, scores = [], []
            for chunk in pd.read_csv(ALIGNED / filename, chunksize=CHUNK):
                rows = chunk[chunk.row_id.isin(available.index)]
                ids = rows.row_id.tolist()
                if len(set(ids)) != len(ids) or seen.intersection(ids):
                    raise ValueError(f"Repeated test row in {name}")
                seen.update(ids)
                y = rows.label.to_numpy()
                expected = available.loc[ids]
                if not np.array_equal(y, expected.label) or not np.array_equal(rows.dataset, expected.dataset):
                    raise ValueError(f"Test assignments disagree in {name}")
                score = probabilities(model, rows) if ids else np.array([], dtype=float)
                writer.writerows((row_id, name, MODEL, label, value, threshold)
                                 for row_id, label, value in zip(ids, y, score.tolist(), strict=True))
                labels.append(y)
                scores.append(score)
            if len(seen) != len(available) or len(seen) != COUNTS[name]:
                raise ValueError(f"Wrong test coverage for {name}: {len(seen)}")
            results[name] = metrics(np.concatenate(labels), np.concatenate(scores), threshold)
            print(f"{name}: {len(seen):,} rows, AUROC {results[name]['AUROC']:.8f}", flush=True)
    if sum(result["rows"] for result in results.values()) != len(tests):
        raise ValueError("Test split contains unscored rows")
    return results


def combine(rf_path, xgb_path, destination, rf_threshold, xgb_threshold):
    with (gzip.open(rf_path, "rt", encoding="utf-8", newline="") as rf,
          gzip.open(xgb_path, "rt", encoding="utf-8", newline="") as xgb,
          score_writer(destination) as writer):
        count = 0
        for left, right in zip_longest(read_rows(rf, FINAL_COLUMNS), read_rows(xgb, FINAL_COLUMNS)):
            if left is None or right is None or (left[:2], left[3]) != (right[:2], right[3]):
                raise ValueError(f"Classifiers disagree on test row or label at prediction {count + 1}")
            for row, model, threshold in ((left, RF, rf_threshold), (right, MODEL, xgb_threshold)):
                if row[2] != model or float(row[5]) != threshold or not math.isfinite(float(row[4])):
                    raise ValueError(f"Invalid score or threshold for {model} on {row[0]}")
            writer.writerow(left)
            writer.writerow(right)
            count += 1
    if count != sum(COUNTS.values()):
        raise ValueError(f"Wrong combined prediction count: {count * 2}")
    return count


def main():
    started = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = [ROOT / name for name in ("split.csv.gz", "scores.csv.gz", "scores_legacy.csv.gz", "errors.csv")]
    hashes = {path.name: sha256(path) for path in inputs}
    baseline = json.loads((ROOT / "results/baseline/run_metadata.json").read_text(encoding="utf-8"))
    leakage = json.loads((ROOT / "results/splits/leakage_checks.json").read_text(encoding="utf-8"))
    if hashes["split.csv.gz"] != baseline["split_sha256"] or FEATURES != baseline["features"]:
        raise ValueError("Split or model inputs differ from the saved Random Forest experiment")
    if any(leakage["checks"].values()):
        raise ValueError("Saved leakage checks failed")
    assignments = read_indexed(inputs[0])
    if not assignments.split.isin(["train", "validation", "test"]).all():
        raise ValueError("Unexpected split assignment")
    development = assignments[assignments.split != "test"]
    if set(development.dataset) != {"UNSW-NB15"}:
        raise ValueError("Only UNSW-NB15 may supply development rows")
    aligned = read_indexed(ALIGNED / "unsw_train.csv.gz")
    selected = aligned.loc[development.index]
    if not np.array_equal(selected.label, development.label) or not valid_feature_matrix(selected)[1].all():
        raise ValueError("Development feature or label mismatch")
    train = selected[development.split == "train"]
    validation = selected[development.split == "validation"]
    if (len(train), len(validation)) != (68_048, 17_018):
        raise ValueError("Unexpected development counts")
    print(f"Fitting fixed parameters on {len(train):,} UNSW-NB15 rows", flush=True)
    model = xgboost.XGBClassifier(**PARAMETERS)
    timer = perf_counter()
    model.fit(train[FEATURES], train.label)
    fit_time = perf_counter() - timer
    timer = perf_counter()
    validation_scores = probabilities(model, validation)
    threshold = select_threshold(validation.label, validation_scores)
    validation_metrics = metrics(validation.label.to_numpy(), validation_scores, threshold)
    validation_time = perf_counter() - timer
    if validation_metrics["false_positive_rate"] > 0.05:
        raise ValueError("Selected threshold exceeds the validation FPR cap")
    print(f"Validation threshold {threshold!r}, FPR {validation_metrics['false_positive_rate']:.4%}", flush=True)
    xgb_path = ROOT / "scores_xgboost.csv.gz"
    combined_path = ROOT / "scores_with_xgboost.csv.gz"
    with staged_file(xgb_path) as xgb, staged_file(combined_path) as combined:
        timer = perf_counter()
        results = score_tests(xgb, model, threshold, assignments[assignments.split == "test"])
        scoring_time = perf_counter() - timer
        del assignments
        timer = perf_counter()
        pairs = combine(inputs[1], xgb, combined, baseline["threshold"], threshold)
        if hashes != {path.name: sha256(path) for path in inputs}:
            raise ValueError("An existing experiment input changed")
        output_hashes = {xgb_path.name: sha256(xgb), combined_path.name: sha256(combined)}
        xgb.replace(xgb_path)
        combined.replace(combined_path)
        verification_time = perf_counter() - timer
    metadata = {
        "classifier": "XGBClassifier",
        "fixed_parameters": PARAMETERS,
        "parameters": model.get_params(),
        "features": FEATURES,
        "training_dataset": "UNSW-NB15",
        "training_rows": len(train),
        "positive_label": 1,
        "threshold": threshold,
        "threshold_rule": baseline["threshold_rule"],
        "validation": validation_metrics,
        "tests": results,
        "seconds": {"fit": fit_time, "validation": validation_time, "scoring_and_metrics": scoring_time,
                    "combine_and_verify": verification_time, "total": perf_counter() - started},
        "versions": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "verification": {"test_rows_per_classifier": pairs, "combined_rows": pairs * 2,
                         "unchanged_input_sha256": hashes, "output_sha256": output_hashes},
    }
    (OUTPUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {pairs * 2:,} combined predictions with matching test rows and labels", flush=True)


if __name__ == "__main__":
    main()
