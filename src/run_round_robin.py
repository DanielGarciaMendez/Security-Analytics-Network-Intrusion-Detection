"""Fit or verify the round-robin models against the frozen assignments."""

import argparse
import gzip
import json
import platform
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier

from prepare_final_scores import FINAL_COLUMNS, ROOT, TEST_VALUES, read_rows, staged_file
from prepare_round_robin import DATASETS, OUT, SEED, SLUG, input_hashes, load_aligned
from preview_checkpoint_splits import CHUNK, FEATURES, valid_feature_matrix
from train_checkpoint_baseline import metrics, select_threshold
from train_xgboost_project11 import PARAMETERS, probabilities, score_writer, sha256


FACTORIES = {
    "rf": ("Random Forest", lambda: RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
    "xgb": ("XGBoost", lambda: xgboost.XGBClassifier(**PARAMETERS)),
}


def verify_manifest(frozen_only: bool = False) -> None:
    """For portable refits require aligned inputs and all splits, without coursework files."""
    manifest = json.loads((OUT / "splits/manifest.json").read_text())
    expected = manifest["inputs"]
    if frozen_only:
        expected = {k: v for k, v in expected.items() if k.startswith("data/processed/aligned/")}
        current = {k: sha256(ROOT / k) for k in expected if (ROOT / k).is_file()}
    else:
        current = input_hashes()
    if expected != current:
        changed = [key for key, value in expected.items() if current.get(key) != value]
        raise ValueError(f"Missing or changed historical inputs {changed}. See docs/reproducibility.md")
    for name, expected in manifest["splits"].items():
        if sha256(OUT / "splits" / name) != expected:
            raise ValueError(f"Frozen split changed: {name}")


def stable_predict(model, frame):
    if isinstance(model, RandomForestClassifier):
        n_jobs = model.n_jobs
        model.n_jobs = 1
        try:
            return probabilities(model, frame)
        finally:
            model.n_jobs = n_jobs
    return probabilities(model, frame)


def score(path, model, threshold, cohorts, column, historical=None):
    max_difference = 0.0
    with score_writer(path) as writer:
        for name, cohort in cohorts.items():
            for start in range(0, len(cohort), CHUNK):
                chunk = cohort.iloc[start:start + CHUNK]
                values = stable_predict(model, chunk)
                if historical is not None:
                    previous = stable_predict(historical, chunk)
                    max_difference = max(max_difference, float(np.max(np.abs(values - previous))))
                writer.writerows((row_id, TEST_VALUES[name], column, label, value, threshold)
                                 for row_id, label, value in zip(chunk.index, chunk.label, values.tolist(),
                                                                 strict=True))
    return max_difference


def verify_scores(path, cohorts, column, threshold):
    result = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = read_rows(stream, FINAL_COLUMNS)
        for name, cohort in cohorts.items():
            scores = np.empty(len(cohort))
            labels = cohort.label.to_numpy()
            for i, (row_id, label) in enumerate(zip(cohort.index, labels, strict=True)):
                row = next(rows, None)
                if row is None or row[:4] != [row_id, TEST_VALUES[name], column, str(label)]:
                    raise ValueError(f"Score row or label mismatch: {row_id}")
                value, cutoff = map(float, row[4:])
                if not 0 <= value <= 1 or cutoff != threshold:
                    raise ValueError(f"Invalid score or threshold: {row_id}")
                scores[i] = value
            result[name] = metrics(labels, scores, threshold)
        if next(rows, None) is not None:
            raise ValueError("Unexpected extra score rows")
    return result


def run_one(algorithm, source, aligned, cohorts, development, replay, *, frozen_only=False):
    column, factory = FACTORIES[algorithm]
    tag = f"{SLUG[source]}_{algorithm}"
    model_path = OUT / f"models/{tag}.joblib"
    score_path = OUT / f"scores/{tag}.csv.gz"
    metadata_path = OUT / f"metrics/{tag}.json"
    train = aligned.loc[development["train"]]
    validation = aligned.loc[development["validation"]]
    for frame in (train, validation):
        if set(frame.label) != {0, 1} or not valid_feature_matrix(frame)[1].all():
            raise ValueError(f"Invalid development cohort for {tag}")
    print(f"Fitting {tag} on {len(train):,} rows", flush=True)
    model = factory()
    timer = perf_counter()
    model.fit(train[FEATURES], train.label)
    elapsed = perf_counter() - timer
    validation_scores = stable_predict(model, validation)
    threshold = select_threshold(validation.label, validation_scores)
    validation_stats = metrics(validation.label.to_numpy(), validation_scores, threshold)
    if validation_stats["false_positive_rate"] > 0.05:
        raise ValueError(f"Validation FPR exceeded 5% for {tag}")
    historical = None
    if tag == "unsw_rf" and not frozen_only:
        historical = joblib.load(ROOT / "models/random_forest.joblib")["model"]
    with staged_file(score_path) as pending:
        max_difference = score(pending, model, threshold, cohorts, column, historical)
        if max_difference > 1e-12:
            raise ValueError(f"Refitted UNSW Random Forest differs from the saved model: {max_difference}")
        result = verify_scores(pending, cohorts, column, threshold)
        digest = sha256(pending)
        if replay:
            saved = json.loads(metadata_path.read_text())
            if digest != sha256(score_path) or threshold != saved["threshold"] or result != saved["tests"]:
                raise ValueError(f"Replay changed the saved scores, threshold or metrics for {tag}")
        else:
            with staged_file(model_path) as pending_model:
                joblib.dump({"model": model, "features": FEATURES, "threshold": threshold,
                             "positive_label": 1}, pending_model, compress=3)
                pending_model.replace(model_path)
            pending.replace(score_path)
    data = {
        "source": source, "classifier": column, "features": FEATURES, "positive_label": 1,
        "fit_seconds": elapsed, "training_rows": len(train), "training_attacks": int(train.label.sum()),
        "threshold": threshold, "validation": validation_stats, "tests": result,
        "params": model.get_params(), "score_sha256": digest,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    if historical is not None:
        data["saved_unsw_rf_max_score_difference_on_new_cohorts"] = max_difference
    if not replay:
        metadata_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(tag, f"threshold {threshold!r}, fit {elapsed:.2f}s, AUROCs",
          [round(result[name]["AUROC"], 6) for name in DATASETS], flush=True)
    return {"name": tag, "scores_sha256": digest, "threshold": threshold}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=FACTORIES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Verify the original run including historical inputs")
    mode.add_argument("--frozen", action="store_true", help="Verify refits from tracked aligned data and splits only")
    args = parser.parse_args()
    replay = args.replay or args.frozen
    verify_manifest(args.frozen)
    rows = load_aligned().set_index("row_id")
    expected = pd.read_csv(OUT / "splits/all_assignments.csv.gz", index_col="row_id")
    if (not expected.index.equals(rows.index) or not np.array_equal(rows.label, expected.label)
            or not np.array_equal(rows.dataset, expected.dataset)):
        raise ValueError("Frozen assignments and aligned rows disagree")
    cohorts = {name: rows.loc[expected.index[(expected.dataset == name) & (expected.split == "test")]]
               for name in DATASETS}
    reported = []
    for source in DATASETS:
        if args.algorithm == "xgb" and not (OUT / f"metrics/{SLUG[source]}_rf.json").is_file():
            raise ValueError("Complete Random Forest first")
        development = {role: expected.index[(expected.dataset == source) & (expected.split == role)]
                       for role in ("train", "validation")}
        active = (expected.split == "test") | (
            (expected.dataset == source) & expected.split.isin(development))
        source_split = pd.read_csv(OUT / f"splits/{SLUG[source]}.csv.gz", index_col="row_id")
        pd.testing.assert_frame_equal(expected.loc[active, ["dataset", "label", "split"]], source_split)
        reported.append(run_one(args.algorithm, source, rows, cohorts, development, replay,
                                frozen_only=args.frozen))
    verify_manifest(args.frozen)
    if replay:
        if reported != json.loads((OUT / f"metrics/replay_{args.algorithm}.json").read_text()):
            raise ValueError("Replay differs from the archived score hashes or thresholds")
        print("Verified all three saved runs")


if __name__ == "__main__":
    main()
