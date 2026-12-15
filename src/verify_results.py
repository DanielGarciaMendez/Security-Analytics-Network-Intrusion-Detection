"""Audit the frozen predictions without loading pickles, training or writing files."""

import json

import pandas as pd

from prepare_round_robin import DATASETS, OUT, SLUG
from report_round_robin import collect
from run_round_robin import FACTORIES, verify_scores
from train_xgboost_project11 import sha256


def verify_results() -> int:
    """Match every score to a held-out ID and recompute the comparison table."""
    manifest = json.loads((OUT / "splits/manifest.json").read_text())
    for name, digest in manifest["splits"].items():
        if sha256(OUT / "splits" / name) != digest:
            raise ValueError(f"Changed split file: {name}")
    rows = pd.read_csv(OUT / "splits/all_assignments.csv.gz", index_col="row_id")
    if not rows.index.is_unique:
        raise ValueError("Repeated assignment ID")
    test = rows[rows.split == "test"]
    cohorts = {name: test[test.dataset == name] for name in DATASETS}
    # Rebuild every table field, including the intervals from the original checker logs.
    records, _ = collect(list(FACTORIES))
    expected = pd.DataFrame(records).astype({"ci_low": float, "ci_high": float})
    table = pd.read_csv(OUT / "model_comparison.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(table, expected, rtol=0, atol=1e-12)
    total = 0
    for source in DATASETS:
        for algorithm, (classifier, _) in FACTORIES.items():
            tag = f"{SLUG[source]}_{algorithm}"
            meta = json.loads((OUT / f"metrics/{tag}.json").read_text())
            path = OUT / f"scores/{tag}.csv.gz"
            result = verify_scores(path, cohorts, classifier, meta["threshold"])
            if result != meta["tests"]:
                raise ValueError(f"Recomputed metrics differ for {tag}")
            total += sum(stats["rows"] for stats in result.values())
            print(f"Verified {tag}", flush=True)
    return total


if __name__ == "__main__":
    print(f"Verified {verify_results():,} predictions")
