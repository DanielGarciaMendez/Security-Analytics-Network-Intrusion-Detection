# Round-robin experiment design

The checkpoint used all retained CICIDS2017 and TON_IoT rows as test data. Reusing those assignments for training would contaminate evaluation, and comparing published AUROC directly with the new external cohorts would confound the test population. The published experiment is preserved. Each round-robin row fits the same algorithm on one source and uses the same three fixed test cohorts. The official UNSW test and historical UNSW development IDs are retained. UNSW models are refit using those historical assignments and rescored on the fixed cohorts.

For CICIDS2017 and TON_IoT, a single GroupShuffleSplit with seed 42 holds out 20% of distinct valid exact feature triples as test groups. The group percentage is distinct from the row percentage. Test cohorts are fixed before fitting, without labels, model scores or retrying a favorable split. Remove all external development rows whose feature triples occur in any fixed test cohort. Then use GroupShuffleSplit with seed 42 to reserve 20% of remaining groups for validation. The historical UNSW development rows already satisfy this policy. The policy allows overlap between test cohorts and between different models' development sets.

Common inputs are duration in seconds and the two directional packet counts. The raw mappings were replayed using the existing aligner and checked against saved inputs: UNSW dur/spkts/dpkts, CICIDS Flow Duration divided by 1,000,000 and Total Fwd/Backward Packets, and TON duration/src_pkts/dst_pkts. Binary labels were verified against the raw mappings (0 benign, 1 attack). Missing, nonnumeric, infinite or negative feature rows are excluded. Zero is valid. No scaling, imputation, feature selection or resampling is applied. The fixed models use the same Random Forest or XGBoost settings across sources. Each threshold is selected on its own source validation set at empirical FPR at most 5%.

## Frozen counts

| Dataset | Role | Exclusion reason | Rows | Benign | Attack | Attack % |
|---|---|---|---:|---:|---:|---:|
| CICIDS2017 | excluded | invalid_aligned_input | 115 | 115 | 0 | 0.00% |
| CICIDS2017 | excluded | matches_any_test_feature_triple | 178,286 | 136,023 | 42,263 | 23.71% |
| CICIDS2017 | test |  | 628,974 | 502,243 | 126,731 | 20.15% |
| CICIDS2017 | train |  | 1,583,236 | 1,277,056 | 306,180 | 19.34% |
| CICIDS2017 | validation |  | 440,132 | 357,660 | 82,472 | 18.74% |
| TON_IoT | excluded | matches_any_test_feature_triple | 62,829 | 12,602 | 50,227 | 79.94% |
| TON_IoT | test |  | 30,104 | 7,334 | 22,770 | 75.64% |
| TON_IoT | train |  | 96,356 | 25,090 | 71,266 | 73.96% |
| TON_IoT | validation |  | 21,754 | 4,974 | 16,780 | 77.14% |
| UNSW-NB15 | excluded | historical_unsw_exclusion | 90,275 | 15,746 | 74,529 | 82.56% |
| UNSW-NB15 | test |  | 82,332 | 37,000 | 45,332 | 55.06% |
| UNSW-NB15 | train |  | 68,048 | 32,197 | 35,851 | 52.68% |
| UNSW-NB15 | validation |  | 17,018 | 8,057 | 8,961 | 52.66% |
