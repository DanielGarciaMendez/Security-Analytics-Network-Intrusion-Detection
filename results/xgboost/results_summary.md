# XGBoost cross-dataset evaluation

XGBoost used the same UNSW-NB15 assignments as Random Forest (68,048 training rows and 17,018 validation rows), with duration in seconds and forward and backward packet counts. Its fixed CPU histogram configuration used 200 trees, depth 4, learning rate 0.05, full row and feature sampling, and seed 42. The configuration was set before external scoring. No external rows were used for fitting or tuning.

The validation-selected threshold was `0.8069247603416443` at 4.7536% empirical validation FPR. The shared selection rule chooses the lowest observed validation threshold satisfying the 5% cap, with ties kept together. Validation AUROC was 0.940631. Training took 0.538 seconds. [Full parameters, timing, and validation metrics](run_metadata.json)

## AUROC comparison

| Test dataset | Rows | Random Forest AUROC | XGBoost AUROC |
|---|---:|---:|---:|
| UNSW-NB15 official test | 82,332 | 0.7833 [0.7797, 0.7866] | 0.6798 [0.6757, 0.6836] |
| CICIDS2017 | 2,830,628 | 0.5048 [0.5040, 0.5057] | 0.5024 [0.5015, 0.5034] |
| TON_IoT | 211,043 | 0.5169 [0.5144, 0.5195] | 0.5330 [0.5304, 0.5351] |

Brackets show the course checker's 95% per-cell bootstrap intervals. The checker does not compute paired intervals for the difference between classifiers.

## AUROC decline from each classifier's UNSW-NB15 baseline

The drops use full-precision AUROC point estimates. The exploratory decision rule assigns YES for a drop of at least 0.050, NO for a drop of zero or less, and UNDECIDED otherwise. The original independently prespecified thresholds remain unverified.

| External dataset | Random Forest drop | Exploratory verdict | XGBoost drop | Exploratory verdict |
|---|---:|---|---:|---|
| CICIDS2017 | +0.2784 | YES | +0.1773 | YES |
| TON_IoT | +0.2663 | YES | +0.1467 | YES |

## XGBoost operating-point results

| Test dataset | Average precision | Precision | Recall | FPR | Confusion matrix [[TN, FP], [FN, TP]] |
|---|---:|---:|---:|---:|---|
| UNSW-NB15 official test | 0.696060 | 0.708012 | 0.204491 | 0.103324 | `[[33177, 3823], [36062, 9270]]` |
| CICIDS2017 | 0.262000 | 0.172348 | 0.342906 | 0.403997 | `[[1354705, 918277], [366426, 191220]]` |
| TON_IoT | 0.805788 | 0.744209 | 0.619834 | 0.686180 | `[[15691, 34309], [61223, 99820]]` |

At the unchanged validation threshold, XGBoost's FPR reached 40.40% on CICIDS2017 and 68.62% on TON_IoT. The 5% validation cap applies to UNSW-NB15 validation.

## Presentation takeaway

With both classifiers trained on UNSW-NB15, XGBoost's external AUROC was 0.0024 lower on CICIDS2017 and 0.0161 higher on TON_IoT compared with Random Forest. XGBoost had smaller drops on both datasets and a lower source-test AUROC. External AUROC compares discrimination directly, while baseline-relative drops measure the change from each classifier's own source performance. These point comparisons do not establish significance or performance in other environments.

## Verification

Each classifier scored 3,124,003 identical test rows with matching labels. The combined file contains 6,248,006 finite predictions. The published Random Forest inputs retained their original hashes.

The combined checker validated the error sample and printed no warnings.

[Complete combined checker output](final_checker_output.txt)
