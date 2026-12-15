# Cross-dataset round-robin results

The row is the training source and the column is the fixed held-out destination. The diagonal is the in-domain comparison for that source. Every model scored all three cohorts, with identical test IDs and labels per destination. The original checkpoint used larger CICIDS2017 and TON_IoT cohorts, so its external AUROCs answer a different test-population question.

[Design and split counts](experiment_design.md) · [Leakage audit](leakage_report.md)

## Random Forest AUROC [95% CI]

| Training source | UNSW-NB15 | CICIDS2017 | TON_IoT |
|---|---:|---:|---:|
| UNSW-NB15 | 0.7833 [0.7797, 0.7866] | 0.5096 [0.5079, 0.5111] | 0.4816 [0.4749, 0.4882] |
| CICIDS2017 | 0.7007 [0.6972, 0.7042] | 0.9490 [0.9485, 0.9496] | 0.5210 [0.5138, 0.5278] |
| TON_IoT | 0.2439 [0.2405, 0.2473] | 0.4748 [0.4732, 0.4762] | 0.9884 [0.9871, 0.9896] |

## XGBoost AUROC [95% CI]

| Training source | UNSW-NB15 | CICIDS2017 | TON_IoT |
|---|---:|---:|---:|
| UNSW-NB15 | 0.6798 [0.6757, 0.6836] | 0.5088 [0.5067, 0.5106] | 0.4834 [0.4775, 0.4897] |
| CICIDS2017 | 0.6645 [0.6608, 0.6684] | 0.9416 [0.9411, 0.9423] | 0.7689 [0.7626, 0.7749] |
| TON_IoT | 0.2338 [0.2304, 0.2373] | 0.5306 [0.5286, 0.5324] | 0.9902 [0.9894, 0.9911] |

## Validation thresholds

| Classifier | Source | Threshold | Validation FPR |
|---|---|---:|---:|
| Random Forest | UNSW-NB15 | 0.9426192528735631 | 4.9895% |
| Random Forest | CICIDS2017 | 0.3941369047619048 | 4.8678% |
| Random Forest | TON_IoT | 0.8181630515249328 | 4.9055% |
| XGBoost | UNSW-NB15 | 0.8069247603416443 | 4.7536% |
| XGBoost | CICIDS2017 | 0.4733582139015198 | 3.5397% |
| XGBoost | TON_IoT | 0.7398528456687927 | 4.9055% |

## External AUROC declines

Decline is the in-domain AUROC minus the external AUROC for the same fitted model. Exploratory YES applies at a drop of at least 0.050, NO at zero or less, and UNDECIDED between. The thresholds have no independently verified prespecification. The checker's 95% intervals are row-bootstrap intervals for individual cells.

| Classifier | Source | Destination | Decline | Exploratory verdict |
|---|---|---|---:|---|
| Random Forest | UNSW-NB15 | CICIDS2017 | +0.2737 | YES |
| Random Forest | UNSW-NB15 | TON_IoT | +0.3017 | YES |
| XGBoost | UNSW-NB15 | CICIDS2017 | +0.1710 | YES |
| XGBoost | UNSW-NB15 | TON_IoT | +0.1964 | YES |
| Random Forest | CICIDS2017 | UNSW-NB15 | +0.2484 | YES |
| Random Forest | CICIDS2017 | TON_IoT | +0.4281 | YES |
| XGBoost | CICIDS2017 | UNSW-NB15 | +0.2771 | YES |
| XGBoost | CICIDS2017 | TON_IoT | +0.1727 | YES |
| Random Forest | TON_IoT | UNSW-NB15 | +0.7444 | YES |
| Random Forest | TON_IoT | CICIDS2017 | +0.5135 | YES |
| XGBoost | TON_IoT | UNSW-NB15 | +0.7565 | YES |
| XGBoost | TON_IoT | CICIDS2017 | +0.4597 | YES |

## Presentation takeaway

AUROC fell on 12 of 12 external evaluations. The lowest external AUROC was 0.2338 for XGBoost trained on TON_IoT and tested on UNSW-NB15.
XGBoost had higher AUROC in 3 of the six external directions. These comparisons are descriptive.

Different flow collectors, attack mixes and measurement conventions may affect transfer. Exact overlap checks cover the three recorded inputs. Host/session independence and the cause of any AUROC decline remain unverified.

## Course checker

Each source has a separate checker-compatible split because only that source's development roles belong in its run. The destination cohorts remain fixed. The published checkpoint error sample was outside the scope of these new checks, so no error file was passed.

### UNSW-NB15

[Complete checker output](checker_outputs/unsw.txt)

- value TON_IoT, column Random Forest: AUROC 0.4816 is below 0.5. The labels or the score direction may be inverted; check both before submitting.
- value TON_IoT, column Random Forest: no better than a random scorer on AP or AUROC. Name this cell and give one reason below your results table in section 1(d).
- value TON_IoT, column XGBoost: AUROC 0.4834 is below 0.5. The labels or the score direction may be inverted; check both before submitting.
- value TON_IoT, column XGBoost: no better than a random scorer on AP or AUROC. Name this cell and give one reason below your results table in section 1(d).
- No --errors given; the error sample was not checked.

### CICIDS2017

[Complete checker output](checker_outputs/cicids2017.txt)

- No --errors given; the error sample was not checked.

### TON_IoT

[Complete checker output](checker_outputs/ton_iot.txt)

- value UNSW-NB15 official test, column Random Forest: AUROC 0.2439 is below 0.5. The labels or the score direction may be inverted; check both before submitting.
- value UNSW-NB15 official test, column Random Forest: no better than a random scorer on AP or AUROC. Name this cell and give one reason below your results table in section 1(d).
- value CICIDS2017, column Random Forest: AUROC 0.4748 is below 0.5. The labels or the score direction may be inverted; check both before submitting.
- value CICIDS2017, column Random Forest: no better than a random scorer on AP or AUROC. Name this cell and give one reason below your results table in section 1(d).
- value TON_IoT, column Random Forest: AP at or above 0.99. Name the leakage check you ran and its result in section 1(c).
- value UNSW-NB15 official test, column XGBoost: AUROC 0.2338 is below 0.5. The labels or the score direction may be inverted; check both before submitting.
- value UNSW-NB15 official test, column XGBoost: no better than a random scorer on AP or AUROC. Name this cell and give one reason below your results table in section 1(d).
- value TON_IoT, column XGBoost: AP, AUROC at or above 0.99. Name the leakage check you ran and its result in section 1(c).
- No --errors given; the error sample was not checked.

Cells at or below a random scorer on AUROC or AP:

- Random Forest UNSW-NB15 → TON_IoT, AUROC 0.4816, AP 0.8199, random AP 0.7564.
- XGBoost UNSW-NB15 → TON_IoT, AUROC 0.4834, AP 0.8112, random AP 0.7564.
- Random Forest TON_IoT → UNSW-NB15, AUROC 0.2439, AP 0.4219, random AP 0.5506.
- Random Forest TON_IoT → CICIDS2017, AUROC 0.4748, AP 0.1941, random AP 0.2015.
- XGBoost TON_IoT → UNSW-NB15, AUROC 0.2338, AP 0.4361, random AP 0.5506.

Binary labels and the attack-positive probability direction were verified against the source mapping. The three aligned inputs may rank destination attack flows poorly where their distributions differ from the training source. No scores were reversed or tuned.

To check the strongest ranking reversal (TON_IoT → UNSW-NB15), the saved attack-probability medians by actual label were:

| Classifier | Benign (0) | Attack (1) |
|---|---:|---:|
| Random Forest | 0.825940 | 0.328720 |
| XGBoost | 0.770918 | 0.004866 |

For checker warnings at 0.99 or above, the frozen overlap audit found zero exact training/validation and training/test matches in the affected sources. [Audit and limits](leakage_report.md)
