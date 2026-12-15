# Cross-Dataset Generalization of Machine Learning-Based Network Intrusion Detection Systems

**Daniel Garcia Mendez**\
University of Houston | COSC 4371: Security Analytics | Fall 2026

**[Read the Full Research Paper (PDF)](docs/research_paper.pdf)**

**How reliably do machine learning-based intrusion detection models generalize across heterogeneous network datasets?**

Every model ranked attacks less reliably outside its training dataset. **AUROC fell in all 12 external evaluations.** The largest drop came from XGBoost trained on TON_IoT. Its AUROC fell from 0.9902 on held-out TON_IoT flows to 0.2338 on UNSW-NB15, where benign flows often scored higher than attacks.

Six models (two algorithms trained separately on three sources) scored the same 741,410 held-out records each. That gives **18 evaluations and 4,448,460 predictions**. These are repeated evaluations of three benchmark cohorts.

## Results

AUROC measures how often an attack ranks above a benign flow, counting ties as half. Random ranking averages 0.5. Accuracy instead measures the fraction of correct decisions at a specific threshold.

| Algorithm | Training source | UNSW-NB15 test | CICIDS2017 test | TON_IoT test |
|---|---|---:|---:|---:|
| Random Forest | UNSW-NB15 | **0.7833** | 0.5096 | 0.4816 |
| Random Forest | CICIDS2017 | 0.7007 | **0.9490** | 0.5210 |
| Random Forest | TON_IoT | 0.2439 | 0.4748 | **0.9884** |
| XGBoost | UNSW-NB15 | **0.6798** | 0.5088 | 0.4834 |
| XGBoost | CICIDS2017 | 0.6645 | **0.9416** | 0.7689 |
| XGBoost | TON_IoT | 0.2338 | 0.5306 | **0.9902** |

Bold cells show performance on the training source's held-out test set. [Compare both AUROC heatmaps](results/figures/ranking.png) · [All metrics and counts](results/round_robin/model_comparison.csv) · [Detailed results and checker warnings](results/round_robin/results_summary.md)

![AUROC decreases from the blue in-domain point to the orange external point for every transfer](results/figures/decline.png)

Each row holds the trained model fixed and changes the test dataset. Labels show the external AUROC minus the in-domain AUROC. XGBoost transferred better from CICIDS2017 to TON_IoT, while Random Forest ranked attacks better when transferring from CICIDS2017 to UNSW-NB15.

## What a SOC would see

The source validation threshold capped false positives at 5% of benign flows. That cap did not carry over reliably.

- **Alert load.** TON_IoT-trained XGBoost flagged 309,820 of 502,243 benign CICIDS2017 flows (61.7%). At that rate an analyst queue could be overwhelmed.
- **Missed attacks.** CICIDS2017-trained Random Forest reached 0.7007 AUROC on UNSW-NB15 but missed 45,146 of 45,332 attacks (99.6%). Even moderate ranking performance can coexist with very low recall.

![Fraction of benign flows flagged and attack flows missed for each training and test pair](results/figures/errors.png)

Rows read from training source to test destination. Each panel uses its own class as the denominator. Flows do not map directly to incidents or analyst tickets. Before deployment, validate on local traffic, tune thresholds on a separate validation period, and measure alert volume and missed attacks on later labeled traffic.

## Experimental design

```mermaid
flowchart TD
    A[Audit three flow datasets] --> B[Align duration and directional packet counts]
    B --> C[Normalize labels and exclude invalid inputs]
    C --> D[Freeze three test cohorts and protect split boundaries]
    D --> E[Fit two classifiers per training source]
    E --> F[Select thresholds on source validation data]
    F --> G[Score all three test cohorts per model]
    G --> H[Compare ranking and threshold errors]
```

The pipeline retains the official UNSW test split and groups identical feature triples for the other sources. It checks every training and validation set against all test cohorts. The [methodology and counts](results/round_robin/experiment_design.md), [quality audits](results/audits/checkpoint_2b/audit_table.md), and [leakage report](results/round_robin/leakage_report.md) document the exclusions and grouping rules.

Only three shared features survived alignment. Collection tools, attack mixes, class prevalence and network populations differ across datasets. Exact matching cannot rule out related sessions or hosts. Filtering common triples also changes the training population. One fixed split per source cannot establish performance across time, isolate the cause of distribution shift, or demonstrate production readiness.

## Reproduce the study

From the repository root with Python 3.13.7, create an environment and activate it (PowerShell below).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m unittest discover -s src -v
python src/verify_results.py
```

The verifier checks saved predictions without training. To refit all six models on the tracked aligned data, run both commands.

```sh
python src/run_round_robin.py rf --frozen
python src/run_round_robin.py xgb --frozen
```

[Dataset sources and raw files](data/README.md) · [Reproduction and checksums](docs/reproducibility.md) · [AI assistance](docs/ai_usage.md) · [Repository audit](docs/audit.md)

The [October checkpoint PDF](archive/checkpoint/results_and_finish_plan.pdf) and [coursework instructions](archive/coursework.md) document earlier work. The final paper reports the December round-robin experiment.
