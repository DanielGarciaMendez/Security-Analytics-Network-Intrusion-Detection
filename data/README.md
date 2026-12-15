# Dataset provenance

The score audit needs only the tracked results. Frozen refits also use the four tracked files in `processed/aligned/`. For raw replay, obtain the following from the providers and extract **11 CSVs** under `data/raw/`. Preserve filenames and row order.

| Provider | Folder under raw | Required files |
|---|---|---|
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | unsw_nb15 | UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv |
| [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) | cicids2017 | All eight CSVs from MachineLearningCSV.zip, directly in this folder |
| [TON_IoT](https://research.unsw.edu.au/projects/toniot-datasets) | ton_iot | train_test_network.csv from the network train/test subset |

The [aligner](../src/prepare_shared_features.py) converts microseconds to seconds for CICIDS2017 and maps BENIGN to 0 and other nonempty labels to 1. UNSW and TON use binary labels. [Mapping and quality counts](../results/feature_alignment_summary.txt) precede exclusions. Use the [replay instructions](../docs/reproducibility.md) to compare with saved files in place.

## Use and attribution

UNSW grants academic research use and asks users to cite the five UNSW-NB15 and eight TON_IoT papers listed on its respective pages. Commercial use requires contacting the rights holders. UNB makes CICIDS2017 available for research and requests citation of Sharafaldin, Lashkari and Ghorbani (ICISSP 2018), *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*.

Follow the full citation lists and terms at the linked provider pages. These statements do not establish permission to redistribute aligned records or row-level derivatives publicly. Review those rights and complete citations before release. Raw data remains local.
