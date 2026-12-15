"""Small regression fixtures for the December evaluation."""

import unittest

import numpy as np
import pandas as pd

from prepare_round_robin import DATASETS, group_holdout, verify_boundaries
from train_checkpoint_baseline import metrics, select_threshold


class RoundRobinTests(unittest.TestCase):
    def test_distinct_groups_stay_together(self):
        keys = np.repeat(np.arange(20), 3)
        left, right = group_holdout(np.arange(len(keys)), keys)
        self.assertEqual(len(set(keys[right])), 4)
        self.assertTrue(set(keys[left]).isdisjoint(keys[right]))

    def test_other_sources_test_rows_are_protected(self):
        rows = pd.DataFrame([(name, split, label) for name in DATASETS
                             for split in ("train", "validation", "test") for label in (0, 1)],
                            columns=["dataset", "split", "label"])
        keys = np.arange(len(rows))
        self.assertEqual(len(verify_boundaries(rows, keys)), 3)
        for i in (0, 2):
            with self.subTest(index=i), self.assertRaisesRegex(ValueError, "Prohibited overlap"):
                changed = keys.copy()
                changed[i] = keys[-1]
                verify_boundaries(rows, changed)

    def test_metrics_include_threshold_equality(self):
        result = metrics(np.array([0, 0, 1, 1]), np.array([.1, .6, .4, .9]), .6)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["AUROC"], .75)
        self.assertAlmostEqual(result["AP"], 5 / 6)
        for key in ("precision", "recall", "false_positive_rate"):
            self.assertEqual(result[key], .5)

    def test_validation_allows_exactly_five_percent(self):
        self.assertEqual(select_threshold([0]*20 + [1], [.1]*19 + [.8, .9]), .8)

    def test_invalid_validation(self):
        for labels, scores in [([0, 0], [.2, .5]), ([0, 1], [np.nan, .5])]:
            with self.assertRaises(ValueError):
                select_threshold(labels, scores)
