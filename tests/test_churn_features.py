"""Tests for data/processed/customer_churn_features.csv."""

import os
import unittest

import pandas as pd

CHURN_DATA_PATH = "data/processed/customer_churn_features.csv"


class TestChurnFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.path.exists(CHURN_DATA_PATH)
        cls.df = pd.read_csv(CHURN_DATA_PATH)

    def test_shape(self):
        self.assertGreater(len(self.df), 5000)
        self.assertEqual(self.df.shape[1], 21)

    def test_no_nulls(self):
        self.assertEqual(self.df.isnull().sum().sum(), 0)

    def test_unique_customers(self):
        self.assertEqual(self.df["customer_id"].nunique(), len(self.df))

    def test_churn_values(self):
        self.assertEqual(set(self.df["churn"].unique()), {0, 1})

    def test_feature_ranges(self):
        self.assertTrue((self.df["recency_days"] >= 0).all())
        self.assertTrue((self.df["frequency"] >= 1).all())
        self.assertTrue((self.df["tenure_days"] >= 0).all())
        self.assertTrue(self.df["cancellation_rate"].between(0, 1).all())
        self.assertTrue(self.df["momentum_spend_ratio"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
