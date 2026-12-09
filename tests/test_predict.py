"""Tests for src/modeling/predict.py."""

import os
import unittest

import pandas as pd

from src.modeling.predict import assign_risk_tier, load_churn_model, predict_churn

MODEL_PATH = "models/churn_model.pkl"
DATA_PATH = "data/processed/customer_churn_features.csv"


class TestPredictModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.path.exists(MODEL_PATH)
        assert os.path.exists(DATA_PATH)
        cls.model = load_churn_model(MODEL_PATH)
        cls.sample_df = pd.read_csv(DATA_PATH).head(20)

    def test_load_model(self):
        self.assertTrue(hasattr(self.model, "predict_proba"))

    def test_assign_risk_tier(self):
        self.assertEqual(assign_risk_tier(0.85), "High Risk")
        self.assertEqual(assign_risk_tier(0.55), "Medium Risk")
        self.assertEqual(assign_risk_tier(0.20), "Low Risk")

    def test_risk_tier_boundaries(self):
        self.assertEqual(assign_risk_tier(0.3999), "Low Risk")
        self.assertEqual(assign_risk_tier(0.40), "Medium Risk")
        self.assertEqual(assign_risk_tier(0.6999), "Medium Risk")
        self.assertEqual(assign_risk_tier(0.70), "High Risk")

    def test_predict_churn_output(self):
        preds = predict_churn(self.sample_df, model_path=MODEL_PATH)
        self.assertEqual(len(preds), len(self.sample_df))
        expected_cols = {"customer_id", "churn_probability", "churn_prediction", "risk_tier"}
        self.assertTrue(expected_cols.issubset(preds.columns))
        self.assertTrue(preds["churn_probability"].between(0.0, 1.0).all())
        self.assertTrue(set(preds["churn_prediction"].unique()).issubset({0, 1}))
        self.assertTrue(
            set(preds["risk_tier"].unique()).issubset({"High Risk", "Medium Risk", "Low Risk"})
        )


if __name__ == "__main__":
    unittest.main()
