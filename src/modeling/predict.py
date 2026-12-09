"""Score customers with the saved churn model."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = "models/churn_model.pkl"
DEFAULT_DATA_PATH = "data/processed/customer_churn_features.csv"
DEFAULT_OUTPUT_PATH = "data/processed/customer_churn_predictions.csv"


def load_churn_model(model_path=DEFAULT_MODEL_PATH):
    """Load the saved model file."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def assign_risk_tier(prob):
    """Group churn probability into High, Medium, or Low Risk."""
    if prob >= 0.70:
        return "High Risk"
    if prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def predict_churn(df, model_path=DEFAULT_MODEL_PATH, threshold=0.50):
    """Return churn probability, prediction, and risk tier for each row."""
    model = load_churn_model(model_path)
    drop_cols = [c for c in ["customer_id", "churn"] if c in df.columns]
    X = df.drop(columns=drop_cols)

    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= threshold).astype(int)

    results = pd.DataFrame({
        "churn_probability": np.round(proba, 4),
        "churn_prediction": preds,
        "risk_tier": [assign_risk_tier(p) for p in proba],
    })
    if "customer_id" in df.columns:
        results.insert(0, "customer_id", df["customer_id"].values)
    return results


def run_batch_inference(
    input_path=DEFAULT_DATA_PATH,
    output_path=DEFAULT_OUTPUT_PATH,
    model_path=DEFAULT_MODEL_PATH,
):
    """Score all rows in input_path and save predictions CSV."""
    df = pd.read_csv(input_path)
    preds_df = predict_churn(df, model_path=model_path)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(out, index=False)

    print(f"Saved {len(preds_df):,} predictions to {out}")
    print(preds_df["risk_tier"].value_counts().to_string())
    return preds_df


if __name__ == "__main__":
    run_batch_inference()
