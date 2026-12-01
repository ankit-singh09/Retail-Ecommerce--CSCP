"""Load the segmentation and churn outputs into PostgreSQL and create the views.

Run from the repo root, after src/load_to_postgres.py:
    python src/load_model_outputs.py

Creates tables customer_segments and churn_predictions, and the views
monthly_revenue, segment_summary, churn_risk_summary and high_risk_customers.
"""

import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from load_to_postgres import SQL_DIR, copy_dataframe, get_engine, run_sql_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
PREDICTIONS_PATH = Path("data/processed/churn_predictions.csv")

SEGMENT_COLUMNS = {
    "Customer ID": "customer_id",
    "Country": "country",
    "Recency_Days": "recency_days",
    "Frequency": "frequency",
    "Monetary": "monetary",
    "Cluster_ID": "cluster_id",
    "Customer_Segment": "customer_segment",
    "Recommended_Action": "recommended_action",
}


def prepare_segments() -> pd.DataFrame:
    """Read the segment file and keep the columns the dashboard needs."""
    df = pd.read_csv(SEGMENTS_PATH, usecols=list(SEGMENT_COLUMNS))
    df = df.rename(columns=SEGMENT_COLUMNS)[list(SEGMENT_COLUMNS.values())]
    df["customer_id"] = df["customer_id"].astype(str)
    return df


def prepare_predictions() -> pd.DataFrame:
    """Read the out-of-fold churn predictions."""
    df = pd.read_csv(PREDICTIONS_PATH)
    df["customer_id"] = df["customer_id"].astype(str)
    return df[["customer_id", "churn_probability", "actual_churn", "risk_tier"]]


def main() -> None:
    engine = get_engine()
    run_sql_file(engine, SQL_DIR / "model_outputs_schema.sql")
    copy_dataframe(engine, prepare_segments(), "customer_segments")
    copy_dataframe(engine, prepare_predictions(), "churn_predictions")
    run_sql_file(engine, SQL_DIR / "dashboard_views.sql")

    with engine.connect() as conn:
        for name in ("customer_segments", "churn_predictions", "monthly_revenue",
                     "segment_summary", "churn_risk_summary", "high_risk_customers"):
            count = conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar()
            logger.info(f"{name}: {count:,} rows")


if __name__ == "__main__":
    main()
