"""Export the dashboard tables from PostgreSQL to CSV files for Power BI.

Run from the repo root, after src/load_model_outputs.py:
    python src/export_dashboard_data.py

Writes six files to data/processed/dashboard/. Power BI reads these files, so the
dashboard can be opened and refreshed without a database.
"""

import logging
from pathlib import Path

import pandas as pd

from load_to_postgres import get_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("data/processed/dashboard")

QUERIES = {
    "monthly_revenue": "SELECT * FROM monthly_revenue",
    "segment_summary": "SELECT * FROM segment_summary",
    "churn_risk_summary": "SELECT * FROM churn_risk_summary",
    "high_risk_customers": "SELECT * FROM high_risk_customers",
    # Net sales by country (merchandise only), for the Overview page.
    "country_revenue": """
        SELECT country,
               ROUND(SUM(total_amount), 2)                              AS net_revenue,
               COUNT(DISTINCT invoice) FILTER (WHERE NOT is_cancelled)  AS orders
        FROM retail_clean
        WHERE item_category = 'Merchandise'
        GROUP BY country
        ORDER BY net_revenue DESC
    """,
    # One row per segmented customer, with the churn risk tier for slicers.
    # Customers who first bought after the churn cutoff have no prediction.
    "customers": """
        SELECT s.customer_id, s.country, s.customer_segment, s.recommended_action,
               s.recency_days, s.frequency, s.monetary,
               p.churn_probability,
               COALESCE(p.risk_tier, 'Not scored') AS risk_tier
        FROM customer_segments s
        LEFT JOIN churn_predictions p USING (customer_id)
        ORDER BY s.customer_id
    """,
}


def main() -> None:
    engine = get_engine()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, query in QUERIES.items():
        df = pd.read_sql(query, engine)
        df.to_csv(OUT_DIR / f"{name}.csv", index=False)
        logger.info(f"Wrote {name}.csv ({len(df):,} rows)")


if __name__ == "__main__":
    main()
