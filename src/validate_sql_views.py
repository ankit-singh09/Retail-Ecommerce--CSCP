"""Check the dashboard views against the same figures calculated with pandas.

Run after src/load_model_outputs.py:
    python src/validate_sql_views.py
"""

import pandas as pd

from load_to_postgres import get_engine

CLEAN_PATH = "data/interim/online_retail_cleaned.csv.gz"
SEGMENTS_PATH = "data/processed/customer_segments.csv"
PREDICTIONS_PATH = "data/processed/churn_predictions.csv"


def within(a, b, tolerance: float) -> bool:
    """True if two aligned series agree everywhere within the tolerance."""
    return bool(((a.astype(float) - b).abs() < tolerance).all())


def report(name: str, ok: bool) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return ok


def main() -> None:
    engine = get_engine()
    seg = pd.read_csv(SEGMENTS_PATH)
    pred = pd.read_csv(PREDICTIONS_PATH)
    results = []

    # segment_summary
    sql = pd.read_sql("SELECT * FROM segment_summary", engine).set_index("customer_segment")
    py = seg.groupby("Customer_Segment").agg(
        customers=("Customer ID", "count"), spend=("Monetary", "sum")
    ).reindex(sql.index)
    results.append(report("segment customer counts", (sql["customers"] == py["customers"]).all()))
    results.append(report("segment total spend (within 0.01)",
                          within(sql["total_net_spend"], py["spend"], 0.011)))
    results.append(report("segment counts add up to all customers",
                          sql["customers"].sum() == len(seg)))

    # churn_risk_summary and high_risk_customers
    risk = pd.read_sql("SELECT * FROM churn_risk_summary", engine).set_index("risk_tier")
    py_risk = pred.groupby("risk_tier").agg(
        n=("customer_id", "count"), r=("actual_churn", "mean")
    ).reindex(risk.index)
    results.append(report("risk tier counts", (risk["customers"] == py_risk["n"]).all()))
    results.append(report("risk tier actual churn rate (within 0.1)",
                          within(risk["actual_churn_rate_pct"], py_risk["r"] * 100, 0.11)))
    high = pd.read_sql("SELECT * FROM high_risk_customers", engine)
    expected_high = (pred["risk_tier"] == "High Risk").sum()
    results.append(report("high-risk list size", len(high) == expected_high))
    results.append(report("high-risk list sorted by probability",
                          high["churn_probability"].astype(float).is_monotonic_decreasing))
    unsegmented = (high["customer_segment"] == "Not segmented").sum()
    print(f"      high-risk customers without a segment: {unsegmented}")

    # monthly_revenue
    clean = pd.read_csv(CLEAN_PATH, usecols=["InvoiceDate", "Item_Category", "TotalAmount"])
    clean = clean[clean["Item_Category"] == "Merchandise"]
    clean["month"] = pd.to_datetime(clean["InvoiceDate"]).dt.to_period("M").astype(str)
    py_rev = clean.groupby("month")["TotalAmount"].sum()
    rev = pd.read_sql("SELECT * FROM monthly_revenue", engine)
    rev["month"] = pd.to_datetime(rev["month"]).dt.to_period("M").astype(str)
    rev = rev.set_index("month")
    results.append(report("monthly revenue: same months", set(rev.index) == set(py_rev.index)))
    results.append(report("monthly net revenue (within 0.05)",
                          within(rev["net_revenue"], py_rev.reindex(rev.index), 0.05)))

    print("RESULT:", "ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
