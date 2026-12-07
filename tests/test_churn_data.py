"""Tests for the leakage-free churn dataset in src/modeling/churn_data.py."""

import pandas as pd

from src.modeling.churn_data import engineer_churn_features, get_temporal_cutoff


def line(customer, invoice, date, qty=1, price=10.0):
    return {
        "Customer ID": customer, "Invoice": invoice, "InvoiceDate": pd.Timestamp(date),
        "Quantity": qty, "Price": price, "TotalAmount": qty * price,
        "Country": "United Kingdom", "StockCode": "85123A", "Item_Category": "Merchandise",
        "Is_Registered": True, "Is_Cancelled": invoice.startswith("C"),
    }


def make_df() -> pd.DataFrame:
    """Last date is 1 Mar, so a 30-day window gives a cutoff of 30 Jan."""
    rows = [
        line("P", "I1", "2011-01-02"), line("P", "I2", "2011-01-20"),
        line("P", "I3", "2011-02-10"),  # buys again after the cutoff, so not churned
        line("Q", "I4", "2011-01-05"),  # never returns, so churned
        line("R", "I5", "2011-02-12"),  # first purchase after the cutoff, not in the data set
        line("T", "I6", "2011-01-28"),
        line("U", "I7", "2011-03-01"),  # sets the last date in the data
    ]
    return pd.DataFrame(rows)


def run(days=30) -> pd.DataFrame:
    feats = engineer_churn_features(make_df(), cutoff_days=days)
    return feats.set_index(feats["customer_id"].astype(str))


def test_cutoff_is_last_date_minus_the_window():
    assert get_temporal_cutoff(make_df(), cutoff_days=30) == pd.Timestamp("2011-01-30")
    assert get_temporal_cutoff(make_df(), cutoff_days=60) == pd.Timestamp("2010-12-31")


def test_churn_label_comes_from_the_period_after_the_cutoff():
    feats = run()
    assert feats.loc["P", "churn"] == 0
    assert feats.loc["Q", "churn"] == 1
    assert feats.loc["T", "churn"] == 1


def test_customers_first_seen_after_the_cutoff_are_excluded():
    feats = run()
    assert "R" not in feats.index
    assert "U" not in feats.index


def test_features_use_only_data_before_the_cutoff():
    feats = run()
    # T last bought on 28 Jan, two days before the 30 Jan cutoff
    assert feats.loc["T", "recency_days"] == 2.0
    # P bought twice before the cutoff; the 10 Feb purchase must not count
    assert feats.loc["P", "frequency"] == 2
    assert (feats["recency_days"] >= 0).all()
