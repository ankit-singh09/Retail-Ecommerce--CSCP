"""Tests for the RFM features in src/features.py."""

import pandas as pd

from src.features import build_rfm_features


def line(customer, invoice, date, qty, price, registered=True, category="Merchandise",
         stock="85123A"):
    """One cleaned transaction line."""
    return {
        "Customer ID": customer, "Invoice": invoice, "InvoiceDate": pd.Timestamp(date),
        "Quantity": qty, "Price": price, "TotalAmount": round(qty * price, 2),
        "Country": "United Kingdom", "StockCode": stock, "Item_Category": category,
        "Is_Registered": registered, "Is_Cancelled": invoice.startswith("C"),
    }


def make_clean() -> pd.DataFrame:
    rows = [
        # Customer A: 2 completed invoices (20 + 30), 1 return (-10), 1 postage line
        line("100", "I1", "2011-01-01 10:00", 2, 10.0),
        line("100", "I2", "2011-01-10 10:00", 3, 10.0),
        line("100", "C1", "2011-01-12 10:00", -1, 10.0),
        line("100", "I2", "2011-01-10 10:00", 1, 15.0, category="Postage/Shipping", stock="POST"),
        # Customer B: one invoice
        line("200", "I3", "2011-01-05 10:00", 1, 5.0),
        # Customer C: returns exceed purchases, so net spend is negative
        line("300", "I4", "2011-01-03 10:00", 1, 5.0),
        line("300", "C2", "2011-01-04 10:00", -2, 10.0),
        # Guest: no stable customer, must be ignored
        line("GUEST_I9", "I9", "2011-01-14 10:00", 5, 10.0, registered=False),
    ]
    # Extra registered customers so score bins can be formed
    for i in range(6):
        rows.append(line(str(400 + i), f"J{i}", f"2011-01-{2 + i:02d} 10:00", 1 + i, 4.0))
    return pd.DataFrame(rows)


def run_rfm() -> pd.DataFrame:
    return build_rfm_features(make_clean(), snapshot_date=pd.Timestamp("2011-01-15"))


def test_guests_and_negative_net_customers_are_excluded():
    ids = set(run_rfm()["Customer ID"].astype(str))
    assert "GUEST_I9" not in ids
    assert "300" not in ids  # net spend below zero
    assert {"100", "200"} <= ids


def test_recency_frequency_and_monetary_values():
    rfm = run_rfm().set_index(run_rfm()["Customer ID"].astype(str))
    a = rfm.loc["100"]
    assert a["Recency_Days"] == 5  # last completed purchase 10 Jan, snapshot 15 Jan
    assert a["Frequency"] == 2  # completed invoices only, the return is not counted
    assert a["Gross_Monetary"] == 50.0
    assert a["Monetary"] == 40.0  # 50 purchases minus the 10 return
    assert a["Cancelled_Invoices"] == 1


def test_postage_is_not_counted_as_spend():
    a = run_rfm().set_index(run_rfm()["Customer ID"].astype(str)).loc["100"]
    assert a["Monetary"] == 40.0  # the 15.0 postage line is excluded


def test_one_row_per_customer():
    rfm = run_rfm()
    assert rfm["Customer ID"].is_unique
