"""Tests for the cleaning pipeline in src/dataset.py."""

import numpy as np
import pandas as pd

from src.dataset import clean_retail_data


def make_raw() -> pd.DataFrame:
    """Seven raw lines that each exercise one cleaning rule."""
    rows = [
        # invoice, stock code, description, qty, date, price, customer, country
        ("10001", "85123A", "MUG", 2, "2011-01-05 10:00", 3.0, 12345.0, "United Kingdom"),
        # exact duplicate of the line above
        ("10001", "85123A", "MUG", 2, "2011-01-05 10:00", 3.0, 12345.0, "United Kingdom"),
        # guest checkout: no customer ID
        ("10002", "85123A", "MUG", 1, "2011-01-06 11:00", 3.0, np.nan, "United Kingdom"),
        # return: invoice starts with C
        ("C10003", "85123A", "MUG", -1, "2011-01-07 12:00", 3.0, 12345.0, "United Kingdom"),
        ("10004", "POST", "POSTAGE", 1, "2011-01-08 09:00", 15.0, 12345.0, "United Kingdom"),
        ("10005", "22423", "CAKE STAND", 1, "2011-01-09 09:00", 0.0, 12346.0, "France"),  # price 0
        ("10006", "22423", "CAKE STAND", 4, "2011-01-10 09:00", 5.0, 12346.0, "France"),
    ]
    columns = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate",
               "Price", "Customer ID", "Country"]
    return pd.DataFrame(rows, columns=columns)


def test_duplicates_and_zero_price_rows_are_removed():
    clean, _ = clean_retail_data(make_raw())
    assert len(clean) == 5  # 7 raw lines minus 1 duplicate minus 1 zero-price line
    assert (clean["Price"] > 0).all()


def test_cancellations_are_flagged_and_amounts_are_signed():
    clean, _ = clean_retail_data(make_raw())
    cancelled = clean[clean["Invoice"] == "C10003"].iloc[0]
    assert bool(cancelled["Is_Cancelled"]) is True
    assert cancelled["TotalAmount"] == -3.0  # quantity -1 x price 3.0
    assert not clean[clean["Invoice"] == "10001"]["Is_Cancelled"].any()


def test_guest_rows_are_flagged_not_dropped():
    clean, _ = clean_retail_data(make_raw())
    guest = clean[clean["Invoice"] == "10002"].iloc[0]
    assert bool(guest["Is_Registered"]) is False
    assert guest["Customer ID"] == "GUEST_10002"
    registered = clean[clean["Is_Registered"]]
    assert set(registered["Customer ID"]) == {"12345", "12346"}


def test_postage_is_classified_separately_from_merchandise():
    clean, _ = clean_retail_data(make_raw())
    postage = clean[clean["StockCode"] == "POST"].iloc[0]
    assert postage["Item_Category"] == "Postage/Shipping"
    assert (clean[clean["StockCode"] == "85123A"]["Item_Category"] == "Merchandise").all()


def test_audit_log_matches_the_final_row_count():
    clean, audit = clean_retail_data(make_raw())
    assert audit["Remaining_Rows"].iloc[-1] == len(clean)
    assert audit["Retained_Pct"].iloc[-1] == round(len(clean) / 7 * 100, 2)
