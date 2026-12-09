"""Cleaning pipeline for the Online Retail II data set."""

from pathlib import Path

import numpy as np
import pandas as pd

BAD_CODES = {
    "M",
    "m",
    "BANK CHARGES",
    "ADJUST",
    "ADJUST2",
    "AMAZONFEE",
    "CRUK",
    "S",
    "B",
    "TEST001",
    "TEST002",
}

POSTAGE_CODES = {"POST", "DOT", "C2"}


def load_raw_data(filepath):
    """Load the raw CSV file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Raw file not found: {path}")
    return pd.read_csv(path)


def _get_item_category(code):
    if code in POSTAGE_CODES:
        return "Postage/Shipping"
    if code == "D":
        return "Discount"
    if code.startswith("GIFT_"):
        return "Gift Voucher"
    return "Merchandise"


def _add_log(audit_rows, step_name, df, start_rows):
    curr = len(df)
    prev = audit_rows[-1]["Remaining_Rows"] if audit_rows else start_rows
    dropped_total = start_rows - curr
    audit_rows.append({
        "Step": step_name,
        "Rows_Removed_Step": prev - curr,
        "Remaining_Rows": curr,
        "Cumulative_Dropped_Pct": round(dropped_total / start_rows * 100, 2),
        "Retained_Pct": round(curr / start_rows * 100, 2),
    })


def clean_retail_data(df_raw):
    """Clean raw retail rows and return (cleaned_df, audit_df)."""
    df = df_raw.copy()
    start_rows = len(df_raw)
    audit_rows = []
    _add_log(audit_rows, "Step 1: Raw data loaded", df, start_rows)

    # Remove exact duplicate rows
    df = df.drop_duplicates().reset_index(drop=True)
    _add_log(audit_rows, "Step 2: Drop exact duplicates", df, start_rows)

    # Remove invalid prices (<= 0), bad-debt invoices (starting with A), and fee/test codes
    df = df[df["Price"] > 0].copy()
    df = df[~df["Invoice"].astype(str).str.strip().str.startswith("A")].copy()
    codes = df["StockCode"].astype(str).str.strip()
    df = df[~codes.isin(BAD_CODES)].copy()
    _add_log(audit_rows, "Step 3: Remove invalid and non-product rows", df, start_rows)

    # Clean text columns and assign item categories
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Item_Category"] = df["StockCode"].map(_get_item_category)
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["Country"] = df["Country"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    df["Description"] = (
        df["Description"]
        .fillna("UNKNOWN PRODUCT")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    # Use the most frequent description for each StockCode so names stay consistent
    desc_counts = (
        df.groupby(["StockCode", "Description"], as_index=False)
        .size()
        .sort_values("size", ascending=False)
        .drop_duplicates("StockCode")
        .set_index("StockCode")["Description"]
    )
    df["Description"] = df["StockCode"].map(desc_counts).fillna("UNKNOWN PRODUCT")
    df = df.drop_duplicates().reset_index(drop=True)
    _add_log(audit_rows, "Step 4: Clean text and dates", df, start_rows)

    # Tag missing Customer IDs as guests instead of dropping them (keeps drop rate under 5%)
    df["Is_Registered"] = df["Customer ID"].notna()
    df["Customer ID"] = np.where(
        df["Is_Registered"],
        df["Customer ID"].fillna(0).astype("int64").astype(str),
        "GUEST_" + df["Invoice"],
    )
    _add_log(audit_rows, "Step 5: Tag missing Customer IDs as guests", df, start_rows)

    # Flag returns (Invoice starts with C) and cap outliers at 99th percentile
    df["Is_Cancelled"] = df["Invoice"].str.startswith("C")
    df["TotalAmount"] = (df["Quantity"] * df["Price"]).round(2)

    normal_merch = df[(df["Item_Category"] == "Merchandise") & (~df["Is_Cancelled"])]
    qty_cap = float(normal_merch["Quantity"].quantile(0.99))
    price_cap = float(normal_merch["Price"].quantile(0.99))

    df["Is_Outlier_Qty"] = df["Quantity"].abs() > qty_cap
    df["Is_Outlier_Price"] = df["Price"] > price_cap
    df["Quantity_Capped"] = df["Quantity"].clip(lower=-qty_cap, upper=qty_cap)
    df["Price_Capped"] = df["Price"].clip(upper=price_cap)
    _add_log(audit_rows, "Step 6: Flag returns and cap outliers", df, start_rows)

    # Add date columns for monthly and hourly sales plots
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour
    df["Is_Partial_Month"] = df["YearMonth"] == "2011-12"
    df = df.reset_index(drop=True)
    _add_log(audit_rows, "Step 7: Add date columns", df, start_rows)

    return df, pd.DataFrame(audit_rows)


def save_interim_data(df, csv_path, gzip_path=None):
    """Save cleaned data to CSV and compressed CSV.GZ."""
    csv_target = Path(csv_path)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_target, index=False)

    if gzip_path is not None:
        gz_target = Path(gzip_path)
        gz_target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(gz_target, index=False, compression="gzip")


def main():
    project_dir = Path(__file__).resolve().parents[1]
    raw_file = project_dir / "data" / "raw" / "online_retail_II.csv"
    interim_csv = project_dir / "data" / "interim" / "online_retail_cleaned.csv"
    interim_gz = project_dir / "data" / "interim" / "online_retail_cleaned.csv.gz"

    print(f"Loading raw data: {raw_file}")
    df_raw = load_raw_data(raw_file)
    df_clean, audit_df = clean_retail_data(df_raw)

    print("\nCleaning summary:")
    print(audit_df.to_string(index=False))

    save_interim_data(df_clean, interim_csv, interim_gz)
    print(f"\nSaved: {interim_csv}")
    print(f"Saved: {interim_gz}")


if __name__ == "__main__":
    main()
