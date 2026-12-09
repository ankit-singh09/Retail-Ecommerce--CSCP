"""Create the churn dataset using a cutoff date so future purchases do not leak."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_cleaned_transactions(filepath):
    """Load cleaned data and keep registered merchandise purchases."""
    df = pd.read_csv(
        filepath,
        compression="gzip" if str(filepath).endswith(".gz") else None,
        parse_dates=["InvoiceDate"],
    )
    return df[df["Is_Registered"] & (df["Item_Category"] == "Merchandise")].copy()


def get_temporal_cutoff(df, cutoff_days=90):
    """Return cutoff date (last date minus cutoff_days)."""
    return df["InvoiceDate"].max() - pd.Timedelta(days=cutoff_days)


def _window_stats(df, start_date):
    """Count orders and total spend since start_date."""
    sub = df[df["InvoiceDate"] >= start_date].groupby("Customer ID")
    return sub["Invoice"].nunique(), sub["TotalAmount"].sum()


def engineer_churn_features(df, cutoff_days=90):
    """Build features before cutoff date and churn label after cutoff date."""
    cutoff = get_temporal_cutoff(df, cutoff_days=cutoff_days)

    before_df = df[df["InvoiceDate"] < cutoff]
    after_df = df[df["InvoiceDate"] >= cutoff]

    completed = before_df[~before_df["Is_Cancelled"]]
    cancelled = before_df[before_df["Is_Cancelled"]]

    # Customers who placed a completed order after the cutoff did not churn (churn = 0)
    active_after = set(after_df[~after_df["Is_Cancelled"]]["Customer ID"].unique())

    gb = completed.groupby("Customer ID")
    invoices = gb["Invoice"].nunique()
    total_spend = gb["TotalAmount"].sum()
    total_qty = gb["Quantity"].sum()
    unique_items = gb["StockCode"].nunique()
    first_dt = gb["InvoiceDate"].min()
    last_dt = gb["InvoiceDate"].max()

    gb_canc = cancelled.groupby("Customer ID")
    canc_count = gb_canc["Invoice"].nunique().reindex(invoices.index, fill_value=0)
    refund = gb_canc["TotalAmount"].sum().abs().reindex(invoices.index, fill_value=0.0)

    orders_30d, spend_30d = _window_stats(completed, cutoff - pd.Timedelta(days=30))
    orders_60d, spend_60d = _window_stats(completed, cutoff - pd.Timedelta(days=60))

    country_uk = completed.groupby("Customer ID")["Country"].apply(
        lambda s: int((s == "United Kingdom").mode()[0]) if len(s) > 0 else 1
    )

    recency = (cutoff - last_dt).dt.total_seconds() / 86400.0
    tenure = (cutoff - first_dt).dt.total_seconds() / 86400.0
    span = (last_dt - first_dt).dt.total_seconds() / 86400.0

    feat_df = pd.DataFrame({
        "customer_id": invoices.index,
        "recency_days": recency.round(2),
        "frequency": invoices,
        "monetary_total": total_spend.round(2),
        "monetary_avg": (total_spend / invoices).round(2),
        "quantity_total": total_qty,
        "quantity_avg": (total_qty / invoices).round(2),
        "unique_products": unique_items,
        "tenure_days": tenure.round(2),
        "purchase_span_days": span.round(2),
        "cancellation_count": canc_count,
        "cancellation_rate": (canc_count / (invoices + canc_count)).round(4),
        "refund_amount": refund.round(2),
        "orders_30d": orders_30d.reindex(invoices.index, fill_value=0),
        "spend_30d": spend_30d.reindex(invoices.index, fill_value=0.0).round(2),
        "orders_60d": orders_60d.reindex(invoices.index, fill_value=0),
        "spend_60d": spend_60d.reindex(invoices.index, fill_value=0.0).round(2),
        "is_uk": country_uk.reindex(invoices.index, fill_value=1),
        "churn": (~invoices.index.isin(active_after)).astype(int),
    })

    feat_df["order_velocity_days"] = (
        feat_df["purchase_span_days"] / np.maximum(feat_df["frequency"] - 1, 1)
    ).round(2)
    feat_df["momentum_spend_ratio"] = (
        feat_df["spend_60d"] / np.maximum(feat_df["monetary_total"], 1.0)
    ).clip(0.0, 1.0).round(4)

    return feat_df.reset_index(drop=True)


def build_churn_dataset(
    input_path="data/interim/online_retail_cleaned.csv.gz",
    output_path="data/processed/customer_churn_features.csv",
    cutoff_days=90,
):
    """Run end-to-end churn feature generation and save CSV."""
    df = load_cleaned_transactions(input_path)
    feat_df = engineer_churn_features(df, cutoff_days=cutoff_days)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(out, index=False)

    print(f"Cutoff window: {cutoff_days} days | Customers: {len(feat_df):,}")
    print(f"Churn rate: {feat_df['churn'].mean():.2%}")
    print(f"Saved: {out}")
    return feat_df


if __name__ == "__main__":
    build_churn_dataset()
