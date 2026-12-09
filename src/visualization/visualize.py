"""Plotting functions for the EDA notebook."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save_fig(fig, save_path):
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")


def plot_monthly_revenue_trend(df, save_path=None):
    """Plot monthly net revenue and highlight partial Dec 2011."""
    monthly = (
        df.groupby(["YearMonth", "Is_Partial_Month"], as_index=False)
        .agg(
            Net_Revenue=("TotalAmount", "sum"),
            Unique_Invoices=("Invoice", "nunique"),
        )
        .sort_values("YearMonth")
        .reset_index(drop=True)
    )

    colors = ["#DD8452" if p else "#4C72B0" for p in monthly["Is_Partial_Month"]]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(monthly["YearMonth"], monthly["Net_Revenue"] / 1e6, color=colors)
    ax.set_title("Monthly Net Revenue (Dec 2009 - Dec 2011)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Net Revenue (£ Millions)")
    ax.tick_params(axis="x", rotation=45)

    partial = monthly.index[monthly["Is_Partial_Month"]].tolist()
    if partial:
        idx = partial[-1]
        val = monthly.loc[idx, "Net_Revenue"] / 1e6
        ax.annotate(
            "Partial month\n(up to Dec 9)",
            xy=(idx, val),
            xytext=(idx - 0.5, val + 0.35),
            ha="center",
            arrowprops={"arrowstyle": "->", "color": "#DD8452"},
            fontsize=9,
            color="#B05020",
        )

    plt.tight_layout()
    _save_fig(fig, save_path)
    plt.show()
    return monthly


def plot_weekday_hourly_sales(df, save_path=None):
    """Plot gross revenue by day of week and order count by hour."""
    active = df[~df["Is_Cancelled"]]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_rev = active.groupby("DayOfWeek")["TotalAmount"].sum().reindex(days, fill_value=0)
    hour_orders = active.groupby("Hour")["Invoice"].nunique().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].bar(dow_rev.index, dow_rev.values / 1e6, color="#4C72B0")
    axes[0].set_title("Revenue by Day of Week")
    axes[0].set_ylabel("Gross Revenue (£ Millions)")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].plot(hour_orders.index, hour_orders.values, marker="o", color="#55A868")
    axes[1].set_title("Orders by Hour of Day")
    axes[1].set_xlabel("Hour (24h)")
    axes[1].set_ylabel("Completed Invoices")
    axes[1].set_xticks(hour_orders.index)

    plt.tight_layout()
    _save_fig(fig, save_path)
    plt.show()
    return dow_rev, hour_orders


def plot_top_merchandise_products(df, top_n=10, save_path=None):
    """Plot top products by revenue and by units sold."""
    merch = df[df["Item_Category"] == "Merchandise"]
    prod = (
        merch.groupby(["StockCode", "Description"], as_index=False)
        .agg(Net_Revenue=("TotalAmount", "sum"), Net_Units=("Quantity", "sum"))
        .sort_values("Net_Revenue", ascending=False)
    )

    top_rev = prod.head(top_n).sort_values("Net_Revenue")
    top_units = prod.sort_values("Net_Units", ascending=False).head(top_n).sort_values("Net_Units")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].barh(top_rev["Description"], top_rev["Net_Revenue"] / 1e3, color="#4C72B0")
    axes[0].set_title(f"Top {top_n} Products by Revenue")
    axes[0].set_xlabel("Net Revenue (£ Thousands)")

    axes[1].barh(top_units["Description"], top_units["Net_Units"] / 1e3, color="#55A868")
    axes[1].set_title(f"Top {top_n} Products by Units Sold")
    axes[1].set_xlabel("Net Units (Thousands)")

    plt.tight_layout()
    _save_fig(fig, save_path)
    plt.show()
    return prod.head(top_n)


def plot_registered_vs_guest_cancellations(df, save_path=None):
    """Compare revenue and cancellation rate for registered vs guest orders."""
    group = df.groupby("Is_Registered", as_index=False).agg(
        Total_Lines=("Invoice", "count"),
        Unique_Invoices=("Invoice", "nunique"),
        Net_Revenue=("TotalAmount", "sum"),
        Cancelled_Lines=("Is_Cancelled", "sum"),
    )
    group["Cohort"] = group["Is_Registered"].map({True: "Registered", False: "Guest"})
    group["Cancel_Rate_Pct"] = (group["Cancelled_Lines"] / group["Total_Lines"]) * 100

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#DD8452", "#4C72B0"]

    rev_m = group["Net_Revenue"] / 1e6
    axes[0].bar(group["Cohort"], rev_m, color=colors)
    axes[0].set_title("Net Revenue: Registered vs Guest")
    axes[0].set_ylabel("Net Revenue (£ Millions)")
    for i, val in enumerate(rev_m):
        axes[0].text(i, val + 0.3, f"£{val:.2f}M", ha="center")
    axes[0].set_ylim(0, rev_m.max() * 1.18)

    axes[1].bar(group["Cohort"], group["Cancel_Rate_Pct"], color=colors)
    axes[1].set_title("Cancellation Rate (%)")
    axes[1].set_ylabel("Cancelled Lines (%)")
    for i, val in enumerate(group["Cancel_Rate_Pct"]):
        axes[1].text(i, val + 0.06, f"{val:.2f}%", ha="center")
    axes[1].set_ylim(0, group["Cancel_Rate_Pct"].max() * 1.25)

    plt.tight_layout()
    _save_fig(fig, save_path)
    plt.show()
    return group
