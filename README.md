# Retail E-commerce: Customer Segmentation & Churn Prediction

Axlero Data Analytics internship, Project 1. Segments retail customers with RFM and K-Means, predicts which customers are likely to churn, and presents the results in a Power BI dashboard.

**Authors:** Ankit Singh, Aman Singh
**Dataset:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UK online retailer, Dec 2009 to Dec 2011, 1,067,371 invoice lines)
**Structure:** [Cookiecutter Data Science](https://drivendata.github.io/cookiecutter-data-science/)
**Full write-up:** [`reports/final_report.md`](reports/final_report.md)

## Business problem

Customer acquisition is expensive and retention is unpredictable. This project answers two questions:

1. Which customer groups are most valuable, and which need attention? (segmentation)
2. Which customers are likely to stop buying? (churn prediction)

## Key results

| Item | Result |
|---|---|
| Rows kept after cleaning | 1,025,292 of 1,067,371 (3.94% removed, limit is 5%) |
| Customers analysed (real ID, net spend above zero) | 5,832 |
| Customer segments | 4 (K-Means), each with a marketing action |
| Churn dataset | 5,256 customers, 56.4% churned (90-day window) |
| Saved churn model | Random Forest (tuned), test ROC-AUC **0.801** (target: 0.75) |
| SQL check | PostgreSQL view and Python RFM agree on all 5,832 customers (0 mismatches) |
| Tests | 22 passing |

### Segments

| Segment | Customers | % of spend | Median recency (days) | Median orders | Recommended action |
|---|---|---|---|---|---|
| Champions / VIP | 1,189 | 73.6% | 17 | 13 | Reward with early access and loyalty perks |
| Promising / Active | 1,253 | 6.3% | 24 | 3 | Nurture with recommendations and bundles |
| At-Risk High-Value | 1,440 | 16.4% | 184 | 4 | Win-back campaigns before they fully churn |
| Dormant / Lost | 1,950 | 3.7% | 402 | 1 | Low-cost automated re-engagement only |

K-Means with k=4 was chosen to give four actionable segments. The silhouette score is highest at k=2 (0.438) and is 0.367 at k=4 (`reports/figures/kmeans_elbow_silhouette.png`).

### Churn model

| Model | Precision | Recall | F1 | Test ROC-AUC | CV ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.761 | 0.726 | 0.743 | 0.791 | 0.791 |
| Random Forest | 0.756 | 0.731 | 0.743 | 0.794 | 0.800 |
| Random Forest (tuned, saved) | 0.770 | 0.739 | 0.754 | 0.801 | 0.805 |

The saved model is chosen by cross-validated ROC-AUC on the training split; the test set is used only for reporting. Recency alone scores 0.762 ROC-AUC, so the model adds about 0.04. Its value is ranking customers: actual churn is 23.8% in the Low Risk tier, 62.9% in Medium Risk and 84.4% in High Risk. Details: `reports/churn_model_metrics.md` and `notebooks/4.0-churn-prediction.ipynb`.

**How churn is defined (no data leakage):** the cutoff date is 90 days before the last transaction (10 Sep 2011). Features use only purchases before the cutoff. A customer has churned if they made no purchase in the 90 days after it.

**Other windows** (`notebooks/4.1-churn-window-comparison.ipynb`): the result holds at the 30 and 60 day windows.

| Window | Churn rate | Random Forest ROC-AUC |
|---|---|---|
| 30 days | 73.9% | 0.807 |
| 60 days | 62.9% | 0.805 |
| 90 days (saved model) | 56.4% | 0.794 |

## Dashboard

`dashboard/retail_dashboard.pbix` (Power BI Desktop) has three pages. It reads the CSV files in `data/processed/dashboard/`.

| Page | Shows |
|---|---|
| Overview | Net revenue, orders, average order value, customers, monthly revenue trend, top 10 countries |
| Segments | Customers and spend share per segment, segment profile and recommended action |
| Churn Risk | Customers by risk tier, actual churn rate per tier, filterable High-Risk Churn list (1,564 customers) |

Screenshots (in `reports/figures/`): `dashboard_overview.png`, `dashboard_segments.png` and `dashboard_churn_risk.png`.

The data is stored inside the `.pbix`, so it opens anywhere. If you use **Refresh**, Power BI looks for the CSV files at the path used when the report was built; update it under Transform data, Data source settings, Change source.

## PostgreSQL (optional)

The raw and cleaned data can be loaded into PostgreSQL, where SQL views rebuild the customer table and feed the dashboard.

1. Install PostgreSQL and create a database named `retail_db`.
2. Copy `.env.example` to `.env` and put your own password in `DATABASE_URL`. Never commit `.env`.
3. Run from the repo root:

```bash
python src/load_to_postgres.py        # raw + cleaned tables, customer_rfm view
python src/validate_sql_rfm.py        # SQL vs Python RFM, expect "SQL matches Python"
python src/load_model_outputs.py      # segment and churn tables, dashboard views
python src/validate_sql_views.py      # views vs pandas, expect "ALL CHECKS PASSED"
python src/export_dashboard_data.py   # rewrites the dashboard CSV files
```

## Data decisions

- **Guest transactions:** about 22% of rows have no Customer ID. They are kept and flagged (`Is_Registered = False`, with a placeholder `GUEST_<invoice>` ID) so revenue analysis stays complete. They are excluded from RFM, clustering and churn, because they cannot be tied to one customer.
- **Cleaning:** 34,335 exact duplicates and 7,742 non-product or test rows are removed. Cancellations are flagged and extreme outliers are capped.
- **Column meanings:** see `reports/data_dictionary.md`.

## Project structure

```
data/
  raw/          original CSV (never modified)
  interim/      cleaned transactions
  processed/    RFM, segments, churn features and predictions
    dashboard/  CSV files read by Power BI
notebooks/      1.0 EDA, 1.1 cleaning, 2.0 RFM, 3.0 segmentation,
                4.0 churn evaluation, 4.1 churn windows, archive/ (early drafts)
src/
  dataset.py            cleaning pipeline
  features.py           RFM feature engineering
  modeling/             segmentation, churn_data, train, predict
  sql/                  schema and views
  load_to_postgres.py, load_model_outputs.py, validate_*.py, export_dashboard_data.py
  visualization/        plotting helpers
models/         saved models (.pkl)
dashboard/      Power BI file
reports/        final report, metrics, data dictionary, retention strategy, figures/
tests/          unit tests
```

## How to run

Python 3.9 or newer (developed and tested on 3.12 and 3.14).

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Run from the repo root, in this order:

```bash
python src/dataset.py                 # raw -> data/interim
python src/features.py                # RFM features
python src/modeling/segmentation.py   # customer segments + K-Means model
python src/modeling/churn_data.py     # churn features and labels
python src/modeling/train.py          # trains models, saves best to models/
python src/modeling/predict.py        # scores customers with the saved model
```

Tests and style checks (install the tools first with `pip install pytest flake8`):

```bash
python -m pytest -q tests
python -m flake8 --max-line-length 100 src tests
```

`python src/modeling/train.py --no-tune` skips the grid search.

## Reports

| File | Contents |
|---|---|
| `reports/final_report.md` | Business report: segments, churn results, recommendations, limitations |
| `reports/churn_model_metrics.md` | Model comparison and the saved model |
| `reports/churn_retention_strategy.md` | High-Risk customer tiers and how to judge a campaign |
| `reports/data_dictionary.md` | Column definitions |

`data/processed/churn_predictions.csv` holds the out-of-fold risk scores used by the dashboard and the High-Risk list (`data/processed/high_risk_churn_customers.csv`).

## Limitations

- One cutoff date, and every window ends on 9 Dec 2011, so each target period includes the Christmas season.
- The model depends mostly on recency; the other features add a modest gain.
- Spend figures are historical. There is no cost or margin data to set a decision threshold.
- Guest checkouts (about 22% of rows) cannot be analysed at customer level.

## Status

| Part | Status |
|---|---|
| Data cleaning and EDA | Done |
| RFM and K-Means segmentation | Done |
| Churn dataset, models and tuning | Done |
| Churn window comparison (30/60/90 days) | Done |
| PostgreSQL load, SQL views and validation | Done |
| Power BI dashboard (3 pages) | Done |
| Final business report | Done |
| Tests (22) and PEP-8 clean | Done |
