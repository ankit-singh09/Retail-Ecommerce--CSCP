# Final Report: Customer Segmentation and Churn Prediction

Axlero Data Analytics internship, Project 1 (Retail and E-commerce). Authors: Ankit Singh and Aman Singh. Dashboard: `dashboard/retail_dashboard.pbix`. Every figure comes from the project files and notebooks.

## 1. Summary

- Customers fall into four groups. **Champions / VIP are 20.4% of customers but 73.6% of net spend**, while Dormant / Lost are 33.4% of customers and 3.7% of spend.
- A churn model predicts who will not buy in the next 90 days with a test ROC-AUC of **0.801**, above the 0.75 target. It also works at 30 and 60 days (0.807 and 0.805 for the default Random Forest).
- The model is mostly driven by how recently a customer bought. Recency alone scores 0.762, so the model adds about 0.04 AUC. Its value is ranking: actual churn is 23.8%, 62.9% and 84.4% in the Low, Medium and High Risk tiers.
- **High Risk customers are mostly small accounts.** The 1,564 High Risk customers hold 4.6% of net spend. The Medium Risk tier holds 15.8%. Retention effort should combine risk and value.

## 2. Business problem

Acquiring customers is expensive and retention is unpredictable, so marketing budget is wasted. The project answers two questions: which customers are most valuable, and which are likely to stop buying.

## 3. Data and preparation

- Source: Online Retail II, 1,067,371 invoice lines from a UK online retailer (Dec 2009 to Dec 2011).
- Cleaning removed 34,335 duplicates and 7,742 non-product or test rows, leaving 1,025,292 rows (3.94% removed, limit 5%). Cancellations were flagged and extreme values capped.
- About 22% of rows have no Customer ID (guest checkouts). They stay in revenue figures, and are excluded from customer-level analysis because they cannot be tied to one person.
- 5,832 customers have a net spend above zero and form the customer base for segmentation.
- The data was also loaded into PostgreSQL, and an SQL query that rebuilds the customer table agrees with the Python results on all 5,832 customers.

## 4. Customer segments

Customers were scored on Recency (days since last purchase), Frequency (completed orders) and Monetary (net spend), log-transformed and scaled, then grouped with K-Means into four segments.

| Segment | Customers | % of customers | % of net spend | Median recency (days) | Median orders | Median net spend |
|---|---|---|---|---|---|---|
| Champions / VIP | 1,189 | 20.4% | 73.6% | 17 | 13 | £4,809 |
| Promising / Active | 1,253 | 21.5% | 6.3% | 24 | 3 | £705 |
| At-Risk High-Value | 1,440 | 24.7% | 16.4% | 184 | 4 | £1,432 |
| Dormant / Lost | 1,950 | 33.4% | 3.7% | 402 | 1 | £267 |

Recommended actions:

| Segment | Action |
|---|---|
| Champions / VIP | Reward with exclusive early access, tiered loyalty perks, and referral incentives; avoid unnecessary discounting. |
| Promising / Active | Nurture via product recommendations, bundle cross-sells, and free-shipping thresholds to raise order frequency. |
| At-Risk High-Value | Trigger personalized win-back campaigns with time-bound vouchers and account check-ins before full churn. |
| Dormant / Lost | Limit paid acquisition spend; run low-cost automated seasonal re-engagement emails to test reactivation. |

Four clusters were chosen to give four actionable groups. The silhouette score is highest at two clusters (0.438, against 0.367 at four), so the split between segments is not sharply separated.

## 5. Churn prediction

**Definition.** The cutoff is 10 Sep 2011. Features use only purchases before it. A customer is churned if they made no completed purchase in the 90 days after it. 5,256 customers qualify, and 56.4% churned.

**Models** (80/20 split, class weights for balance, model chosen by cross-validated AUC on the training data):

| Model | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.761 | 0.726 | 0.743 | 0.791 |
| Random Forest | 0.756 | 0.731 | 0.743 | 0.794 |
| Random Forest (tuned, saved) | 0.770 | 0.739 | 0.754 | 0.801 |

**Churn window.** The brief mentions 30 days, and the saved model uses 90. The result holds at every window:

| Window | Customers | Churn rate | Random Forest AUC | Recency-only AUC |
|---|---|---|---|---|
| 30 days | 5,691 | 73.9% | 0.807 | 0.749 |
| 60 days | 5,492 | 62.9% | 0.805 | 0.762 |
| 90 days | 5,256 | 56.4% | 0.794 | 0.762 |

**Risk tiers** (out-of-fold predictions, so no customer is scored by a model that saw them):

| Risk tier | Customers | % of scored | Actual churn rate | Net spend | Avg net spend | % of total net spend |
|---|---|---|---|---|---|---|
| Low Risk | 1,728 | 32.9% | 23.8% | £12,637,185 | £7,313 | 77.2% |
| Medium Risk | 1,964 | 37.4% | 62.9% | £2,591,537 | £1,320 | 15.8% |
| High Risk | 1,564 | 29.8% | 84.4% | £752,538 | £485 | 4.6% |

The 10% of customers ranked highest churn at 91.4%, a lift of 1.62 times the overall 56.4%.

## 6. Where the risk and the value are

- High Risk customers are mostly small and long inactive: 78% of them are in the Dormant / Lost segment, and their average net spend is £485.
- Within High Risk, 40 accounts with net spend of £2,000 or more hold 28.0% of the High Risk spend (£210,941).
- The Medium Risk tier (1,964 customers, 62.9% actual churn) holds £2,591,537 of net spend. These customers are still reachable.

## 7. Recommendations

1. **Protect the 1,189 Champions / VIP customers**, who give 73.6% of spend. Reward loyalty and watch for any move into a higher risk tier.
2. **Contact the 40 High Risk accounts above £2,000 personally**, then send a voucher email to the 319 accounts between £500 and £2,000. Keep the 1193 smaller accounts on a low-cost automated email.
3. **Run a win-back campaign for the Medium Risk tier and At-Risk High-Value segment**, where both spend and recovery potential are largest.
4. **Judge each campaign on measured return.** The data holds no campaign costs, so run a small test and compare retained customers with a control group (see `reports/churn_retention_strategy.md`).

## 8. Limitations

- One cutoff date (10 Sep 2011) and windows ending on 9 Dec 2011, so every target period includes the Christmas season. Other times of year are untested.
- The model relies heavily on recency, and the 19 features add only a modest gain.
- Spend is historical and is not a forecast of future revenue. There are no cost or margin data to choose a decision threshold.
- The silhouette score favours two clusters, so the four segments overlap.
- About 22% of rows (guest checkouts) cannot be analysed at customer level.

## 9. Next steps

- Test other cutoff dates to check stability over time.
- Add campaign cost and margin data to set the decision threshold.
- Run a controlled retention pilot and measure the uplift.
- Refresh the dashboard monthly from the pipeline.

## 10. Reproducing the results

Run `python src/dataset.py`, `src/features.py`, `src/modeling/segmentation.py`, `src/modeling/churn_data.py` and `src/modeling/train.py` in order from the repository root (see `README.md`). Notebooks `1.0` to `4.1` show each step. The PostgreSQL scripts are `src/load_to_postgres.py` and `src/load_model_outputs.py`.
