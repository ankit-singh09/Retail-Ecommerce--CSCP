# Customer Churn Retention Strategy

**Originally drafted by:** Aman Singh. Corrected and updated 7 Dec 2026 to use the current model and out-of-fold predictions.
**Related files:** `data/processed/high_risk_churn_customers.csv`, `data/processed/churn_predictions.csv`, `reports/final_report.md`

## 1. Who is at risk

Each customer was scored by the tuned Random Forest using **out-of-fold predictions**, so every score comes from a model that never saw that customer. Risk tiers: High Risk is a churn probability of 0.70 or more, Medium Risk is 0.40 or more, and Low Risk is below 0.40.

| Risk tier | Customers | % of scored customers | Actual churn rate | Net spend (segmented customers) | Avg net spend | % of total net spend |
|---|---|---|---|---|---|---|
| Low Risk | 1,728 | 32.9% | 23.8% | £12,637,185 | £7,313 | 77.2% |
| Medium Risk | 1,964 | 37.4% | 62.9% | £2,591,537 | £1,320 | 15.8% |
| High Risk | 1,564 | 29.8% | 84.4% | £752,538 | £485 | 4.6% |

"Net spend" is a customer's lifetime net spend (purchases minus returns, merchandise only). 589 customers have no prediction because they first bought after the churn cutoff. The 12 High Risk customers with no segment have no spend figure, so they are not in the spend columns.

**What this means:** the 1,564 High Risk customers are 29.8% of scored customers but hold only 4.6% of net spend, because most of them are small, inactive accounts. The larger amount of money is in the Medium Risk tier (£2,591,537, 15.8% of net spend), where 62.9% of customers actually churned. Rank by risk and value together, not by risk alone.

## 2. Intervention tiers for the High Risk list

The 1,564 High Risk customers are split by lifetime net spend:

| Tier | Customers | Net spend | Avg spend | Action |
|---|---|---|---|---|
| Tier 1: VIP high-touch (spend £2,000 or more) | 40 | £210,941 | £5,274 | Personal outreach from an account manager, ask for feedback, offer a bespoke loyalty incentive |
| Tier 2: Mid-tier reactivation (£500 to £1,999) | 319 | £270,896 | £849 | Personalised email with new arrivals and a time-limited voucher |
| Tier 3: Low-cost re-engagement (under £500) | 1193 | £270,700 | £227 | Automated seasonal re-engagement email, no sales resource |
| No spend data | 12 | not available | not available | Automated re-engagement email; review the account manually (returns exceed purchases) |

Tier 1 is only 40 accounts but holds 28.0% of High Risk spend, and Tiers 1 and 2 together (359 accounts) hold 64.0%. The highest-risk Tier 1 accounts are customers 18052 (probability 0.81, spend £10,877), 12671 (probability 0.81, spend £2,622), 14091 (probability 0.80, spend £9,530).

High Risk customers by segment:

| Segment | High Risk customers | Net spend |
|---|---|---|
| Champions / VIP | 5 | £45,533 |
| Promising / Active | 215 | £141,720 |
| At-Risk High-Value | 113 | £243,304 |
| Dormant / Lost | 1,219 | £321,981 |
| Not segmented | 12 | £0 |

## 3. How to judge a campaign

The data contains no campaign costs and no future spend, so this report does not forecast a return. To decide whether a campaign is worth running, use:

> Net gain = (customers retained x expected future spend per customer) - campaign cost

Lifetime spend in section 2 is only a rough guide to future spend. Illustration, with an assumed cost that is **not from the data**: if a personal call costs £20 per account, calling all 40 Tier 1 accounts costs £800. The average Tier 1 account spent £5,274, so the campaign covers its cost if it keeps about 0.2 accounts, or 0.4% of them, assuming future spend equals past spend. Replace the cost with the real figure before using this.

## 4. Method notes

- The list comes from `churn_predictions.csv`, built in notebook `4.0-churn-prediction.ipynb` from 5-fold out-of-fold predictions of the saved (tuned) model.
- Earlier versions of this report scored customers with a model trained on them, which overstated risk (1,834 High Risk customers against 1,564 here).
- Churn is defined as no completed purchase in the 90 days after 10 Sep 2011.
