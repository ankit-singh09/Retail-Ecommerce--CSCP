-- Views the dashboard reads. Create them after both load scripts have run.

-- Monthly sales. Only merchandise lines are counted (no postage, discounts or
-- vouchers). Guest checkouts are included, because revenue is a company-level
-- figure and does not need a customer identity.
CREATE OR REPLACE VIEW monthly_revenue AS
SELECT
    DATE_TRUNC('month', invoice_date)::date                     AS month,
    ROUND(SUM(total_amount) FILTER (WHERE NOT is_cancelled), 2) AS gross_sales,
    ROUND(-SUM(total_amount) FILTER (WHERE is_cancelled), 2)    AS returns_amount,
    ROUND(SUM(total_amount), 2)                                 AS net_revenue,
    COUNT(DISTINCT invoice) FILTER (WHERE NOT is_cancelled)     AS orders,
    COUNT(DISTINCT customer_id) FILTER (WHERE is_registered)    AS registered_customers,
    -- The last month in the data stops part-way, so it is not comparable to full months.
    DATE_TRUNC('month', invoice_date)::date
        = (SELECT DATE_TRUNC('month', MAX(invoice_date))::date FROM retail_clean) AS is_partial_month
FROM retail_clean
WHERE item_category = 'Merchandise'
GROUP BY 1
ORDER BY 1;

-- One row per customer segment, with a display order (best segment first).
CREATE OR REPLACE VIEW segment_summary AS
SELECT
    customer_segment,
    CASE customer_segment
        WHEN 'Champions / VIP'     THEN 1
        WHEN 'Promising / Active'  THEN 2
        WHEN 'At-Risk High-Value'  THEN 3
        WHEN 'Dormant / Lost'      THEN 4
        ELSE 5
    END                                                              AS display_order,
    COUNT(*)                                                         AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)               AS pct_of_customers,
    ROUND(SUM(monetary), 2)                                          AS total_net_spend,
    ROUND(100.0 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 1)     AS pct_of_spend,
    ROUND(AVG(monetary), 2)                                          AS avg_net_spend,
    (PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY recency_days))::int AS median_recency_days,
    (PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY frequency))::int    AS median_orders,
    ROUND((PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY monetary))::numeric, 0)
                                                                     AS median_net_spend,
    MAX(recommended_action)                                          AS recommended_action
FROM customer_segments
GROUP BY customer_segment
ORDER BY display_order;

-- Predicted risk tier against what actually happened (out-of-fold predictions).
CREATE OR REPLACE VIEW churn_risk_summary AS
SELECT
    risk_tier,
    CASE risk_tier WHEN 'Low Risk' THEN 1 WHEN 'Medium Risk' THEN 2 ELSE 3 END AS display_order,
    COUNT(*)                                                      AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)            AS pct_of_customers,
    ROUND(100.0 * AVG(actual_churn), 1)                           AS actual_churn_rate_pct
FROM churn_predictions
GROUP BY risk_tier
ORDER BY display_order;

-- The High-Risk Churn list, most likely to churn first. A few customers are in
-- the churn data but not in the RFM table (their returns exceed their purchases),
-- so they have no segment and are shown as 'Not segmented'.
CREATE OR REPLACE VIEW high_risk_customers AS
SELECT
    p.customer_id,
    p.churn_probability,
    p.risk_tier,
    COALESCE(s.customer_segment, 'Not segmented')   AS customer_segment,
    s.recommended_action,
    s.country,
    s.recency_days,
    s.frequency,
    s.monetary
FROM churn_predictions p
LEFT JOIN customer_segments s USING (customer_id)
WHERE p.risk_tier = 'High Risk'
ORDER BY p.churn_probability DESC, s.monetary DESC NULLS LAST;
