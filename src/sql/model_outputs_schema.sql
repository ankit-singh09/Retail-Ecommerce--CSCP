-- Tables that hold the model outputs, so SQL (and the dashboard) can use them.
--   customer_segments : K-Means segment and recommended action per customer
--   churn_predictions : out-of-fold churn probability and risk tier per customer
-- Run order: load_to_postgres.py first, then load_model_outputs.py.

DROP VIEW  IF EXISTS high_risk_customers;
DROP VIEW  IF EXISTS churn_risk_summary;
DROP VIEW  IF EXISTS segment_summary;
DROP VIEW  IF EXISTS monthly_revenue;
DROP TABLE IF EXISTS churn_predictions;
DROP TABLE IF EXISTS customer_segments;

CREATE TABLE customer_segments (
    customer_id        TEXT PRIMARY KEY,
    country            TEXT,
    recency_days       INTEGER,
    frequency          INTEGER,
    monetary           NUMERIC(14, 2),
    cluster_id         SMALLINT,
    customer_segment   TEXT,
    recommended_action TEXT
);

CREATE TABLE churn_predictions (
    customer_id       TEXT PRIMARY KEY,
    churn_probability NUMERIC(6, 4),
    actual_churn      SMALLINT,
    risk_tier         TEXT
);
