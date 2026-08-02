-- analytics.sql
-- Named analytical queries for the Global Supply Chain Digital Twin.
-- The pipeline splits this file on "-- name:" markers and runs each block.
-- Dialect: SQLite (portable; translates cleanly to Postgres/Snowflake).

-- name: kpi_summary
-- Headline operational KPIs across all shipments.
SELECT
    COUNT(*)                                             AS total_shipments,
    ROUND(100.0 * AVG(on_time), 1)                       AS on_time_pct,
    ROUND(100.0 * AVG(in_full), 1)                       AS fill_rate_pct,
    ROUND(100.0 * AVG(on_time * in_full), 1)             AS perfect_order_pct,
    ROUND(AVG(CASE WHEN on_time = 0
              THEN julianday(delivered_date) - julianday(promised_date) END), 2) AS avg_delay_days
FROM shipments;

-- name: supplier_scorecard
-- Per-supplier reliability: on-time, defects, lead time, order volume.
SELECT
    s.supplier_id,
    s.name                                               AS supplier,
    s.country,
    COUNT(o.order_id)                                    AS orders,
    ROUND(100.0 * AVG(sh.on_time), 1)                    AS on_time_pct,
    ROUND(100.0 * AVG(o.defective), 1)                   AS defect_pct,
    ROUND(AVG(julianday(sh.delivered_date) - julianday(o.order_date)), 1) AS avg_lead_days
FROM suppliers s
JOIN orders o     ON o.supplier_id = s.supplier_id
JOIN shipments sh ON sh.order_id   = o.order_id
GROUP BY s.supplier_id, s.name, s.country
ORDER BY on_time_pct ASC;

-- name: warehouse_kpis
-- Utilization and throughput per distribution center.
-- Inventory and orders are pre-aggregated separately to avoid a join fan-out.
SELECT
    w.warehouse_id,
    w.name                                               AS warehouse,
    w.region,
    w.capacity,
    COALESCE(inv.units_on_hand, 0)                       AS units_on_hand,
    ROUND(100.0 * COALESCE(inv.units_on_hand, 0) / w.capacity, 1) AS utilization_pct,
    COALESCE(ord.orders_shipped, 0)                      AS orders_shipped
FROM warehouses w
LEFT JOIN (SELECT warehouse_id, SUM(on_hand) AS units_on_hand
           FROM inventory GROUP BY warehouse_id) inv ON inv.warehouse_id = w.warehouse_id
LEFT JOIN (SELECT warehouse_id, COUNT(DISTINCT order_id) AS orders_shipped
           FROM orders GROUP BY warehouse_id) ord ON ord.warehouse_id = w.warehouse_id
ORDER BY utilization_pct DESC;

-- name: transport_delay_by_mode
-- Average delay and share of shipments by transport mode.
SELECT
    mode,
    COUNT(*)                                             AS shipments,
    ROUND(100.0 * AVG(on_time), 1)                       AS on_time_pct,
    ROUND(AVG(julianday(delivered_date) - julianday(promised_date)), 2) AS avg_delta_days
FROM shipments
GROUP BY mode
ORDER BY avg_delta_days DESC;

-- name: monthly_ontime_trend
-- On-time delivery trend by month (for the trend chart).
SELECT
    strftime('%Y-%m', ship_date)                         AS month,
    ROUND(100.0 * AVG(on_time), 1)                       AS on_time_pct,
    ROUND(100.0 * AVG(on_time * in_full), 1)             AS perfect_order_pct
FROM shipments
GROUP BY month
ORDER BY month;
