# Global Supply Chain Digital Twin & Predictive Analytics Platform

An end-to-end analytics platform that mirrors a global supply chain — suppliers,
warehouses, shipments and demand — and answers the questions executives actually
ask: **Where are the delays? Which supplier is risky? Where will we run out of
stock? What's demand next month?**

**[▶ Live executive dashboard](https://nagaashrithvollala-ship-it.github.io/supply-chain-digital-twin/)**

![Executive dashboard preview](dashboard_preview.png)

---

## What it does

| Layer | What happens |
|-------|--------------|
| **Ingest** | Synthetic-but-realistic supply-chain data (suppliers, warehouses, products, orders, shipments, inventory, weekly demand) |
| **ETL** | Python loads and types the raw tables into a SQL engine |
| **SQL analytics** | KPI queries: fill rate, perfect-order %, on-time %, inventory turns, supplier scorecard, warehouse utilization, transport performance |
| **ML** | ① 8-week **demand forecast** ② **late-shipment risk** classifier ③ **supplier risk score** + stockout probability |
| **Serve** | A data-driven **AI executive summary** + an interactive executive dashboard |

## Architecture

```
  Suppliers · Orders · Shipments        (raw sources: CSV / ERP / API)
  Inventory · Demand
             │
             ▼
      Python ETL  (pandas)              src/pipeline.py
             │
             ▼
        SQL engine  (SQLite;            sql/analytics.sql
        portable to Postgres/Snowflake)
             │
             ├── KPI queries ───────────► metrics.json
             │
             ▼
      ML  (scikit-learn)                forecast · late-shipment · supplier risk
             │
             ▼
   Executive dashboard  (Chart.js)      index.html  ← dashboard_data.js
```

> The repo ships a fully **runnable local build** (SQLite + scikit-learn). The SQL
> is written in portable ANSI style so the same queries run on Postgres or
> Snowflake in a production deployment.

## The three models

1. **Demand forecast** — `LinearRegression` on a weekly time index with month
   seasonality; projects the next 8 weeks and the month-over-month change.
2. **Late-shipment risk** — `GradientBoostingClassifier` predicting whether a
   shipment will miss its promised date, from supplier reliability, transport
   mode, distance, order size, promised lead time and **peak-season congestion**.
   Reported with ROC-AUC on a held-out test set and feature importances.
3. **Supplier risk score** — a composite 0–100 score (weighting on-time rate,
   defect rate and lead-time variability) plus a logistic **stockout probability**
   for next month, used to rank suppliers.

## Key KPIs

Perfect-order % · On-time delivery % · Fill rate · Inventory turns ·
Avg delay (days) · Supplier on-time / defect / lead time · Warehouse utilization ·
Transport on-time by mode.

## Project structure

```
supply-chain-digital-twin/
├── index.html            # interactive executive dashboard (Chart.js)
├── dashboard_data.js     # analytics output that powers the dashboard
├── metrics.json          # full KPI / model / forecast output
├── dashboard_preview.png # preview image (above)
├── src/pipeline.py       # data gen → ETL → SQL → ML → exports
└── sql/analytics.sql     # named KPI queries (portable SQL)
```

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib
python src/pipeline.py
# regenerates data/, metrics.json, dashboard_data.js and dashboard_preview.png
# then open index.html in a browser
```

## Tech

Python (pandas, scikit-learn, matplotlib) · SQL (SQLite, portable to
Postgres/Snowflake) · JavaScript / Chart.js. Designed to extend to a production
stack (dbt, Airflow, Snowflake, Power BI) — the analytics logic is identical.

## Data note

All data is **illustrative and generated deterministically** (`numpy` seed = 7)
so results are reproducible. No real or restricted datasets are used. Swap the
generator for real feeds (ERP / TMS / WMS extracts) with the same schema and the
pipeline runs unchanged.
